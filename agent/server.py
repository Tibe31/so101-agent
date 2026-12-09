"""UI web locale: chat con l'agente + camere + STOP.   uv run python -m agent.server"""
import argparse, asyncio, json, contextlib, time
from pathlib import Path
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, Response, StreamingResponse

from .tools import Sim
from .core import AgentSession

STATIC = Path(__file__).parent / "static"
CRLF = bytes((13, 10))


def make_app(model, effort, speed=1.0, scene="pick", n_dominoes=6):
    state = {}

    @contextlib.asynccontextmanager
    async def lifespan(app):
        state["sim"] = Sim(scene, n_dominoes)
        state["sim"].loop = asyncio.get_running_loop()
        state["sim"].robot.realtime = speed          # 1.0 = tempo reale, 2.0 = doppia velocita', 0 = il piu' veloce possibile
        state["agent"] = AgentSession(state["sim"], model=model, effort=effort)
        await state["agent"].start()
        yield
        await state["agent"].close()
        state["sim"].close()                         # libera i renderer OpenGL nel thread della simulazione

    app = FastAPI(lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.get("/frame/{cam}.jpg")
    async def frame(cam: str):
        data = state["sim"].latest.get(cam if cam in ("front", "wrist") else "front", b"")
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/stream/{cam}")
    async def stream(cam: str):
        cam = cam if cam in ("front", "wrist") else "front"
        sim = state["sim"]

        async def gen():
            q = asyncio.Queue(maxsize=1)
            sim.subscribers.add(q)
            frames = sim.latest
            try:
                while True:
                    if cam in frames:
                        jpg = frames[cam]
                        yield (b"--f" + CRLF + b"Content-Type: image/jpeg" + CRLF + b"Content-Length: "
                               + str(len(jpg)).encode() + CRLF + CRLF + jpg + CRLF)
                    try:
                        frames = await asyncio.wait_for(q.get(), 0.5)
                    except asyncio.TimeoutError:
                        frames = sim.latest          # heartbeat: il browser mostra una parte solo col boundary successivo
            finally:
                sim.subscribers.discard(q)
        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=f")

    @app.get("/state")
    async def get_state():
        a = state["agent"]
        info = await state["sim"].run(state["sim"].robot.scene_info)
        return {"busy": a.busy, "cost": a.cost, "model": a.model, "effort": a.effort, "n": len(a.events),
                "scene": state["sim"].robot.scene, "info": info}

    @app.get("/events")
    async def events(since: int = 0):
        async def gen():
            i = since
            while True:
                evs = state["agent"].events
                while i < len(evs):
                    yield f"data: {json.dumps(evs[i], ensure_ascii=False, default=str)}\n\n"; i += 1
                await asyncio.sleep(0.25)
        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.post("/task")
    async def task(req: Request):
        body = await req.json()
        try:
            state["agent"].submit(body["prompt"])
        except RuntimeError as e:
            return Response(str(e), status_code=409)
        return {"ok": True}

    @app.post("/stop")
    async def stop(req: Request):
        body = await req.json() if (await req.body()) else {}
        await state["agent"].stop(go_home=bool(body.get("home")))
        return {"ok": True}

    @app.post("/shuffle")
    async def shuffle():
        if state["agent"].busy:
            return Response("agente al lavoro", status_code=409)
        await state["sim"].run(state["sim"].robot.shuffle)
        state["agent"].emit("system", text="Scena rimescolata.")
        return {"ok": True}

    @app.post("/new")
    async def new():
        if state["agent"].busy:
            return Response("agente al lavoro", status_code=409)
        await state["agent"].new_conversation()
        return {"ok": True}

    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--scene", choices=["pick", "domino", "letters"], default="pick")
    ap.add_argument("--dominoes", type=int, default=6, help="numero di domino (scena domino)")
    ap.add_argument("--blocks", type=int, default=6, help="numero di cubetti con lettere (scena letters)")
    ap.add_argument("--speed", type=float, default=1.0, help="velocita' della simulazione (1 = tempo reale, 0 = massima)")
    a = ap.parse_args()
    uvicorn.run(make_app(a.model, a.effort, a.speed, a.scene, a.blocks if a.scene == "letters" else a.dominoes), host="127.0.0.1", port=a.port, log_level="warning",
                timeout_graceful_shutdown=2)   # gli stream MJPEG/SSE non finiscono mai: senza questo Ctrl+C resta appeso
