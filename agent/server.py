"""UI web locale: chat con l'agente + camere + STOP.   uv run python -m agent.server"""
import argparse, asyncio, json, contextlib, time
from pathlib import Path
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, Response, StreamingResponse

from .tools import Sim
from .core import AgentSession

STATIC = Path(__file__).parent / "static"


def make_app(model, effort):
    state = {}

    @contextlib.asynccontextmanager
    async def lifespan(app):
        state["sim"] = Sim()
        state["agent"] = AgentSession(state["sim"], model=model, effort=effort)
        await state["agent"].start()
        yield
        await state["agent"].close()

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

        async def gen():
            seen, last = -1, 0.0
            while True:
                sim = state["sim"]
                # nuovo frame, oppure heartbeat ogni 0.5 s: il browser mostra una parte solo quando
                # arriva il boundary della successiva, quindi su scena ferma servirebbe un rinvio
                if cam in sim.latest and (sim.version != seen or time.monotonic() - last > 0.5):
                    seen, last = sim.version, time.monotonic()
                    jpg = sim.latest[cam]
                    yield (b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode()
                           + b"\r\n\r\n" + jpg + b"\r\n")
                await asyncio.sleep(0.03)
        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=f")

    @app.get("/state")
    async def get_state():
        a = state["agent"]
        return {"busy": a.busy, "cost": a.cost, "model": a.model, "effort": a.effort, "n": len(a.events)}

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
    a = ap.parse_args()
    uvicorn.run(make_app(a.model, a.effort), host="127.0.0.1", port=a.port, log_level="warning")
