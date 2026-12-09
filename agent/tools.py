"""Tool MCP in-process che l'agente Claude usa per vedere e muovere il robot.

Tutto il simulatore vive in UN thread dedicato: il contesto OpenGL di MuJoCo deve essere
usato dallo stesso thread che l'ha creato. Il backend reale (LeRobot) potra' sostituire
`RobotAPI` senza cambiare i tool.
"""
import asyncio, base64, contextlib, functools, io, traceback
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from claude_agent_sdk import tool, create_sdk_mcp_server, ToolAnnotations

from sim.backend import SimRobot, GRIPPER_OPEN, GRIPPER_CLOSED, GRIPPER_PREGRASP

GRIPPER_PRESETS = {"open": GRIPPER_OPEN, "pregrasp": GRIPPER_PREGRASP, "closed": GRIPPER_CLOSED}


class RobotAPI:
    """Superficie ristretta del robot, identica in sim e (in futuro) sul reale.
    Volutamente NON espone la posizione vera degli oggetti: l'agente deve vederla."""

    def __init__(self, robot: SimRobot):
        self._r = robot

    def frame(self, camera="front"):                 # RGB uint8 HxWx3
        return self._r.frame(camera)

    def pixel_to_table(self, u, v, z=0.0):           # camera front -> (x, y, z) in metri
        return self._r.pixel_to_table(u, v, z, "front")

    def move_to(self, x, y, z, pitch=0.0, roll=0.0):
        return self._r.move_to(x, y, z, pitch, roll)

    def orientation(self):                           # (pitch, roll) attuali in rad
        return self._r.orientation()

    def gripper(self, state):
        return self._r.gripper(GRIPPER_PRESETS[state] if isinstance(state, str) else state)

    def go_home(self):
        return self._r.go_home()

    def tcp(self):
        return self._r.tcp().copy()

    def jaw_angle(self):
        return float(self._r.d.qpos[self._r.m.joint("gripper").qposadr[0]])


class Sim:
    def __init__(self, scene="pick", n_dominoes=6):
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="sim")
        self.robot: SimRobot = self.pool.submit(lambda: SimRobot(scene=scene, n_dominoes=n_dominoes)).result()
        self.api = RobotAPI(self.robot)
        self.latest: dict[str, bytes] = {}       # ultimo JPEG per camera (scritto dal thread sim)
        self.version = 0                          # incrementa a ogni pubblicazione
        self.loop = None                          # event loop del server (per svegliare gli stream)
        self.subscribers: set = set()             # una asyncio.Queue(1) per ogni stream aperto
        self.robot.frame_hook = self.publish
        self.pool.submit(self.publish).result()

    def publish(self):
        """Chiamata nel thread sim: renderizza le camere (versione leggera) e le consegna agli stream."""
        frames = {}
        for cam in ("front", "wrist"):
            img = cv2.cvtColor(self.robot.stream_frame(cam), cv2.COLOR_RGB2BGR)
            frames[cam] = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        self.latest = frames
        self.version += 1
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self._fanout, frames)

    def _fanout(self, frames):
        """Nel loop del server: consegna l'ultimo frame a ogni stream, scartando quelli non ancora spediti."""
        for q in self.subscribers:
            if q.full():
                q.get_nowait()
            q.put_nowait(frames)

    def close(self):
        """Libera il renderer NEL thread che l'ha creato (contesto OpenGL), poi ferma il thread."""
        self.pool.submit(lambda: (self.robot.renderer.close(), self.robot.stream_renderer.close())).result()
        self.pool.shutdown()

    async def run(self, fn, *a, **k):
        def job():
            try:
                return fn(*a, **k)
            finally:
                self.publish()                   # frame finale dopo ogni azione (anche se interrotta)
        return await asyncio.get_running_loop().run_in_executor(self.pool, job)


def _jpeg_block(img_rgb, quality=85):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return {"type": "image", "data": base64.b64encode(buf.tobytes()).decode("ascii"), "mimeType": "image/jpeg"}


def _text(s, err=False):
    out = {"content": [{"type": "text", "text": s}]}
    if err:
        out["is_error"] = True
    return out


def build_server(sim: Sim):
    api = sim.api
    RO = ToolAnnotations(readOnlyHint=True)
    motion_lock = asyncio.Lock()

    def _guard(handler):
        """Un solo comando di movimento alla volta: se ne arriva un altro mentre uno e' in corso
        (il modello puo' emettere tool call in parallelo) viene rifiutato, cosi' il modello deve
        leggere il risultato di ogni movimento prima di decidere il successivo."""
        @functools.wraps(handler)
        async def wrapped(args):
            if motion_lock.locked():
                return _text("Refused: another motion command is still running. Send motion commands "
                             "(move_to, gripper, go_home) ONE AT A TIME and wait for each result before the next.", err=True)
            async with motion_lock:
                return await handler(args)
        return wrapped

    @tool("get_frame", "Capture an image from a camera. 'front' is a fixed camera facing the robot (640x480); "
          "'wrist' is mounted on the gripper and looks at the jaws.",
          {"type": "object", "properties": {"camera": {"type": "string", "enum": ["front", "wrist"]}},
           "required": ["camera"]}, annotations=RO)
    async def get_frame(args):
        img = await sim.run(api.frame, args["camera"])
        return {"content": [_jpeg_block(img), {"type": "text", "text": f"{args['camera']} camera, {img.shape[1]}x{img.shape[0]} px"}]}

    @tool("pixel_to_table", "Convert a pixel (u=column, v=row) of the FRONT camera to world coordinates (meters) "
          "by intersecting the viewing ray with the horizontal plane at height z. Use z = height of the surface "
          "you actually clicked on (e.g. the top face of an object), z=0 for the table.",
          {"type": "object", "properties": {"u": {"type": "number"}, "v": {"type": "number"},
                                            "z": {"type": "number", "description": "plane height in meters, default 0"}},
           "required": ["u", "v"]}, annotations=RO)
    async def pixel_to_table(args):
        p = await sim.run(api.pixel_to_table, args["u"], args["v"], args.get("z", 0.0))
        return _text(f"x={p[0]:.4f} y={p[1]:.4f} z={p[2]:.4f} (m)")

    @tool("move_to", "Move the grasp point (the point between the open jaws) to world (x, y, z) in meters, optionally "
          "tilting and rotating the gripper. pitch (rad): 0 = gripper pointing straight down (default), larger = tilted "
          "toward horizontal pointing away from the base (1.57 = horizontal); tilts up to about 1.2 rad are reliable, "
          "close to horizontal may be unreachable or sag, so check the pitch reported in the result. roll (rad): rotates "
          "the wrist around the gripper axis; with the gripper pointing down, roll=0 makes the jaws close along the arm's "
          "radial direction (toward/away from the base) and roll=+-1.57 makes them close sideways. The arm moves there and "
          "stops. Returns the final position error and the achieved pitch/roll. Rejects targets outside the safe workspace "
          "x[0.10,0.38] y[-0.30,0.30] z[0.005,0.30], pitch outside [0,1.7], roll outside [-2.7,2.8].",
          {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"},
                                            "pitch": {"type": "number", "description": "rad, default 0"},
                                            "roll": {"type": "number", "description": "rad, default 0"}},
           "required": ["x", "y", "z"]})
    @_guard
    async def move_to(args):
        try:
            err = await sim.run(api.move_to, args["x"], args["y"], args["z"], args.get("pitch", 0.0), args.get("roll", 0.0))
        except ValueError as e:
            return _text(f"Refused: {e}", err=True)
        except Exception as e:                       # incluso Stopped
            return _text(f"Movement aborted: {type(e).__name__}: {e}", err=True)
        p, (pitch, roll) = api.tcp(), api.orientation()
        want = args.get("pitch", 0.0)
        msg = (f"Reached x={p[0]:.4f} y={p[1]:.4f} z={p[2]:.4f}; position error {err*1000:.1f} mm; "
               f"achieved pitch {pitch:.2f} rad, roll {roll:.2f} rad")
        if abs(pitch - want) > 0.1:
            msg += ("\n" f"WARNING: you asked for pitch {want:.2f} but the arm could only reach this point with pitch {pitch:.2f}. "
                    "Far from the base and high above the table the wrist runs out of range and the gripper tilts by itself. "
                    "Do not descend from here to grasp: first move to a lower z (about 0.07 or less) or closer to the base "
                    "and check that the pitch is back to about 0.")
        if err > 0.004:
            msg += ("\n" f"WARNING: position error {err*1000:.0f} mm. The gripper is probably touching the table or an object "
                    "(with a tilted gripper the jaw tips hang below the grasp point: the lowest reachable grasp-point height "
                    "is about 0.016 m at pitch 0, 0.031 at 0.4, 0.039 at 0.8).")
        return _text(msg)

    @tool("gripper", "Set the gripper: 'open' (fully open), 'pregrasp' (a gap just wider than a 3 cm object; too tight for 4 cm ones, use 'open' for those) "
          "or 'closed' (squeezes whatever is between the jaws).",
          {"type": "object", "properties": {"state": {"type": "string", "enum": ["open", "pregrasp", "closed"]}},
           "required": ["state"]})
    @_guard
    async def gripper(args):
        try:
            await sim.run(api.gripper, args["state"])
        except Exception as e:
            return _text(f"Gripper aborted: {e}", err=True)
        return _text(f"gripper {args['state']}, jaw angle now {api.jaw_angle():.2f} rad "
                     "(clearly above 0, e.g. 0.1-0.2 for a 3 cm object or about 0.4 for a 4 cm one, = it is holding something; "
                     "about 0 or below means the jaws closed on nothing)")

    @tool("go_home", "Return the arm to its safe home pose above the table, gripper open.", {})
    @_guard
    async def go_home(args):
        try:
            await sim.run(api.go_home)
        except Exception as e:
            return _text(f"Aborted: {e}", err=True)
        return _text("Arm at home pose.")

    @tool("get_state", "Current grasp-point position (m), gripper pitch/roll and jaw angle (rad).", {}, annotations=RO)
    async def get_state(args):
        p, (pitch, roll) = api.tcp(), api.orientation()
        return _text(f"grasp point x={p[0]:.4f} y={p[1]:.4f} z={p[2]:.4f}; pitch {pitch:.2f} rad, roll {roll:.2f} rad; "
                     f"jaw angle {api.jaw_angle():.2f} rad")

    @tool("run_python", "Run Python in the robot process, e.g. to analyse camera images with OpenCV/numpy. "
          "Available names: robot (frame(cam)->RGB uint8 array, pixel_to_table(u,v,z), move_to, gripper, go_home, tcp()), "
          "np, cv2. Use print() for output. Optionally set a variable `image` (RGB uint8 array) to get it back as a picture "
          "(e.g. an annotated frame). Variables do not persist between calls.",
          {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]})
    async def run_python(args):
        def _exec():
            buf, ns = io.StringIO(), {"robot": api, "np": np, "cv2": cv2}
            try:
                with contextlib.redirect_stdout(buf):
                    exec(compile(args["code"], "<agent>", "exec"), ns)
                return buf.getvalue(), ns.get("image"), None
            except Exception:
                return buf.getvalue(), None, traceback.format_exc(limit=3)
        out, image, err = await sim.run(_exec)
        text = (out[-4000:] if out else "(no output)") + (f"\n--- error ---\n{err}" if err else "")
        blocks = [{"type": "text", "text": text}]
        if isinstance(image, np.ndarray) and image.ndim == 3:
            blocks.insert(0, _jpeg_block(image.astype(np.uint8)))
        return {"content": blocks, **({"is_error": True} if err else {})}

    tools = [get_frame, pixel_to_table, move_to, gripper, go_home, get_state, run_python]
    return create_sdk_mcp_server(name="robot", version="1.0.0", tools=tools)


ALLOWED = [f"mcp__robot__{n}" for n in
           ("get_frame", "pixel_to_table", "move_to", "gripper", "go_home", "get_state", "run_python")]
