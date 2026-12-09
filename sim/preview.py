import sys, mujoco, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.scene import build_model, HOME, JOINTS

m = build_model(); d = mujoco.MjData(m)
for n, v in zip(JOINTS, HOME):
    d.qpos[m.joint(n).qposadr[0]] = v
    d.ctrl[m.actuator(n).id] = v
for _ in range(1000):
    mujoco.mj_step(m, d)
out = Path(__file__).resolve().parent.parent / "out"; out.mkdir(exist_ok=True)
with mujoco.Renderer(m, 480, 640) as r:
    for cam in ("front", "wrist"):
        r.update_scene(d, camera=cam)
        cv2.imwrite(str(out / f"{cam}.png"), cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR))
print("block", d.body("block").xpos, "grip", d.site("gripperframe").xpos)
