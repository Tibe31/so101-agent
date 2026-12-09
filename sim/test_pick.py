import sys, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.backend import SimRobot, GRIPPER_PREGRASP
from sim.scene import BOX_CENTER

def save(r, name, cam="front"):
    Path("out").mkdir(exist_ok=True)
    cv2.imwrite(f"out/{name}.png", cv2.cvtColor(r.frame(cam), cv2.COLOR_RGB2BGR))

r = SimRobot(); r.realtime = 0   # test: piu' veloce possibile
bx, by, _ = r.block_pos(); cx, cy = BOX_CENTER
r.gripper(GRIPPER_PREGRASP)
print("above block err", round(r.move_to(bx, by, 0.10), 4))
print("down err", round(r.move_to(bx, by, 0.015), 4), "block", r.block_pos().round(3))
r.gripper(False, 1.0);  print("closed, block", r.block_pos().round(3))
r.move_to(bx, by, 0.12); print("lifted, block", r.block_pos().round(3))
r.move_to(cx, cy, 0.12); print("over box, block", r.block_pos().round(3))
r.gripper(True, 1.0); r._run(1.0)
fb = r.block_pos()
print("final block", fb.round(3), "box", (cx, cy))
inbox = abs(fb[0]-cx) < 0.06 and abs(fb[1]-cy) < 0.06 and fb[2] < 0.05
print("RESULT:", "block in box" if inbox else "FAILED")
save(r, "end_front")
