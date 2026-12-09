"""Spinta scriptata sulla fila di domino: uv run python sim/test_domino.py"""
import sys, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.backend import SimRobot

def shot(r, name, cam="front"):
    Path("out").mkdir(exist_ok=True)
    cv2.imwrite(f"out/{name}.png", cv2.cvtColor(r.frame(cam), cv2.COLOR_RGB2BGR))

if __name__ == "__main__":
    print("dx = offset in x del punto di presa rispetto alla fila (la lama sta ~1.7 cm verso la base)")
    for dx in (0.0, 0.02, 0.035):
        r = SimRobot(scene="domino", n_dominoes=6); r.realtime = 0
        if dx == 0.0: shot(r, "domino_start")
        r.gripper(False, 0.6)                               # ganasce chiuse = lama
        x, z = 0.25 + dx, 0.045
        r.move_to(x, 0.14, 0.10); r.move_to(x, 0.14, z)      # accanto al capo + della fila (y=+0.075)
        try:
            r.move_to(x, -0.12, z)                           # spazzata lungo la fila
        except Exception as e:
            print("  sweep:", type(e).__name__, e)
        r._run(2.0)
        print(f"dx={dx:+.3f}: fallen {r.fallen_dominoes()}/{r.n_dominoes}   ({r.scene_info()})")
        if dx == 0.02: shot(r, "domino_end")
