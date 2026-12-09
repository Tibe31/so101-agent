"""ESPERIMENTO (non ancora riuscito): rimettere in piedi un domino sdraiato con pitch/roll.

Esiti noti: con domino da 0.8 cm le ganasce non lo afferrano (il pad mobile passa sopra); con 3x1.4x6 cm la presa
riesce solo a TCP z=0.012; a pinza orizzontale (pitch 1.57) vicino alla base l'elbow e' al limite e satura la coppia.
    uv run python sim/test_restand.py"""
import sys, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.backend import SimRobot, GRIPPER_PREGRASP

def up(r):  # componente verticale dell'asse alto del domino: 1 = in piedi, 0 = sdraiato
    return float(abs(r.d.body("domino0").xmat.reshape(3, 3)[2, 2]))

def shot(r, name, cam="front"):
    Path("out").mkdir(exist_ok=True)
    cv2.imwrite(f"out/{name}.png", cv2.cvtColor(r.frame(cam), cv2.COLOR_RGB2BGR))

if __name__ == "__main__":
    r = SimRobot(scene="domino", n_dominoes=1); r.realtime = 0
    # domino sdraiato: asse lungo (5 cm) lungo x (radiale), larghezza lungo y, faccia grande a terra
    r._set_free("domino0", [0.25, 0.0, 0.004], [0.5, 0.5, 0.5, 0.5]); r._run(0.5)
    print("start: standing-ness", round(up(r), 2))
    R = 1.57
    r.gripper(GRIPPER_PREGRASP, 0.6)
    r.move_to(0.25, 0.0, 0.10, roll=R); r.move_to(0.25, 0.0, 0.016, roll=R)
    r.gripper(False, 0.8); print("grasped, pos", r.d.body("domino0").xpos.round(3))
    r.move_to(0.25, 0.0, 0.10, roll=R); print("lifted, pos", r.d.body("domino0").xpos.round(3))
    err = r.move_to(0.25, 0.0, 0.10, pitch=1.57, roll=R); print("tilted 90deg: err", round(err, 4), "standing-ness", round(up(r), 2), "pitch", round(r.orientation()[0], 2))
    shot(r, "restand_tilted")
    err = r.move_to(0.25, 0.0, 0.030, pitch=1.57, roll=R); print("lowered: err", round(err, 4), "pos", r.d.body("domino0").xpos.round(3), "standing-ness", round(up(r), 2))
    r.gripper(GRIPPER_PREGRASP, 0.8); r._run(0.5)
    print("released: pos", r.d.body("domino0").xpos.round(3), "standing-ness", round(up(r), 2))
    r.move_to(0.20, 0.0, 0.045, pitch=1.57, roll=R)
    r._run(1.5)
    print("FINAL standing-ness", round(up(r), 2), "->", "IN PIEDI" if up(r) > 0.9 else "NON in piedi")
    shot(r, "restand_end")
