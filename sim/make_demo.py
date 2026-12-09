"""Genera docs/demo.gif: tocco leggero sul primo domino: la reazione a catena abbatte gli altri, camere front + wrist.

    uv run --with pillow python sim/make_demo.py
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.backend import SimRobot

W, H, KEEP_EVERY = 640, 480, 2          # risoluzione di SimRobot; la GIF viene ridotta a OUT_W
OUT_W = 760

if __name__ == "__main__":
    r = SimRobot(scene="domino", n_dominoes=6, width=W, height=H); r.realtime = 0
    frames, n = [], [0]

    def grab():
        n[0] += 1
        if n[0] % KEEP_EVERY == 0:
            both = np.hstack([r.stream_frame("front"), r.stream_frame("wrist")])
            im = Image.fromarray(both); frames.append(im.resize((OUT_W, round(im.height * OUT_W / im.width)), Image.LANCZOS))
    r.frame_hook = grab

    r._run(0.8)
    r.gripper(False, 0.6)                                  # ganasce chiuse = lama
    x, z = 0.27, 0.045                                      # lama al centro della larghezza dei domino
    r.move_to(x, 0.16, 0.10); r.move_to(x, 0.16, z)         # accanto al primo domino (capo +y)
    r.move_to(x, 0.10, z, seconds=2.5)                      # tocco lento: solo il primo domino, la catena fa il resto
    r._run(0.4)
    r.move_to(x, 0.16, z, seconds=1.0)                      # il braccio si ritira mentre i domino cadono
    r.move_to(x, 0.16, 0.12)
    r._run(2.5)
    r.go_home()
    print("fallen:", r.fallen_dominoes(), "frames:", len(frames), "size:", frames[0].size)

    out = Path("docs/demo.gif"); out.parent.mkdir(exist_ok=True)
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=96) for f in frames]
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=int(1000 * 0.04 * KEEP_EVERY), loop=0, optimize=True)
    print(out, round(out.stat().st_size / 1e6, 2), "MB")
