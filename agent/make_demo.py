"""Genera una GIF di una VERA esecuzione dell'agente nella scena letters (consuma quota Claude).

    uv run --with pillow python -m agent.make_demo [--out docs/demo_letters.gif] [--seed N]

Cerca un layout riproducibile (seed) in cui il cubetto con la lettera alfabeticamente prima sia ben raggiungibile
e il centro del tavolo libero, poi chiede all'agente di portarcelo. Camere front + wrist, con in basso il compito
e l'ultimo tool chiamato dall'agente.
"""
import argparse, asyncio, sys, time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.scene import letter_layout
from agent.tools import Sim
from agent.core import AgentSession

TARGET = (0.25, 0.0)
OUT_W, STRIP, KEEP_EVERY = 760, 46, 2


def find_seed(n=6):
    """Layout in cui il cubetto 'primo nell'alfabeto' e' raggiungibile e il centro del tavolo e' libero."""
    for seed in range(500):
        lay = letter_layout(n, np.random.default_rng(seed))
        first = min(lay, key=lambda t: t[0])
        _, _, x, y, _ = first
        free = all(np.hypot(t[2] - TARGET[0], t[3] - TARGET[1]) > 0.10 for t in lay)
        if free and 0.19 <= x <= 0.31 and abs(y) <= 0.17 and np.hypot(x - TARGET[0], y - TARGET[1]) > 0.12:
            return seed, first[0]
    raise RuntimeError("nessun seed adatto")


def caption(img, task, action):
    """Aggiunge sotto l'immagine una striscia nera con il compito e l'ultima azione dell'agente."""
    h, w = img.shape[:2]
    out = np.zeros((h + STRIP, w, 3), np.uint8); out[:h] = img
    cv2.putText(out, task, (8, h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(out, action, (8, h + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 200, 255), 1, cv2.LINE_AA)
    return out


async def record(seed, letter, out_path):
    task = "Pick up the cube with the letter that comes first in the alphabet and put it at x=0.25, y=0.00."
    sim = Sim("letters", 6)
    sim.robot.realtime = 0
    sim.pool.submit(lambda: sim.robot.shuffle(np.random.default_rng(seed))).result()
    sim.pool.submit(sim.publish).result()
    ag = AgentSession(sim, max_budget_usd=50.0)
    frames, n, shown = [], [0], ["thinking..."]

    def grab():
        n[0] += 1
        evs = ag.events
        for e in reversed(evs):                          # ultima azione dell'agente
            if e.get("kind") == "tool_use":
                args = " ".join(f"{k}={round(v, 3) if isinstance(v, float) else v}" for k, v in e["input"].items() if k != "code")
                shown[0] = f"> {e['name']} {args}"[:100]
                break
        if n[0] % KEEP_EVERY == 0:
            both = np.hstack([sim.robot.stream_frame("front"), sim.robot.stream_frame("wrist")])
            both = cv2.resize(both, (OUT_W, round(both.shape[0] * OUT_W / both.shape[1])), interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(caption(both, task, shown[0])))

    base_hook = sim.robot.frame_hook
    sim.robot.frame_hook = lambda: (base_hook(), grab())
    first = np.hstack([sim.pool.submit(lambda: sim.robot.stream_frame("front")).result(),
                       sim.pool.submit(lambda: sim.robot.stream_frame("wrist")).result()])
    first = cv2.resize(first, (OUT_W, round(first.shape[0] * OUT_W / first.shape[1])), interpolation=cv2.INTER_AREA)
    start = Image.fromarray(caption(first, task, "(the agent has not moved yet)"))
    await ag.start(); ag.submit(task); t0 = time.time()
    while ag.busy or time.time() - t0 < 3:
        await asyncio.sleep(0.3)
    truth = sim.pool.submit(sim.robot.letter_positions).result()
    cube = next(t for t in truth if t[0] == letter)
    dist = float(np.hypot(cube[2] - TARGET[0], cube[3] - TARGET[1]))
    cost = ag.cost
    await ag.close(); sim.close()
    print(f"seed {seed}: letter {letter} ends {dist*100:.1f} cm from target; frames {len(frames)}; est. cost ${cost:.2f}")
    if dist > 0.03 or len(frames) < 20:
        return False
    frames = [start] * 12 + frames + [frames[-1]] * 12
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=96) for f in frames]
    out_path.parent.mkdir(exist_ok=True)
    pal[0].save(out_path, save_all=True, append_images=pal[1:], duration=40 * KEEP_EVERY, loop=0, optimize=True)
    print(out_path, round(out_path.stat().st_size / 1e6, 2), "MB")
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/demo_letters.gif")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    seed, letter = (a.seed, None) if a.seed is not None else find_seed()
    if letter is None:
        letter = min(letter_layout(6, np.random.default_rng(seed)), key=lambda t: t[0])[0]
    sys.exit(0 if asyncio.run(record(seed, letter, Path(a.out))) else 1)
