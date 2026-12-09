"""Test end-to-end senza UI: uv run python -m agent.run_once "istruzione" [--shuffle] [--scene domino|letters] [--blocks N]"""
import asyncio, sys, json
sys.stdout.reconfigure(encoding='utf-8')
from .tools import Sim
from .core import AgentSession
from sim.scene import BOX_CENTER


async def main(prompt):
    scene = sys.argv[sys.argv.index('--scene') + 1] if '--scene' in sys.argv else 'pick'
    n = int(sys.argv[sys.argv.index('--blocks') + 1]) if '--blocks' in sys.argv else 6
    sim = Sim(scene, n); ag = AgentSession(sim, max_budget_usd=50.0)
    if '--shuffle' in sys.argv: sim.robot.shuffle(); print('start (hidden from agent):', sim.robot.scene_info())
    await ag.start()
    ag.submit(prompt); seen = 0
    while ag.busy or seen < len(ag.events):
        while seen < len(ag.events):
            e = ag.events[seen]; seen += 1
            k = e["kind"]
            if k == "tool_use": print("  >", e["name"], json.dumps(e["input"])[:150])
            elif k == "tool_result": print("  <", ("ERR " if e["error"] else "") + e["text"][:160].replace("\n", " "))
            elif k in ("text", "error", "result"): print(f"[{k}]", (e.get("text") or e.get("subtype") or "")[:400], e.get("cost", ""))
        await asyncio.sleep(0.2)
    print("GROUND TRUTH:", sim.robot.scene_info())
    await ag.close(); sim.close()

asyncio.run(main(sys.argv[1]))
