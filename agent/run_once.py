"""Test end-to-end senza UI: uv run python -m agent.run_once "istruzione" """
import asyncio, sys, json
sys.stdout.reconfigure(encoding='utf-8')
from .tools import Sim
from .core import AgentSession
from sim.scene import BOX_CENTER


async def main(prompt):
    sim = Sim(); ag = AgentSession(sim, max_budget_usd=2.0)
    if '--shuffle' in sys.argv: sim.robot.shuffle(); print('block start (hidden from agent):', sim.robot.block_pos().round(3))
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
    b = sim.robot.block_pos(); cx, cy = BOX_CENTER
    ok = abs(b[0]-cx) < 0.06 and abs(b[1]-cy) < 0.06 and b[2] < 0.05
    print("GROUND TRUTH block", b.round(3), "box", (cx, cy), "->", "IN BOX" if ok else "NOT IN BOX")
    await ag.close(); sim.close()

asyncio.run(main(sys.argv[1]))
