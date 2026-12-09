"""Sessione agente: ClaudeSDKClient + tool robot + registro eventi per la UI."""
import asyncio, time
from claude_agent_sdk import (ClaudeSDKClient, ClaudeAgentOptions, AssistantMessage, UserMessage, ResultMessage,
                              TextBlock, ToolUseBlock, ToolResultBlock)
from .tools import Sim, build_server, ALLOWED
from .prompt import build_prompt


class AgentSession:
    def __init__(self, sim: Sim, model="claude-opus-5-5", effort="medium", max_budget_usd=50.0, max_turns=400):
        self.sim, self.model, self.effort = sim, model, effort
        self.max_budget_usd, self.max_turns = max_budget_usd, max_turns
        self.server = build_server(sim)
        self.client: ClaudeSDKClient | None = None
        self.events: list[dict] = []
        self.busy = False
        self.cost = 0.0
        self._task: asyncio.Task | None = None

    def _options(self):
        return ClaudeAgentOptions(
            model=self.model, effort=self.effort, system_prompt=build_prompt(self.sim.robot.scene, self.sim.robot.n_dominoes),
            mcp_servers={"robot": self.server}, allowed_tools=ALLOWED,
            tools=[],                       # nessun tool built-in: niente file/bash, solo il robot
            setting_sources=[],             # non carica CLAUDE.md / memoria / skill dell'utente
            permission_mode="default", max_turns=self.max_turns, max_budget_usd=self.max_budget_usd,
        )

    def emit(self, kind, **data):
        self.events.append({"i": len(self.events), "t": time.time(), "kind": kind, **data})

    async def start(self):
        self.client = ClaudeSDKClient(options=self._options())
        await self.client.connect()

    async def close(self):
        if self.client:
            await self.client.disconnect()
            self.client = None

    async def new_conversation(self):
        await self.close(); await self.start(); self.cost = 0.0
        self.emit("system", text="Nuova conversazione.")

    def submit(self, prompt: str):
        if self.busy:
            raise RuntimeError("l'agente sta gia' lavorando")
        self.busy = True
        self.emit("user", text=prompt)
        self._task = asyncio.create_task(self._run(prompt))

    async def _run(self, prompt):
        try:
            await self.client.query(prompt)
            async for m in self.client.receive_response():
                if isinstance(m, AssistantMessage):
                    for b in m.content:
                        if isinstance(b, TextBlock) and b.text.strip():
                            self.emit("text", text=b.text)
                        elif isinstance(b, ToolUseBlock):
                            self.emit("tool_use", name=b.name.removeprefix("mcp__robot__"), input=b.input)
                elif isinstance(m, UserMessage) and isinstance(m.content, list):
                    for b in m.content:
                        if isinstance(b, ToolResultBlock):
                            txt = b.content if isinstance(b.content, str) else " ".join(
                                c.get("text", "[immagine]") for c in (b.content or []) if isinstance(c, dict))
                            self.emit("tool_result", text=txt[:600], error=bool(b.is_error))
                elif isinstance(m, ResultMessage):
                    self.cost += m.total_cost_usd or 0.0
                    self.emit("result", subtype=m.subtype, is_error=m.is_error, cost=self.cost, text=getattr(m, "result", None))
        except Exception as e:
            self.emit("error", text=f"{type(e).__name__}: {e}")
        finally:
            self.sim.robot.stop_event.clear()
            self.busy = False

    async def stop(self, go_home=False):
        """STOP immediato: ferma il robot al volo e interrompe l'agente."""
        self.sim.robot.stop_event.set()
        if self.busy and self.client:
            try:
                await self.client.interrupt()
            except Exception as e:
                self.emit("error", text=f"interrupt: {e}")
        if self._task:
            await asyncio.wait({self._task}, timeout=15)
        self.sim.robot.stop_event.clear()
        self.emit("system", text="STOP.")
        if go_home:
            await self.sim.run(self.sim.robot.go_home)
            self.emit("system", text="Braccio riportato in home.")
