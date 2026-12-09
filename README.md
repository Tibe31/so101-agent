# so101-agent

A Claude agent that controls an **SO-ARM101 (SO-101)** robot arm in a **MuJoCo** simulation, through a small set of tools and a live web UI. You type a task in natural language ("pick up the gray cube and put it in the box", "knock over all the dominoes"); the model looks at the cameras, decides, moves the arm and checks the result. No trained policy involved.

![demo](docs/demo.gif)

*Scripted demo: the gripper gently touches only the first domino and the chain reaction does the rest. Front camera (left), wrist camera (right).*

![letters demo](docs/demo_letters.gif)

*Real agent run in the **letters** scene (played at 2x): the model reads the letters from the cameras, picks the cube with the first letter of the alphabet and puts it at the requested spot. The caption shows the task and the last tool call.*

![UI](docs/ui.png)

*The web UI during a real agent run: live cameras on the left, tool calls and reasoning on the right.*

Simulation only for now. The idea is to prototype the agent loop, tools and safety limits in simulation first, then swap in a real LeRobot backend.

## Features

- MuJoCo scene built programmatically (`MjSpec`), native on Windows/Linux/macOS, no WSL or GPU needed.
- Three scenes: **pick** (gray cube into a blue box), **domino** (a row of dominoes) and **letters** (4 cm cubes with a letter on every face, random letters, colors and positions at every run, so you can ask for sorting, spelling words, picking by letter or color).
- Two cameras: a fixed front camera and a wrist camera. The agent gets frames, a pixel-to-table conversion for the front camera, and can run short OpenCV snippets on them.
- Restricted tool API for the agent (`get_frame`, `pixel_to_table`, `move_to`, `gripper`, `go_home`, `get_state`, `run_python`). The agent never sees simulation ground truth.
- `move_to(x, y, z, pitch, roll)`: damped-least-squares IK for 5 joints, with an optional gripper tilt and wrist roll.
- Safety: workspace box, one motion command at a time, a STOP button that interrupts the agent and freezes the arm.
- Smooth ~25 fps MJPEG streaming of both cameras to the browser.

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/) and a Claude Code login (see *Authentication*). Everything runs inside the uv virtualenv.

```bash
git clone https://github.com/Tibe31/so101-agent.git
cd so101-agent

# robot model (not versioned here, see assets/README.md)
git clone --depth 1 https://github.com/TheRobotStudio/SO-ARM100.git assets/SO-ARM100

uv sync
uv run python -m agent.server --scene domino --dominoes 6
```

Then open <http://localhost:8000>.

### Server options

| option | default | meaning |
|---|---|---|
| `--scene {pick,domino,letters}` | `pick` | which scene to build |
| `--dominoes N` | `6` | number of dominoes (domino scene) |
| `--blocks N` | `6` | number of lettered cubes (letters scene) |
| `--model` | `claude-opus-5-5` | Claude model |
| `--effort` | `medium` | reasoning effort |
| `--port` | `8000` | web UI port |
| `--speed` | `1.0` | simulation speed, `1` = real time, `0` = as fast as possible |

### Headless run and tests

```bash
uv run python -m agent.run_once "pick up the gray cube and put it in the box" --shuffle
uv run python -m agent.run_once "knock over all the dominoes" --scene domino

uv run python sim/test_pick.py      # scripted pick and place
uv run python sim/test_domino.py    # scripted pushes on the row
uv run --with pillow python sim/make_demo.py   # regenerates docs/demo.gif
uv run --with pillow python -m agent.make_demo        # records docs/demo_letters.gif from a real agent run (uses your Claude quota)
```

`sim/test_restand.py` is an unfinished experiment (re-standing a fallen domino), see *Limitations*.

## Authentication

The agent uses the [Claude Agent SDK](https://docs.claude.com/en/api/agent-sdk/overview) and, by default, the login of the local Claude Code installation, so no API key is needed for personal experiments. Check Anthropic's current terms before offering this to other people: the Agent SDK documentation steers third-party products to API-key authentication.

The cost shown in the UI is an **estimate** at API list prices. With a subscription login it consumes your plan's usage quota instead of being billed per token. `max_budget_usd` in `agent/core.py` is a safety cap on that estimate.

## How it works

```
browser  <-- MJPEG + SSE -->  agent/server.py (FastAPI)
                                   |
                              agent/core.py   Claude Agent SDK session (system prompt, tools, STOP)
                                   |
                              agent/tools.py  restricted RobotAPI + MCP tools, motion lock
                                   |
                              sim/backend.py  SimRobot: physics, IK, rendering, real-time pacing
                                   |
                              sim/scene.py    MJCF robot + table, objects, cameras (MjSpec)
```

- `sim/scene.py` builds scenes in code. New scene: add a branch in `build_spec`.
- `agent/prompt.py` is the system prompt: coordinate frame, tool semantics, working method and per-scene hints. Object sizes there must match `sim/scene.py`.
- All simulation and rendering calls run on a single dedicated thread (the OpenGL context is bound to the thread that created it).
- `run_python` executes agent-written code in-process. That is acceptable in simulation only; it must be restricted or removed before driving a real robot.

## Limitations

- The agent can tilt the gripper and rotate the wrist, but **re-standing a lying domino does not work yet**: the pads clamp it by penetration rather than with a clean flat grip, it slips out after about 0.2 rad of tilt, and a horizontal gripper close to the base saturates the `elbow_flex` torque.
- Pick works with a 3 cm cube. Grasping thin objects is fragile.
- The real-robot backend (LeRobot, camera calibration) does not exist yet.

## Roadmap: real robot

Not implemented. The agent, prompt, tool interface, server and UI are meant to carry over unchanged; what changes is the backend behind `RobotAPI`. It is not a drop-in swap, and the real work is calibration and safety:

1. **Real backend.** A `RealRobot` class with the same interface as `SimRobot` (`frame`, `move_to`, `gripper`, `go_home`, `tcp`, `orientation`, `stop_event`) that sends joint targets to the servos through [LeRobot](https://github.com/huggingface/lerobot) and reads the real state. The MuJoCo model can still be used for kinematics (IK) only.
2. **Front camera calibration.** `pixel_to_table` currently uses the exact simulated camera pose. A real camera needs intrinsics and extrinsics (e.g. an ArUco board on the table); without it the agent's positions are off. The wrist camera is used for visual checks only.
3. **Accuracy and grasping.** Real servos have backlash and load-dependent error, so commanded and actual poses differ; grasp force and friction differ from the simulation. Expect to tune pad height, approach heights and gripper presets.
4. **Safety.** Remove or sandbox `run_python`; add speed and torque limits, a table-collision check, and a physical emergency stop (the software STOP is not enough on hardware). Start with reduced speed and the operator's hand on the power switch.
5. **Prompt and workspace.** Re-measure the workspace limits, object sizes and heights, and update `agent/prompt.py` and `WORKSPACE` accordingly.

## License and credits

Released under the [MIT License](LICENSE). Robot model from [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache-2.0). Inspired by a YouTube demo of a vision-language model driving an SO-101 in Isaac Sim.
