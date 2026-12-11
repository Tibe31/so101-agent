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

## How the model controls the robot

Short version: **Claude never sends motor commands.** It only reads text and images and calls a handful of functions ("tools"). Ordinary code turns those calls into joint movements. There is no trained robot policy: the intelligence is a general-purpose vision-language model that is told, in plain language, what the robot can do.

**1. The prompt tells the model what world it is in.** Before your task, the model receives a system prompt (`agent/prompt.py`) that explains the coordinate frame (metres, x forward, y left, z up, origin at the robot base), the size of the objects, the workspace limits, what each tool does, and a working method ("look first, move above the object, descend, close the gripper, lift, check the result"). Your sentence ("put the cube with the first letter of the alphabet at the left") is added after it.

**2. The model sees through tools.** `get_frame` returns a camera image (front or wrist) that the model looks at like any picture. `pixel_to_table` converts a pixel of the front camera into table coordinates (x, y), so "the cube I see at pixel (412, 230)" becomes "x=0.24, y=-0.05". For finer reading the model can run short OpenCV snippets on the frames (`run_python`), for example to crop and zoom on a letter.

**3. The model acts through tools.** `move_to(x, y, z, pitch, roll)` asks the gripper to go to a point in space; `gripper` opens or closes the jaws; `go_home` and `get_state` do what they say. Behind `move_to` there is inverse kinematics: a solver that finds the five joint angles that put the gripper at the requested point and orientation. The model reasons in "where", the code computes "how".

**4. Every call returns feedback, and the model decides the next step.** A tool result contains the achieved position, errors and warnings (for example "the gripper is tilted, do not descend" or "you are probably touching the table"), plus a new image when the model asks for one. The model reads it and chooses the next call. This repeats until it considers the task done or fails:

```
you:     "pick up the gray cube and put it in the box"
model:   get_frame(front)                       -> image: a cube at the right, a blue box at the left
model:   pixel_to_table(412, 230)               -> x=0.24, y=-0.05
model:   gripper("open")                        -> ok
model:   move_to(0.24, -0.05, 0.07)             -> reached, error 1 mm
model:   move_to(0.24, -0.05, 0.02)             -> reached
model:   gripper("close")                       -> closed on an object
model:   move_to(0.24, -0.05, 0.10) ...         -> lifted
model:   (moves above the box, opens the gripper)
model:   get_frame(front)                       -> image: the cube is in the box
model:   "Done."
```

**5. Code keeps the robot safe.** The model can only call the tools above, never the simulator or the motors directly. Each `move_to` is checked against a workspace box, only one motion runs at a time, movements are interpolated at a limited speed, and a STOP button interrupts the agent and freezes the arm. The agent never receives simulation ground truth: like on a real robot it only has images and its own estimates, so it has to verify its work by looking.

### Where do the tools come from?

They are not built into Claude: they are plain Python functions written in this repo and *offered* to the model.

1. **Defined** in `agent/tools.py`: each tool is a function with a `@tool(name, description, parameter schema)` decorator. The name, description and schema are exactly what the model reads to learn that the tool exists and how to call it.
2. **Published** with `create_sdk_mcp_server(...)`, which bundles them into a small [MCP](https://modelcontextprotocol.io) server (a standard way to give tools to a model). It runs inside the same process, not as an external service.
3. **Registered** in `agent/core.py`: the Claude Agent SDK session is started with `mcp_servers={"robot": ...}`, an allow-list of these tools, and `tools=[]`, so the model has none of Claude Code's built-in tools (no files, no shell), only the robot ones.
4. **Called**: the model never executes anything. It answers with a structured message such as "call `pixel_to_table` with u=412, v=230"; our process runs the matching function and sends the result (text or image) back to the model.

```
model  --"call get_frame(front)"-->  agent/tools.py  -->  RobotAPI  -->  SimRobot  -->  MuJoCo renders an image
model  <--------- JPEG image -----------------------------------------------------------------'
```

What two of them do inside (`sim/backend.py`):

- `get_frame` asks MuJoCo to render the scene from the camera's point of view and returns it as a JPEG. On a real robot this would be a webcam frame.
- `pixel_to_table` is plain geometry, no intelligence: the pixel becomes a ray leaving the camera (from its position, orientation and field of view), and the point where the ray meets the plane at height `z` is the world position (x, y). This is why a real robot needs **camera calibration**: the real camera pose and lens parameters replace the simulated ones.

In short: **text prompt → model reasoning → tool call → code (IK, limits) → simulated arm → camera image → back to the model.** The same loop is what a real robot would use; only the last two links change (see *Roadmap: real robot*).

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
