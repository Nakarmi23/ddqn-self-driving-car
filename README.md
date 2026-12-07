# Self-Driving Car Simulation with Deep Q-Learning

This project implements a self-driving car simulation using Deep Q-Learning (DQN) reinforcement learning algorithm. The car learns to navigate a custom race track while avoiding collisions and maximizing its score through checkpoints.

## Features

- Realistic car physics simulation with drift mechanics
- Custom race track with checkpoints and scoring system
- Deep Q-Learning (DQN) implementation for autonomous driving
- Manual control mode with keyboard inputs
- Dynamic scoring system with combo multipliers
- Visual feedback for collisions and checkpoint completion

## Requirements

- Python 3.9+ (any CPython 3.9-3.13 works with current PyTorch wheels)
- Dependencies listed in `requirements.txt`:
  - numpy >= 2.0.2
  - torch >= 2.8.0
  - pygame >= 2.6.1
  - pandas >= 2.2 and matplotlib >= 3.8 (only for the comparison report)

## Installation

1. Create and activate a virtual environment:

```bash
# On Windows:
py -3.12 -m venv .venv
.venv\Scripts\activate
# On macOS/Linux:
python3.12 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

This installs the CPU build of PyTorch everywhere, which already includes
GPU support on Apple Silicon Macs (via MPS) with no extra steps. On Windows
or Linux with an NVIDIA GPU, reinstall `torch` from the CUDA wheel index to
enable GPU acceleration instead of CPU:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

(Pick the CUDA tag matching your driver from https://pytorch.org/get-started/locally/
if `cu128` doesn't apply.) The agent auto-detects the best available device
at startup (CUDA > MPS > CPU) — no code changes needed either way.

## Usage

3. Run the simulation:

```bash
python main.py
```

By default the window draws every step at 60 FPS so you can watch. To train faster, set one of these environment variables:

| Variable | Effect | Throughput (CUDA, template5) |
|---|---|---|
| _(none)_ | Draw every step, capped at 60 FPS | ~60 steps/s |
| `RENDER_EVERY=10` | Draw every 10th step, no frame cap | ~390 steps/s |
| `HEADLESS=1` | No window, no drawing, no frame cap | ~470 steps/s |

```bash
HEADLESS=1 python main.py           # bash
$env:HEADLESS=1; python main.py     # PowerShell
```

In headless mode there is no window to close, so stop with Ctrl+C. Training resumes from the last checkpoint (saved every 10 episodes), so anything since then is lost.

#### Seeded, isolated runs

Two more variables make a run reproducible and keep it apart from others:

| Variable | Effect |
|---|---|
| `SEED=N` | Seeds Python, numpy and torch (CPU and CUDA) and turns on deterministic torch kernels, so two runs with the same seed write identical logs |
| `RUN_DIR=path` | Writes this run's `logs/`, `models/` and a `manifest.json` into `path` instead of the working directory |

```bash
HEADLESS=1 SEED=0 RUN_DIR=runs/seed0 python main.py
```

#### Reward design

The reward is pluggable (`game/reward/`, one module per reward design). Two more variables pick it:

| Variable | Effect |
|---|---|
| `REWARD_DESIGN=ID` | The reward design, case-insensitive: `D1` (default, the progress-led reward of ADR 0001), `D2` (track progress along the centreline with a speed²-scaled crash penalty), `D3` (speed along the centreline tangent minus a lane-offset penalty, with D2's crash penalty), `D4` (D2 minus wall-TTC and lane-offset penalties) or `D6` (a thresholded lexicographic DDQN: a safety head on a −1 crash/stall reward, thresholded at `TAU`, ranked above a progress head on D2's reward) |
| `REWARD_CONFIG=name` | One of that design's named configs, default `default` (for D1, the constants the project has always used) |
| `REWARD_CONSTANTS='{"CHECKPOINT_BONUS": 50}'` | A JSON object of constants that override the named config's (how the runner launches sweep configs) |
| `TRAIN_STEPS=N` | The training budget in learning steps, default 1,000,000 |

Each training episode's row in `logs/episode_rewards.csv` records its termination cause (`crash`, `stall` or `truncation`), checkpoints passed, mean speed and the sum of every reward component of the design (`reward_<component>` columns). A log written with other columns is moved to `episode_rewards.old<N>.csv` rather than appended to.

Setting `REWARD_DESIGN` (any design, `D1` included) makes the run a **comparison run**, evaluated on evaluation protocol v1 (ADR 0002) instead of the ordinary single greedy episode every 50 episodes:

- a round every 50k learning steps, plus one when the budget is spent, and no early stop;
- each round drives one greedy episode from each of 10 fixed evaluation starts (±5 px, ±5° around the spawn, the same for every run and seed), ending on three laps (`success`), crash, stall or the step limit;
- `logs/eval_episodes.csv` gets one row per evaluation episode (termination, checkpoints, completion, lap times, mean/max speed, minimum normalised ray distance, action-change, steering-reversal and throttle-reversal rates per 100 steps), and `logs/eval_metrics.csv` one summary row per round (crash, stall and success rates, mean/min completion, mean lap time, and means of the rest).

Without `REWARD_DESIGN`, evaluation and early stop work as before. The best round is chosen the same way in both.

The manifest records the seed, budget, track, reward design, config name and its constants, evaluation protocol version (null for an ordinary run), and git commit, with `status` `running` until the budget is spent (or the early stop is met), when it becomes `finished`. Running again with the same `RUN_DIR` resumes the run; `SEED`, `TRACK_TEMPLATE`, `REWARD_DESIGN`, `REWARD_CONFIG` and `REWARD_CONSTANTS` then default to the manifest's, and a different value (or config constants changed in code since, or a budget other than the run's: give `TRAIN_STEPS` again) is refused. Without `RUN_DIR`, the top-level `logs/` and `models/` are used as before.

#### Comparison runner

`scripts/runner.py` works through the reward-design comparison (spec #26, ADR 0002), launching headless runs as subprocesses:

```bash
python -m scripts.runner sweep --parallel 4   # tuning sweep: each design's 4 configs × 2 seeds × 250k steps
python -m scripts.runner full --parallel 4    # 5 seeds × 1M steps from each selected config
# --root DIR (default runs/), --designs D1 D2 ... to restrict
```

Runs live in `runs/<sweep|full>/<design>/<config>/seed<N>/`, each with its manifest and a `runner.log` of its output. Finished runs (per manifest) are skipped and unfinished ones resume, so a mode can be stopped (Ctrl+C) and rerun freely. The sweep goes D1, D2 → D3, D4, D6 → D5: D3–D6 take D2's selected terminal, D5 also D4's `TTC_MAX`, and a design starts only once those selections exist. When all of a design's sweep runs have finished, the config whose final evaluation round, averaged over the sweep seeds, has the highest completion, then the lowest crash rate, then the lowest lap time, is written to `runs/sweep/<design>/selection.json` (deleting it only re-scores the finished runs; move the design's run directories away to sweep it anew). A run directory whose manifest records other constants or another budget (say, after an upstream design was selected again) is never reused: the runner stops that design and says which directory to move away. `full` refuses a design without one. Designs with no module in `game/reward/` yet are skipped with a message.

To adjust a grid before its design's sweep, write `runs/grids.json`, e.g. `{"D3": {"CROSS_TRACK_WEIGHT": [0.05, 0.1]}}` (read when the runner starts); the selection record lists the grid used and the changes from the spec's.

#### Comparison report

`scripts/report.py` turns the finished runs into the comparison tables and plots (spec #26, ADR 0002):

```bash
python -m scripts.report              # writes runs/reports/<YYYY-MM-DD>/
# --root DIR (default runs/), --out DIR, --protocol N (default: the current evaluation protocol),
# --budget N (default: the runner's full-run budget, 1M)
```

It reads every full run under `runs/full/` and keeps only finished runs whose manifest has the evaluation protocol and budget being reported and, where the design has a selection record, the selected config. `excluded_runs` lists every other run with the reason. Each table goes out as `<name>.md` and `<name>.csv`, and `report.md` holds them all:

- `final_outcomes`: driving outcomes of each run's final policy (its last evaluation round): completion, success, crash and stall rates, lap time, speed, wall clearance and comfort, as the IQM over seeds with a 95 % percentile bootstrap CI (10,000 resamples, fixed seed), plus the probability of improvement over D1 per metric.
- `best_round_outcomes`: the same from each run's best round (secondary, optimistic).
- `learning_performance`: steps to the first round with two laps from every start (a seed that never gets there counts as the budget), area under the completion curve, and the seed spread.
- `sweep`: every swept config from the selection records, the selected one marked.

Episode reward never appears in these tables: each design has its own reward scale.

It also draws PNG plots (headless, matplotlib's Agg backend), linked from `report.md`, each with its data as `<name>.csv`:

- `learning_curves`: completion and crash rate per evaluation round, IQM over seeds with a 95 % CI band.
- `pareto`: the final policy's lap time × crash rate, a point per seed and the design's IQM with CI whiskers; a seed that completed no lap sits in a "no lap" column and still counts for crash rate.
- `comfort`: action-change, steering-reversal and throttle-reversal rates of the final policy.
- `td_errors`: the per-learning-step mean |TD error| distribution per design (D6 per head).
- `reward_components`: each design's reward components per training episode, on the design's own scale.

The last two are diagnostics of the reward-scale confound (every design shares one learner and Huber loss), not outcome comparisons.

### Game Features

- **Scoring System**: Earn points by passing checkpoints
- **Combo System**: Maintain speed and consecutive checkpoints to increase score multiplier
- **Collision Detection**: Realistic collision detection with walls
- **Visual Feedback**: Speed indicators and combo displays
- **AI Training**: The car learns from experience using DQN algorithm

## Project Structure

```
.
├── ai/
│   └── ddqn_agent.py      # Deep Q-Network implementation
├── game/
│   ├── assets/           # Game assets (car image, etc.)
│   ├── game_car.py       # Car physics and controls
│   ├── game_checkpoint.py # Checkpoint system
│   ├── game_grid.py      # Spatial grid for collision detection
│   ├── game_intersection.py # Intersection detection
│   ├── game_point.py     # Point class for coordinates
│   ├── game_track.py     # Track management
│   ├── game_wall.py      # Wall implementation
│   └── track_templates/  # Track layouts
├── main.py              # Main game loop
├── scripts/
│   ├── check_spawns.py   # Checks every track's spawn is valid
│   ├── runner.py         # Runs the reward-design comparison matrix
│   ├── report.py         # Comparison tables from the finished runs
│   └── report_plots.py   # The report's plots
└── requirements.txt     # Project dependencies
```

## AI Implementation

The project uses a Double Deep Q-Network (DDQN) for the AI agent, which includes:

- Experience replay buffer
- Target network for stable learning
- Epsilon-greedy exploration strategy
- State representation including car position, velocity, and checkpoint information

Reward design D6 trains a different learner, `ai/lexicographic_agent.py` (`LexicographicDDQNAgent`, Li & Czarnecki 2019): a shared hidden layer with a safety and a progress Q-head, a replay buffer holding both rewards, and actions chosen as the progress argmax among those maximising `min(TAU, Q_safe)`. Its `logs/training_metrics.csv` adds per-head losses and TD errors. Every other design uses `DDQNAgent`.
