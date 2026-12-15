# Pursuit-Evasion RL

Reinforcement learning environments and simulators for single-agent and multi-agent pursuit-evasion experiments. The active focus is the multi-agent setting: guarded stations, coordinated pursuers with memory and a simulated radio, and flocking evaders.

## Overview

- **Single-agent pipeline**: `train.py` and `simulate.py`
- **Multi-agent pipeline**: `train_multi.py` (MAPPO), `simulate_multi.py`, `simulate_clean.py`, and `live_simulation.py`
- **Utility scripts**: `tools/` contains dashboards, validation helpers, and GitHub packaging helpers
- **Core environment code**: `src/`
- **Generated artifacts**: `logs/` and `models/`

## Repository Layout

```text
pur/
├── src/
│   ├── agents.py
│   ├── config.py
│   ├── debug_episode.py
│   ├── environment.py
│   ├── geometry.py
│   ├── multi_agents.py
│   ├── multi_config.py
│   ├── multi_environment.py
│   ├── team_env.py
│   ├── mappo.py
│   ├── comms.py
│   └── rewards.py
├── tools/
│   ├── check_multi_env.py
│   ├── setup_github.sh
│   ├── training_dashboard.py
│   └── visualize_multi_run.py
├── train.py
├── train_multi.py
├── simulate.py
├── simulate_multi.py
├── simulate_clean.py
├── live_simulation.py
├── compare_hybrid_vs_classical.py
├── test_logic.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Common Workflows

### Multi-Agent Training (MAPPO with memory)

`train_multi.py` trains a team with **MAPPO** (`src/mappo.py`, `src/team_env.py`):

- **Actor, shared by every agent of the team.** Each pursuer runs the same network on its own
  observation (28 numbers, 34 with the radio): an MLP, then an **LSTM**, then one
  `[mode, nudge]` choice. Every pursuer keeps its own LSTM memory, so it can keep chasing an
  evader that has just left its radar, or act on a radio report it heard a moment ago. The
  network works with any team size.
- **Centralized critic, training only.** The critic sees the pursuer's own observation plus
  the true state of the whole game (every pursuer, evader and station, and the clock). It
  judges each move knowing where the evaders really are, which gives the actor a cleaner
  learning signal under radar-only sensing. The trained pursuers still act only on what
  their own radar and radio give them.

```bash
# Shortest reasonable pursuer run (~1.5M game steps)
python train_multi.py --mode pursuers --preset quick --name mappo_v1 --seed 0

# Hard scenario: 15 m radar, 5 evaders, radio on
python train_multi.py --mode pursuers --preset quick --sensing radar --comms \
    --radar-range 15 --num-evaders 5 --seed 0 --n-envs 4

# Evaders, or both teams in alternating phases (each against the other's heuristic)
python train_multi.py --mode evaders --team-reward-weight 0.3
python train_multi.py --mode alternating --timesteps 1000000
```

- Models are single `.pt` files: `models/<run>/best/pursuer_model.pt` (best evaluation),
  `final/pursuer_model.pt` and `checkpoints/pursuer_model_<steps>.pt`. Load one in your own
  code with `TeamController(load_policy(path))`; call `reset()` at the start of each game
  and `act(obs["pursuers"])` every step.
- Every saved model also stores the game settings it was trained with. The simulators and
  viewers use them automatically, so a model trained with radar-only sensing, the radio or
  5 evaders plays that same game. Pass `--preset` or scenario flags to override.
- `--timesteps` counts game steps over all parallel games (`--n-envs`).
- `--seed N` seeds the networks and every training game (game i gets N + i).
- Each agent's reward is `(1 - w) * own + w * team mean`, with `w` from
  `--team-reward-weight` (default 0.5, `training.team_reward_weight`).
- `--no-lstm` trains a memoryless actor, for comparison.
- MAPPO settings live in `TrainingConfig` (`src/multi_config.py`): rollout `n_steps` per game
  (400), `n_epochs` (5), `num_minibatches` (16), LSTM training chunks `chunk_len` (16),
  `lstm_hidden` (64), actor `policy_layers` (128, 128), critic `value_layers` (256, 256).
- Captured evaders keep their slot until the game ends; they are masked out of the update.
- On CPU the trainer uses one torch thread and one worker process per game. Use as many
  games as you have cores.
- Hard scenario (15 m radar, 5 evaders, radio; 1.5M game steps, seed 0), final model on 30
  fixed games (seeds 100-129):

  | Radio | Wins | Stations lost |
  | --- | --- | --- |
  | Normal (0.2 s delay) | 30 / 30 | 0 |
  | 0.5 s delay, 20% of reports lost | 30 / 30 | 0 |
  | Every report lost | 27 / 30 | 1 |

- Run `python tools/action_histogram.py --run models/<run>` after training to check that the
  policy has not collapsed into parking on its station.

CLI overrides such as `--arena-radius` only apply when passed; otherwise the
tuned values in `src/multi_config.py` are used.

#### Radio between pursuers (`src/comms.py`)

Agents talk through `SimPubSub`, a publish/subscribe broker that runs on the game
clock (a synchronous version of K. Mbale's asyncio `AsyncPubSub`, with the same
topics, time-to-live and retained messages). A threat report published at time t
is readable from t + delay until t + delay + ttl, only within the sender's radio
range, and can be lost at random using a seeded generator, so a seed always
replays the same messages.

| Setting (`config.comms`) | CLI | Default | Effect |
| --- | --- | --- | --- |
| `sensing` | `--sensing full\|radar` | `full` | `full`: pursuers see every evader (the original game). `radar`: a pursuer only knows evaders on its own radar (kept 2 s after losing sight) plus radio reports |
| `enabled` | `--comms` | off | Pursuers read their inbox, report their radar contacts every step, and get 6 more inputs (28 to 34): for each evader slot, whether it came from the radio and how old it is |
| `threat_delay` | `--comms-delay` | 0.2 s | Time from publish to readable |
| `threat_ttl` | | 1.0 s | How long a report stays readable |
| `drop_prob` | `--comms-loss` | 0 | Chance each receiver loses a report |

With the defaults, games play out exactly as before the radio existed. Radar-only
sensing changes the RL observation, the chase decode, claim arbitration and the
heuristic `decide_action()`. Movement still steers towards the chased evader's true
position, so the limited sight applies to who to chase, not how.

```bash
python train_multi.py --mode pursuers --preset quick --sensing radar --comms --seed 0
python simulate_multi.py --preset quick --seed 3 --sensing radar --comms --comms-overlay --save-video radio.gif
```

`--comms-overlay` (and `C` in the live view) draws reports in flight as dashed lines,
a ring when a report tells a pursuer about an evader its own radar is not showing, and
a grey dot where a report expired unread. `info['comms_stats']` holds the episode's
counts every step; `info['comms']` lists the step's events once the overlay (or
`env.bus.record_events = True`) asks for them.

### Simulation

Both simulators share one renderer (`src/tactical_viz.py`), styled as a tactical operations display:
slate background, thin track symbols per pursuer mode (guard: hollow circle, chase: circle with core dot and
heading leader, return: hollow diamond, recharge: dashed circle), a pulse and tag on every mode or target
change, thin arrowed links from chasing pursuers to the claimed evader with a bracket track box and the
claimants listed beside it, short mode-coloured trails, an auto-framing camera with an inset minimap,
a stats overlay, an event log, and one legend. The single alert colour is reserved for captures,
redirects and station attack/loss. Pass `auto_frame=False` to `TacticalRenderer` for a fixed full-arena view.

```bash
# Live demo (heuristic pursuers, tuned default scenario)
python live_simulation.py --speed 1.5 --fullscreen

# Live demo with a trained pursuer policy, on the scenario it was trained on
python live_simulation.py --preset quick --pursuer-model models/<run>/best/pursuer_model.pt

# Record a backup clip (GIF needs nothing extra; MP4 needs ffmpeg on PATH)
python simulate_multi.py --preset quick --seed 3 --save-video demo.gif

# Batch evaluation without rendering
python simulate_multi.py --preset quick --episodes 10 --no-render

# Headless smoke render (CI / quick check)
MPLBACKEND=Agg python live_simulation.py --max-steps 100 --snapshot frame.png
```

Scenario overrides such as `--arena-radius` only apply when passed.

### Utilities

```bash
python tools/training_dashboard.py --help
python tools/visualize_multi_run.py --help
python tools/check_multi_env.py
python tools/action_histogram.py --run-prefix mode_rl_v3   # which modes a trained pursuer policy picks
python tools/reward_trace.py --policies return threat      # per-term reward a behaviour actually earns
./tools/setup_github.sh
```

### Validation

```bash
python test_logic.py
```

## Multi-Agent Notes

- **Stations**: each station is guarded by assigned pursuers and can be captured by evaders after sustained pressure.
- **Pursuers**: use a guard / intercept / return / recharge state machine with radar and partner coordination.
- **Pursuer decision mode** (`PursuerConfig.decision_mode`, or `--decision-mode` on `train_multi.py`):
  - `rl` (default): the policy picks the mode each step. Action per pursuer is
    `MultiDiscrete([5, 5])` = `[mode, nudge_bin]`, where mode is guard / return /
    chase nearest / chase 2nd nearest / chase 3rd nearest (same order as the
    observation's nearest-evader slots). An empty chase slot falls back to guard.
    Low battery forces a return unless `hard_battery_override` is off.
  - `heuristic`: the legacy path. `decide_action()` picks the mode and the policy
    action is the original `Box` `[throttle, nudge]`.
  - Whenever pursuers are not being trained (simulators, evader training), `decide_action()` is used regardless.
  - **Claim arbitration** (`claim_arbitration`, default on, RL decisions only): after the policy's decisions, several pursuers
    may chase the same evader, unless that leaves a threatening evader (within `intercept_priority_distance` of an
    active station) with no claim. Then the weaker claimant (farther away, ties by id) is redirected to it, but only
    if that evader is within `claim_redirect_range` (30 m) of the pursuer. Otherwise the overlap stands.
    `info['pursuer_redirects']` counts redirects per step. The pass never runs when `decide_action()` made the
    decision (heuristic mode, or any step without pursuer actions), because it undercuts that state machine's hunt tactic.
  - The pursuer observation is 28 features (own-state one-hot and station capture progress were added).
    Models saved before this change do not load against the new spaces.
- **Evaders**: operate as a flock with leader / follower / decoy roles and goal-seeking pressure toward stations.
- **Training scripts**: there are two, one per game.
  - `train.py` trains the single-agent game (one pursuer, one evader, Stable-Baselines3 PPO).
  - `train_multi.py` trains the multi-agent game (MAPPO with memory): pursuers, evaders, or both in turns.

## Docker

The repo includes a Docker setup for reproducible training and sharing. The image excludes bulky outputs like `models/`, `logs/`, and virtual environments through `.dockerignore`.

### Build

```bash
docker build -t pursuit-evasion-rl .
```

### Run Pursuer Training

```bash
docker run --rm \
  -v "$PWD/models:/app/models" \
  -v "$PWD/logs:/app/logs" \
  pursuit-evasion-rl \
  python train_multi.py --mode pursuers --preset quick --n-envs 8
```

### Run Alternating Self-Play

```bash
docker run --rm \
  -v "$PWD/models:/app/models" \
  -v "$PWD/logs:/app/logs" \
  pursuit-evasion-rl \
  python train_multi.py --mode alternating --timesteps 1000000 --n-envs 8
```

### Docker Compose

```bash
docker compose up train-pursuers
docker compose run --rm test
docker compose run --rm dev
```

## Preparing a Shareable Copy

If you are sending this project through Google Drive, keep the shared folder focused on source and config files.

- **Include**: `src/`, top-level training and simulation scripts, `tools/`, `requirements.txt`, `Dockerfile`, `docker-compose.yml`, and `README.md`
- **Exclude unless needed**: `.venv/`, `__pycache__/`, `logs/`, `models/`, generated videos, and other large outputs
- **Optional**: include one small example model directory only if the recipient needs a ready-to-run demo

## Notes
- `logs/` and `models/` are runtime outputs, not source.
- Dockerized simulation with GUI requires host display setup; training and tests are the cleanest containerized workflows.
- `test_logic.py` is the quickest sanity check before sharing or building the image.



