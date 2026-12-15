# Pursuit-Evasion RL: Codebase Guide

This guide explains the whole project: what it does, how it works, what every file is for, and why each piece exists. It assumes no prior knowledge of the code. For the short "how do I run it" version, see `README.md`.

## Contents

1. [What this project is](#1-what-this-project-is)
2. [Ideas you need first](#2-ideas-you-need-first)
3. [The technology and why each piece is used](#3-the-technology-and-why-each-piece-is-used)
4. [Map of the repository](#4-map-of-the-repository)
5. [Game 1: one pursuer, one evader](#5-game-1-one-pursuer-one-evader)
6. [Game 2: stations, pursuer teams and an evader flock](#6-game-2-stations-pursuer-teams-and-an-evader-flock)
7. [The core library, file by file (`src/`)](#7-the-core-library-file-by-file-src)
8. [The RL method, the policy network, and the training scripts](#8-the-rl-method-the-policy-network-and-the-training-scripts)
9. [Simulation and visualisation scripts](#9-simulation-and-visualisation-scripts)
10. [Diagnostic tools (`tools/`)](#10-diagnostic-tools-tools)
11. [Tests and CI](#11-tests-and-ci)
12. [Configuration and presets](#12-configuration-and-presets)
13. [What training produces (`logs/`, `models/`)](#13-what-training-produces-logs-models)
14. [Docker and project housekeeping files](#14-docker-and-project-housekeeping-files)
15. [A typical workflow](#15-a-typical-workflow)
16. [Known gaps and things that do not work yet](#16-known-gaps-and-things-that-do-not-work-yet)
17. [Glossary](#17-glossary)

---

## 1. What this project is

It is a simulator and training setup for **pursuit-evasion**: one group of agents (pursuers) tries to catch another group (evaders) inside a circular arena. Think of guard drones defending bases against intruder drones.

The project contains two versions of the game:

| | Game 1 (single-agent) | Game 2 (multi-agent) |
|---|---|---|
| Who plays | 1 pursuer, 1 evader | 4 pursuers, 3 evaders, 2 stations |
| Evader's aim | Reach a goal point | Sit on a station long enough to capture it |
| Pursuer's aim | Catch the evader first | Defend the stations and catch evaders |
| Status | The original, simpler version | The active focus of the project |

Agents learn by **reinforcement learning (RL)**: they play thousands of simulated episodes, receive a numeric score for what happens, and adjust their behaviour to score higher.

### The central design idea: "hybrid" control

The agents do not learn to steer from scratch. Classical geometry already gives a good answer to "which way should I head to intercept a moving target". So the code computes that heading with a formula, and the learned policy only makes the decisions that are hard to write by hand:

- In Game 1, the policy picks **how fast to go** and a **small correction** to the computed heading.
- In Game 2, the pursuer policy picks a **mode** (guard, return to base, or chase a particular evader) and a small heading correction. The movement itself is classical.

This makes learning much faster and more stable than learning raw steering, because the policy starts from sensible behaviour.

---

## 2. Ideas you need first

| Term | Meaning in this project |
|---|---|
| **Environment** | The simulated world. It holds the agents, advances time in steps of 0.1 s, and reports what happened. |
| **Episode** | One complete game from reset to an ending (capture, goal reached, or time running out). |
| **Observation** | The list of numbers an agent sees each step (positions, speeds, battery, and so on). |
| **Action** | The numbers the agent sends back (for example a mode and a heading nudge). |
| **Reward** | A score given each step. Positive for good outcomes, negative for bad ones. Training tries to maximise the total. |
| **Policy** | The learned function that maps an observation to an action. Here it is a small neural network. |
| **PPO** | Proximal Policy Optimization, the RL algorithm used everywhere in this repo. Game 2 uses its multi-agent form, **MAPPO**. |
| **Reward shaping** | Small per-step rewards (such as "you got closer to the target") that guide learning before the big end-of-episode rewards arrive. |
| **Heuristic** | Hand-written rule-based behaviour, used for whichever side is not being trained. |
| **Curriculum** | Starting training on easy scenarios and making them harder over time. |
| **Domain randomisation** | Randomly varying speeds, arena size and sensor ranges so the policy does not overfit to one setup. |
| **Self-play** | Training two sides against each other so both improve. |

---

## 3. The technology and why each piece is used

| Dependency | What it is used for | Why |
|---|---|---|
| **Python 3** | Everything | Standard language for RL research. |
| **Gymnasium** | Base class and interface for the environments (`reset`, `step`, observation and action spaces) | It is the standard environment API, so any RL library can train on these environments. |
| **Stable-Baselines3** | PPO for Game 1 (`train.py`, `train_robust.py`) | A reliable, well-tested PPO for the single-agent game. |
| **PyTorch** | Neural networks; Game 2's MAPPO trainer (`src/mappo.py`) is written directly in it | MAPPO's centralized critic and LSTM actor do not fit Stable-Baselines3's single-agent PPO. |
| **NumPy** | All vector maths: positions, velocities, distances | Fast array arithmetic. |
| **Matplotlib** | All drawing: live views, recordings, plots | Works everywhere, including headless (no screen) for recordings and tests. |
| **TensorBoard** | Training curves written during training | Lets you watch reward and loss while a run is in progress. |
| **Rich** and **tqdm** | Coloured console output and progress bars in the training scripts | Readability during long runs. |
| **PyYAML** | Optional YAML support when saving or loading a config | Supported in code, but nothing currently writes or ships a YAML config; configs are saved as JSON. |
| **Docker** | Reproducible container for training and tests | Lets someone else run the project without setting up Python. |

Two notes on `requirements.txt`:

- **SciPy** is listed but no file imports it.
- **pandas** is imported by `tools/training_dashboard.py` but is not listed, so that tool needs `pip install pandas` on a fresh install.

---

## 4. Map of the repository

```text
pur/
├── src/                          Core library (the game itself)
│   ├── geometry.py               Maths: pure pursuit, lead intercept, vector helpers
│   ├── config.py                 Settings for Game 1
│   ├── agents.py                 Pursuer and Evader for Game 1
│   ├── rewards.py                Reward calculation for Game 1
│   ├── environment.py            Game 1 environment (PursuitEnv)
│   ├── multi_config.py           Settings for Game 2
│   ├── multi_agents.py           Station, SmartPursuer, SmartEvader, FlockController
│   ├── multi_environment.py      Game 2 environment
│   ├── team_env.py               One team's view of Game 2 for training (actor obs, critic state)
│   ├── mappo.py                  MAPPO trainer: shared LSTM actor, centralized critic
│   ├── comms.py                  Simulated radio (publish/subscribe on the game clock)
│   ├── tactical_viz.py           Shared renderer for the Game 2 viewers
│   ├── debug_episode.py          Prints a detailed trace of one Game 2 episode
│   └── __init__.py               Re-exports the main classes
│
├── train.py                      Train Game 1
├── train_multi.py                Train Game 2 (pursuers, evaders, or alternating)
├── train_robust.py               Game 2 with curriculum + randomisation (currently broken, see §16)
│
├── simulate.py                   Watch / benchmark a trained Game 1 model
├── compare_hybrid_vs_classical.py  Game 1: learned policy vs pure formula
├── live_simulation.py            Live Game 2 demo window
├── simulate_multi.py             Game 2 batch evaluation and GIF/MP4 recording
├── simulate_clean.py             Older light-themed Game 2 viewer
│
├── tools/                        Diagnostics for Game 2 training
├── test_logic.py                 Logic test suite (68 checks)
│
├── models/                       Saved policies (output of training)
├── logs/                         TensorBoard and evaluation logs (output of training)
│
├── requirements.txt, Dockerfile, docker-compose.yml, .dockerignore
├── .github/workflows/python-test.yml
└── README.md, CONTRIBUTING.md, GITHUB_SETUP.md, LICENSE, docs/
```

How the pieces depend on each other:

```mermaid
flowchart TD
    geometry[geometry.py] --> agents[agents.py]
    geometry --> multi_agents[multi_agents.py]
    config[config.py] --> rewards[rewards.py]
    config --> environment[environment.py]
    agents --> environment
    rewards --> environment
    multi_config[multi_config.py] --> multi_environment[multi_environment.py]
    multi_agents --> multi_environment
    multi_agents --> tactical_viz[tactical_viz.py]

    environment --> train[train.py]
    environment --> simulate[simulate.py]
    environment --> compare[compare_hybrid_vs_classical.py]

    multi_environment --> train_multi[train_multi.py]
    multi_environment --> viewers[live_simulation.py / simulate_multi.py / simulate_clean.py]
    tactical_viz --> viewers
    multi_environment --> tools[tools/ and test_logic.py]
```

---

## 5. Game 1: one pursuer, one evader

Files: `src/config.py`, `src/agents.py`, `src/rewards.py`, `src/environment.py`, `train.py`, `simulate.py`, `compare_hybrid_vs_classical.py`.

### Rules

- The arena is a circle of radius 25 m. Time advances in 0.1 s steps, for at most 600 steps (60 s).
- The **evader** starts at a random point and flies in a straight line toward a random goal at a constant speed between 0.6 and 5 m/s. Optional random heading jitter can be switched on.
- The **pursuer** (max 10 m/s) tries to get within 0.5 m of the evader.

An episode ends in one of four ways:

| Outcome | Condition | Pursuer reward |
|---|---|---|
| Capture | Pursuer within 0.5 m of the evader | +15 |
| Goal reached | Evader within 0.5 m of its goal | −12 |
| Escaped | Evader leaves the arena | −10 |
| Timeout | 600 steps pass | −5 |

### What the policy sees and does

The observation is 9 numbers: the evader's position relative to the pursuer (2), the evader's velocity (2), the evader's distance to its goal (1), the direction from evader to goal (2), the evader's speed as a fraction of pursuer top speed (1), and the pursuer's battery level (1).

The action is 2 numbers:

- **Throttle** in [0, 1], mapped to 50–100% of top speed.
- **Heading nudge** in [−1, 1], mapped to ±30° added to the classical intercept heading.

### Per-step shaping rewards

- `+1.0 ×` the distance closed this step (negative if the gap grew).
- `−0.01` per step, so faster captures score higher.
- A small bonus for closing distance efficiently and a penalty when the battery is below 20%.

### Battery

The pursuer has a battery that drains with the square of its speed, and a low battery caps top speed. In the default config `ignore_battery_limits` is `True`, so the battery neither drains nor limits speed unless you turn that off.

### Curriculum

Each episode the evader is "easy" (0.6–2 m/s) or "hard" (3–5 m/s). The chance of a hard evader rises from 20% to 90% over the first 50,000 episodes, so the pursuer learns on slow targets first.

---

## 6. Game 2: stations, pursuer teams and an evader flock

Files: `src/multi_config.py`, `src/multi_agents.py`, `src/multi_environment.py`, plus the training, viewer and tool scripts.

### Rules (default settings)

- The arena is a circle of radius 80 m. Steps are 0.1 s, up to 1500 steps (150 s).
- There are **2 stations**, placed at random at least 60 m apart in the inner half of the arena.
- Each station has **2 pursuers**, so 4 pursuers in total. The two at a station are "partners".
- **3 evaders** start together near the arena edge, on the side opposite the stations.
- A pursuer **captures** an evader by getting within 2.5 m.
- An evader **captures a station** by staying inside its 5 m radius for 2 seconds. Progress drains at half speed if the evader leaves.

The episode ends when **all evaders are captured** (pursuers win), when **any station is captured** (evaders win), or at the step limit (timeout).

### Pursuers

Each pursuer is always in one of four states. The state is re-decided every step, so the diagram shows the usual flow, not hard rules:

```mermaid
stateDiagram-v2
    GUARDING --> INTERCEPTING: threat chosen
    INTERCEPTING --> RETURNING: target gone or battery low
    RETURNING --> GUARDING: back at station
    RETURNING --> RECHARGING: at station, battery not full
    RECHARGING --> GUARDING: battery full
    GUARDING --> RETURNING: sent home
```

| State | What the pursuer does |
|---|---|
| GUARDING | Circles its station at the patrol radius (7 m). |
| INTERCEPTING | Flies at full speed along the lead-intercept heading toward its target evader. |
| RETURNING | Flies straight back to its station at 85% speed. |
| RECHARGING | Sits at the station while the battery refills. |

Other pursuer features:

- **Radar**: detects evaders within 40 m. Contacts expire after 2 s without a fresh detection.
- **Communication**: on committing to a target, a pursuer broadcasts the contact to other pursuers within 60 m.
- **Battery**: drains with the square of speed, recharges within about 6 m of the station centre, and caps top speed when low (never below 40%).
- **Collision avoidance**: pursuers closer than 2 m steer apart.

#### Who decides the pursuer's state?

There are two decision modes, set by `PursuerConfig.decision_mode`:

- **`rl` (default)**: the learned policy chooses the mode every step.
- **`heuristic`**: a hand-written rule set, `SmartPursuer.decide_action()`, chooses the mode. It ranks evaders by how threatening they are to the pursuer's own station, has one partner intercept while the other guards, sends both if two threats approach, and switches to an all-out hunt when pursuers heavily outnumber the remaining evaders.

The heuristic is also used automatically whenever pursuers are not the side being trained, for example in viewers without a model or during evader training.

#### Claim arbitration

When the RL policy decides, several pursuers may pick the same evader. That is allowed, unless it leaves another threatening evader with nobody chasing it. In that case the pursuer that is farther from the shared target is redirected to the unclaimed threat, provided that threat is within 30 m of it. A "threatening" evader is one within 40 m of a station that is still standing. This step never runs on heuristic decisions.

### Evaders

Evaders are a **flock** with roles: one LEADER, the rest FOLLOWERS. If the leader is captured, a follower is promoted. Each step an evader blends several steering "forces":

| Force | Pulls the evader… |
|---|---|
| Goal | toward its target station |
| Formation | toward its slot in a V ("wedge") behind the leader |
| Flock | apart from neighbours that are too close, toward the group centre, and into the same heading |
| Evasion | away from detected pursuers, more strongly the closer they are |
| Best opening | toward the direction that balances progress to the goal with clearance from pursuers |

The blend depends on danger: normal flight favours formation and goal, a pursuer within 10 m shifts the weight to evasion, and one within 8 m triggers an emergency scatter. Evaders detect pursuers within 50 m and share sightings with flock-mates within 35 m.

### What the policies see and do

**Pursuer observation: 28 numbers per pursuer**

| Part | Size | Content |
|---|---|---|
| Own state | 6 | Position, heading, speed fraction, battery fraction |
| Nearest 3 evaders | 12 | Relative position and velocity of each (zeros if fewer) |
| Partner | 3 | Relative position and partner's state |
| Station | 2 | Relative position of own station |
| Own state one-hot | 4 | Which of the four states it is in |
| Station under attack | 1 | Capture progress of own station (0 to 1) |

**Pursuer action in `rl` mode: 2 discrete choices per pursuer**

| Choice | Options |
|---|---|
| Mode | 0 guard, 1 return, 2 chase nearest evader, 3 chase 2nd nearest, 4 chase 3rd nearest |
| Nudge | 5 steps from −1 to +1, scaled to ±0.5 rad added to the classical heading |

The "nearest, 2nd, 3rd" order is the same order used in the observation, so "chase slot 2" always means the evader the policy saw in slot 2. Choosing an empty slot falls back to guard. A battery below 15% forces a return unless `hard_battery_override` is off.

In `heuristic` mode the pursuer action is instead two continuous numbers, `[throttle, nudge]`.

**Evader observation: 40 numbers per evader.** Own state (5), goal (3), nearest 3 pursuers with position, velocity, state and distance (18), nearest 2 flock-mates (6), flock centre (2), own role (3), and threat level, nearest pursuer distance and nearest station distance (3).

**Evader action: 3 continuous numbers.** Throttle (never below 60% speed), a heading adjustment of up to ±0.5 rad, and a "scatter" signal. A scatter signal above 0.5 makes the evader steer for the best opening instead of holding formation.

### One team, one shared policy (MAPPO)

`src/team_env.py` presents one team of a game to the trainer (`TeamEnv`). The other team plays its heuristic. For every agent of the team it returns:

- `obs`: the agent's own observation (28 numbers for a pursuer, 34 with the radio; 40 for an evader). This is all the actor sees.
- `state`: the agent's own observation plus the true state of the whole game, centred on that agent: the clock, its own position, and every pursuer, evader and station (`global_state()`). Only the critic sees this, and only during training.
- `active`: false for an evader that has been captured. Its slot stays until the game ends, with zero observation and zero reward, and it is left out of the update.
- a per-agent reward, `(1 - w) * own + w * team mean`, with `w = training.team_reward_weight` (0.5).

Every agent runs the same network on its own observation, so the network works with any team size.

### Rewards

**Pursuers** (`PursuerRewardConfig`, default values):

| Event or condition | Reward |
|---|---|
| An evader is captured | +20, shared equally across pursuers |
| A station is lost | −25, shared equally |
| Timeout | −3 each |
| Chasing a target | A closing bonus that grows as the pursuer nears the target and as the target nears the station |
| Own station being captured | Up to −3 per step, scaled by capture progress |
| Inside the patrol zone | +0.05 per step |
| Far from the station without chasing a threat | A penalty that grows with distance |
| First radar contact with an evader | +0.3, once per evader per episode |
| Intercepting while partner guards | Small coordination bonus |
| Battery below 20% | −0.1 per step |
| Every step | −0.005 |

**Evaders** (`EvaderRewardConfig`, default values):

| Event or condition | Reward |
|---|---|
| A station is captured | +40, shared among surviving evaders |
| Being captured | −12 |
| Timeout | +3 each |
| Closeness to the nearest standing station | Per-step progress bonus, plus a pressure bonus inside 20 m and more inside the capture zone |
| Staying 5–15 m from the nearest pursuer | Evasion bonus |
| Near the arena edge with a pursuer close | −0.1 |
| More than 15 m from the flock centre | Small penalty |
| Every step | −0.02 |

### What happens in one step

`MultiAgentPursuitEnv.step()` runs these stages in order:

1. Clear last step's "who is chasing whom" marks.
2. Decide each pursuer's mode, from the policy or from the heuristic.
3. Run claim arbitration (policy decisions only).
4. Pursuers scan radar; evaders scan for pursuers and share sightings.
5. Move pursuers, then move evaders (with formation targets from the leader).
6. Update the flock (promote a new leader if needed).
7. Check evader captures, then station captures.
8. Push anyone outside the arena back to the edge.
9. Work out whether the episode ended, compute rewards, build observations.

---

## 7. The core library, file by file (`src/`)

### `geometry.py`: the classical maths

| Function | Purpose |
|---|---|
| `pure_pursuit` | Head straight at where the target is now. Simple, but it trails a moving target. |
| `lead_intercept` | Head for where the target **will be**. Solves a quadratic for the earliest time the pursuer can meet the target, and reports whether an intercept is possible at all. Falls back to pure pursuit when it is not. |
| `normalize_angle`, `rotate_vector`, `unit_vector` | Small vector and angle helpers. |
| `random_point_in_circle` | Uniform random spawn points inside a circle. |

This is the "classical" half of the hybrid design. Both games use it.

### `config.py`: settings for Game 1

Dataclasses that hold every tunable number: `EnvironmentConfig` (arena, speeds, battery), `EvaderNoiseConfig`, `RewardConfig`, `CurriculumConfig`, `TrainingConfig` (PPO hyperparameters), all gathered in `Config`. It can save and load itself as JSON or YAML, and offers three presets: `default`, `fast` (100k steps, for a quick check) and `full` (larger network, 16 parallel environments).

Keeping all numbers here means behaviour can be changed without touching the logic, and each run can save the exact settings it used.

### `agents.py`: Game 1 agents

- `Pursuer`: computes the lead-intercept heading, applies the policy's nudge, respects an optional turn-rate limit, moves, and manages its battery.
- `Evader`: moves in a straight line toward its goal at constant speed, with optional heading jitter.

### `rewards.py`: Game 1 rewards

`RewardCalculator.compute()` takes a `StepInfo` (distances, speeds, battery, what just happened) and returns the total reward plus a breakdown by term. The breakdown is put in the step's `info`, which makes it possible to see which term drives the score.

### `environment.py`: Game 1 environment

`PursuitEnv` implements the Gymnasium interface: it defines the observation and action spaces, spawns agents, samples the evader speed from the curriculum, advances the simulation, detects the four endings, and can draw a basic view.

### `multi_config.py`: settings for Game 2

One dataclass per concern: `ArenaConfig`, `StationConfig`, `PursuerConfig`, `EvaderConfig`, `FlockConfig`, `PursuerRewardConfig`, `EvaderRewardConfig`, `TrainingConfig`, gathered in `MultiAgentConfig`. Two presets:

- `get_default_multi_config()`: the standard scenario.
- `get_quick_pursuer_training_config()`: a short pursuer training run (about 1.5 million steps, smaller network). It also changes the scenario and rewards, for reasons recorded in the code: with the default evader turn rate of 600°/s no pursuer strategy ever made a capture, so it lowers that to 200°/s, and it raises the timeout penalty and chase reward so that parking on the station is no longer the best strategy.

### `multi_agents.py`: the Game 2 actors

| Class | Role |
|---|---|
| `Station` | A base with a position, radius and capture progress. |
| `PursuerState` | The four pursuer states. |
| `RadarContact` | One detected evader, with a timestamp so it can expire. |
| `SmartPursuer` | Radar, messaging, the heuristic `decide_action()`, movement, battery and collision avoidance. |
| `EvaderRole` | LEADER, FOLLOWER, DECOY, ESCAPED, CAPTURED. |
| `SmartEvader` | Pursuer detection, threat sharing, the steering forces, and movement. |
| `FlockController` | Assigns roles, computes formation slots (wedge, line or diamond), promotes a new leader. |

### `multi_environment.py`: the Game 2 environment

`MultiAgentPursuitEnv` ties everything together: it creates stations and agents, builds observations, decodes policy actions, runs claim arbitration, checks captures, and computes rewards. It also contains an older built-in `render()`. Training goes through `TeamEnv` (§6).

### `tactical_viz.py`: the shared renderer

Draws the Game 2 arena for `live_simulation.py` and `simulate_multi.py` in a dark "operations display" style: distinct symbols per pursuer state, links from each chasing pursuer to its target, fading trails, an auto-framing camera with a minimap, a stats overlay, an event log and a legend. It only reads environment state and never changes it, so viewing a run cannot alter the result.

### `debug_episode.py`

Runs one Game 2 episode with heuristics on both sides and prints positions, distances and roles. Used to trace evader behaviour by eye.

---

## 8. The RL method, the policy network, and the training scripts

### The method: PPO

Every training script uses **PPO (Proximal Policy Optimization)**: Stable-Baselines3's for Game 1, and its multi-agent form MAPPO (`src/mappo.py`, see below) for Game 2. PPO is an **on-policy actor-critic** method:

- **Actor-critic** means two things are learned together. The *actor* (the policy) chooses actions. The *critic* (the value function) estimates how much total reward to expect from the current situation.
- **On-policy** means it learns only from experience gathered by the current version of the policy, then throws that experience away.

One training iteration works like this:

1. **Collect a rollout.** Each parallel environment plays `n_steps` steps with the current policy. With 8 environments and `n_steps = 512` that is 4,096 steps of experience.
2. **Score the actions.** For each step, compute the *advantage*: how much better the action turned out than the critic expected. This uses Generalised Advantage Estimation (GAE), controlled by `gamma` (how much future reward counts) and `gae_lambda` (a smoothing factor).
3. **Update the networks.** Go over the rollout `n_epochs` times in mini-batches of `batch_size`. Make actions with positive advantage more likely and those with negative advantage less likely, and train the critic to predict returns better.
4. **Limit the change.** PPO's defining feature is the *clip*: the probability of an action may not move by more than `clip_range` (20%) in one update. This stops one bad batch from wrecking the policy.
5. **Keep exploring.** An entropy bonus (`ent_coef`) rewards the policy for not becoming certain too early.

PPO was chosen because it is stable, handles both continuous and discrete actions (this project uses both), and runs well on many parallel CPU environments.

### Game 2: MAPPO with memory

Game 2 (`train_multi.py`) follows the MAPPO recipe of Yu et al. (2022), "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games":

```mermaid
flowchart LR
    obs[Own observation] --> mlp[MLP 128-128] --> lstm[LSTM 64] --> act["[mode, nudge]"]
    st[Own observation + true game state] --> cmlp[Critic MLP 256-256] --> val[Value]
```

- **Shared actor with memory.** One network for the whole team, run by each agent on its own observation. After the MLP comes an LSTM; each agent keeps its own LSTM state through the game, so it can remember an evader that has left its radar or a radio report from a moment ago. The memory is cleared at the start of each game.
- **Centralized critic.** The critic sees the agent's own observation plus the true state of the game (`TeamEnv.state`). Under radar-only sensing the actor may not know an evader is coming, but the critic does, so it can still judge whether the actor's move was good.
- **Training on chunks.** The LSTM is trained on chunks of 16 consecutive steps per agent, starting from the memory the agent actually had at that point in the game.
- **Value normalization** (running mean and variance of the returns), a clipped Huber value loss, layer normalization of the inputs, and 5 epochs of 16 minibatches per update. With 4 minibatches the policy learned too slowly (26 of 30 wins on the hard scenario instead of 30).
- **Output.** `[mode, nudge]` as two categorical choices (5 modes, 5 nudge bins). Evaders and heuristic-mode pursuers get a Gaussian over their continuous actions instead.

`TeamController` runs a saved model in the simulators: `reset()` at the start of a game, then `act(obs)` every step.

### Game 1 policy network

The Game 1 policy is Stable-Baselines3's `MlpPolicy`: a **multi-layer perceptron**, meaning plain fully connected layers. There are no convolutional or recurrent layers, so the policy has no memory; it decides from the current observation alone.

The actor and the critic are **two separate networks** that share nothing but the input. Hidden layers use the **tanh** activation (the Stable-Baselines3 default; the code does not override it).

```mermaid
flowchart LR
    obs[Observation] --> a1[Actor hidden layers]
    obs --> c1[Critic hidden layers]
    a1 --> act[Action output]
    c1 --> val[Value: one number]
```

Sizes as actually built by the code:

| Policy | Input | Hidden layers (actor and critic each) | Actor output | Parameters |
|---|---|---|---|---|
| Game 1 pursuer (`default`, `fast`) | 9 | 128 → 128 | 2 continuous values | about 36,000 |
| Game 1 pursuer (`full`) | 9 | 256 → 256 | 2 continuous values | about 137,000 |

How the output becomes an action depends on the action type:

- **Continuous (Game 1).** The outputs are the means of a Gaussian (bell-curve) distribution per action value. The spread is a separate learned number per action, not dependent on the observation. Actions are sampled from that distribution and clipped to the allowed range.

During **training**, actions are sampled, which is what produces exploration. During **evaluation** (the periodic evaluation that picks the best model), the most likely action is used instead, so results are repeatable.


### Hyperparameters

| Setting | Game 1 `default` (PPO) | Game 2 `default` (MAPPO) | Game 2 `quick` (MAPPO) |
|---|---|---|---|
| Total steps | 3,000,000 | 5,000,000 game steps | 1,500,000 game steps |
| Parallel environments / games | 8 | 8 | 8 |
| `n_steps` (per environment or game per rollout) | 2048 | 400 | 400 |
| `batch_size` / `num_minibatches` | 256 | 16 minibatches | 16 minibatches |
| `n_epochs` | 10 | 5 | 5 |
| `chunk_len` (LSTM training chunk) | | 16 | 16 |
| `lstm_hidden` | | 64 | 64 |
| `gamma` | 0.995 | 0.99 | 0.99 |
| `gae_lambda` | 0.98 | 0.95 | 0.95 |
| `clip_range` | 0.2 | 0.2 | 0.2 |
| `ent_coef` | 0.01 | 0.01 | 0.01 |
| `learning_rate` | 3e-4 | 5e-4 | 5e-4 |

These live in the `TrainingConfig` dataclasses (`src/config.py` for Game 1, `src/multi_config.py` for Game 2). In Game 2, one game step moves every agent of the team, so 400 steps x 8 games x 4 pursuers is 12,800 agent decisions per update.

### `train.py`: Game 1

Trains the single pursuer. Runs several environment copies in parallel, evaluates periodically and keeps the best model, saves checkpoints, and writes the config used.

```bash
python train.py --preset fast          # quick check
python train.py --preset full          # long run
python train.py --timesteps 500000
```

### `train_multi.py`: Game 2

`--mode` selects what is trained:

| Mode | What happens |
|---|---|
| `pursuers` (default) | Trains the pursuer team against heuristic evaders. |
| `evaders` | Trains the evader team against heuristic pursuers. |
| `alternating` | Trains pursuers for a block of steps, then evaders, and repeats. |

Useful flags: `--preset quick`, `--decision-mode rl|heuristic`, `--timesteps` (game steps), `--n-envs` (parallel games), `--name`, `--seed`, `--team-reward-weight`, `--no-lstm`, the radio switches (`--sensing`, `--comms`), and scenario overrides such as `--num-evaders` or `--arena-radius`. Overrides only apply when you pass them; otherwise the tuned config values are kept.

```bash
python train_multi.py --mode pursuers --preset quick --name mode_rl_v1
```

After each update it prints game steps per second, the recent team reward, capture rate and share of games with a station lost. Every `eval_freq` game steps it plays `eval_episodes` fixed games and keeps the best model.

### `train_robust.py`: Game 2 with curriculum and randomisation

The intended design is three phases: train evaders against heuristic pursuers, train pursuers, then alternate rounds of both. It adds a curriculum (pursuer speed stepped up over four phases) and domain randomisation (speeds ±15%, arena size and sensor ranges ±10%).

**This script does not currently run.** See §16.

---

## 9. Simulation and visualisation scripts

| Script | Game | Purpose |
|---|---|---|
| `simulate.py` | 1 | Loads a trained model, animates an episode with metrics, can save a video, and can benchmark capture rate across evader speeds (`--benchmark`). |
| `compare_hybrid_vs_classical.py` | 1 | Runs the learned policy and the pure formula on identical scenarios and plots the difference. This is the test of whether learning adds anything over classical control. |
| `live_simulation.py` | 2 | The demo viewer: a live window using the tactical renderer. Runs with heuristics, or with trained models via `--pursuer-model` / `--evader-model`. |
| `simulate_multi.py` | 2 | Same view, plus batch evaluation without drawing (`--no-render`) and recording to GIF or MP4 (`--save-video`). |
| `simulate_clean.py` | 2 | An older, light-themed viewer with its own drawing code and info panel. |

```bash
python live_simulation.py --speed 1.5 --fullscreen
python simulate_multi.py --preset quick --episodes 10 --no-render
python simulate_multi.py --preset quick --seed 3 --save-video demo.gif
```

A model must be shown on the same scenario it was trained on. A policy trained with `--preset quick` should be viewed with `--preset quick`.

---

## 10. Diagnostic tools (`tools/`)

| Tool | What it answers |
|---|---|
| `action_histogram.py` | "Which modes does my trained pursuer policy actually choose?" Plays episodes and counts guard / return / chase choices. It flags a policy that has collapsed into one mode, such as always returning to base. |
| `reward_trace.py` | "Where does the reward come from?" Plays scripted behaviours and attributes every unit of reward to the config field that produced it. Used to find reward settings that pay for the wrong behaviour. |
| `training_dashboard.py` | Plots training curves from TensorBoard logs and evaluation statistics for trained models. Needs pandas. |
| `visualize_multi_run.py` | Live view and static trajectory plots of an episode. |
| `check_multi_env.py` | A quick sanity run: prints the observation and action shapes and steps the environment. |
| `setup_github.sh` | Interactive helper for pushing the repo to GitHub. |

The first two exist because RL policies often find an unintended way to score. In this project an early pursuer policy chose "return" 98% of the time and never captured anything, because parking on the station paid more than chasing. These tools are built to catch that kind of failure, and the quick preset's reward values were tuned against it.

---

## 11. Tests and CI

`test_logic.py` is the test suite. It is a plain script, not pytest:

```bash
python test_logic.py
```

It runs 68 checks in 13 groups: the pursuer state machine, radar and communication, station capture, flocking, evader and pursuer movement, a full environment run, RL decision mode, claim arbitration, reward rules, a headless render, and edge cases. It exits with status 0 only if everything passes.

`.github/workflows/python-test.yml` runs on GitHub for pushes and pull requests. It only installs the dependencies and checks that the `src` modules import, on Python 3.9, 3.10 and 3.11. It does not run `test_logic.py`.

---

## 12. Configuration and presets

Every tunable number lives in a config dataclass (`src/config.py` for Game 1, `src/multi_config.py` for Game 2). Scripts build a config in three layers:

1. Start from a preset (`default`, plus `fast`/`full` for Game 1 or `quick` for Game 2).
2. Apply any command-line overrides that were passed.
3. Save the final config with the run as `config.json`.

To reproduce or inspect a run, load that saved file. The diagnostic tools accept it with `--config`.

---

## 13. What training produces (`logs/`, `models/`)

Each run gets a timestamped folder under both `models/` and `logs/`, for example `models/mode_rl_v3_pursuers_20260910_234336/`:

| Path | Content |
|---|---|
| `best/pursuer_model.pt` | The policy that scored highest in periodic evaluation. |
| `checkpoints/pursuer_model_<game steps>.pt` | Snapshots saved at intervals during training. |
| `final/pursuer_model.pt` | The policy at the end of training. |
| `config.json` | The exact settings used. |
| `logs/<run>/tensorboard_pursuers/` | Training and evaluation curves; view with `tensorboard --logdir logs`. |

Both folders are outputs, not source. They are excluded from Git and from the Docker image.

Saved models only load against the observation and action layout they were trained with. Pursuer models from before the observation grew to 28 features will not load now.

---

## 14. Docker and project housekeeping files

| File | Purpose |
|---|---|
| `Dockerfile` | Builds an image on Python 3.11 with the dependencies and the code. |
| `docker-compose.yml` | Named services: `train-robust`, `train-multi`, `test` (runs `test_logic.py`) and `dev` (a shell with the repo mounted). |
| `.dockerignore` | Keeps models, logs, videos and the virtual environment out of the image. |
| `requirements.txt` | Python dependencies. |
| `.gitignore` | Keeps outputs and caches out of Git. |
| `CONTRIBUTING.md`, `GITHUB_SETUP.md`, `LICENSE` | Contribution guidelines, publishing instructions, licence. |
| `docs/PURSUIT_EVASION_PROJECT_DOCUMENTATION.md`, `TEAM_WORK_TEMPLATE.md` | Team documentation templates with blanks still to fill in. |

---

## 15. A typical workflow

```bash
# 1. Set up
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Confirm the game logic is intact
python test_logic.py

# 3. Watch the hand-written behaviour, no training needed
python live_simulation.py

# 4. Train a pursuer policy
python train_multi.py --mode pursuers --preset quick --name my_run

# 5. Check what the policy learned to do
python tools/action_histogram.py --run-prefix my_run

# 6. Watch it, on the scenario it was trained on
python live_simulation.py --preset quick \
    --pursuer-model models/<run folder>/best/pursuer_model.pt

# 7. Measure it over several episodes without drawing
python simulate_multi.py --preset quick --episodes 10 --no-render \
    --pursuer-model models/<run folder>/best/pursuer_model.pt
```

---

## 16. Known gaps and things that do not work yet

These are worth knowing before presenting the project or building on it.

- **`train_robust.py` crashes at start.** It passes the raw two-team environment to PPO, which rejects it: `AssertionError: The algorithm only supports (Box, Discrete, MultiDiscrete, MultiBinary) as action spaces but Dict(...) was provided`. It would need to be rebuilt on the MAPPO trainer (`src/mappo.py`) that `train_multi.py` uses. The `train-robust` Docker Compose service runs this script, so it fails the same way.
- **"Self-play" does not yet pit the two learned policies against each other.** In `alternating` mode the pursuer policy always trains against heuristic evaders and the evader policy against heuristic pursuers. The two networks take turns training but never meet during training. They can be loaded together in the viewers.
- **The decoy role is never assigned during a game.** `FlockController.assign_decoy()` exists and is tested, and the environment has decoy rewards and observation slots, but nothing calls it in play. The evader's third action is described as a decoy signal in some comments but actually works as the scatter signal.
- **Several config fields are defined but have no effect**, for example `goal_attraction`, `leader_rotation`, `return_to_station_bonus`, `leave_station_unguarded` and `max_time_away_from_station`. No code reads them to change behaviour. They are kept because saved `config.json` files contain them.
- **Default-scenario captures are very hard for pursuers.** The quick preset's own notes record zero captures per episode at the default 600°/s evader turn rate, which is why that preset lowers it.
- **Dependencies**: pandas is needed by one tool but is missing from `requirements.txt`; SciPy is listed but unused.
- **CI does not run the test suite**, only import checks.

---

## 17. Glossary

| Term | Meaning |
|---|---|
| Arena | The circular play area. |
| Capture radius | How close a pursuer must get to catch an evader. |
| Checkpoint | A saved copy of the policy part-way through training. |
| Claim | A pursuer's commitment to chase a particular evader. |
| Lead intercept | Steering toward where a moving target will be, not where it is. |
| MlpPolicy | Stable-Baselines3's standard feed-forward neural network policy. |
| Nudge | The small heading correction the policy adds to the classical heading. |
| Pure pursuit | Steering straight at the target's current position. |
| Rollout | A batch of environment steps collected before each policy update. |
| Station | A base that pursuers defend and evaders try to capture. |
| Threat | An evader within 40 m of a station that is still standing. |
| Timestep | One environment step (0.1 s of simulated time). |
| Vectorised environment | Several copies of the environment run in parallel to collect experience faster. |
