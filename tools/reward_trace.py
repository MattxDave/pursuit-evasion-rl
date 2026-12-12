#!/usr/bin/env python3
"""
Per-term pursuer reward trace.

Plays full episodes with scripted pursuer policies (and optionally a trained
checkpoint) and attributes every unit of reward to the config field that
produced it, by zeroing one PursuerRewardConfig field at a time and recomputing
the same step. Whatever is left over is reported as <hard-coded>. Use it to see
what the environment actually pays for a behavior before training on it.

Policies:
    return   every pursuer chooses 'return' (parks on the station)
    guard    every pursuer chooses 'guard' (orbits the patrol ring)
    chase    every pursuer chooses 'chase_1' (nearest evader, threat or not)
    threat   chase the nearest evader threatening my station, else guard

Examples:
    python tools/reward_trace.py
    python tools/reward_trace.py --policies return threat --seeds 1000 1001 1002
    python tools/reward_trace.py --checkpoint models/<run>/checkpoints/pursuer_model_900000_steps.zip
"""

import argparse
import dataclasses
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

warnings.filterwarnings("ignore")

from src.multi_config import MultiAgentConfig, get_quick_pursuer_training_config
from src.multi_environment import (
    MultiAgentPursuitEnv,
    PursuerTrainingEnv,
    PURSUER_MODE_GUARD,
    PURSUER_MODE_RETURN,
    PURSUER_MODE_CHASE_FIRST,
)

ActionFn = Callable[[dict, MultiAgentPursuitEnv], np.ndarray]


def attribute(env: MultiAgentPursuitEnv, captured, reached_goal, term, trunc) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Reward per pursuer attributed to each config field; residual = hard-coded terms."""
    cfg = env.config.pursuer_rewards
    fields = [f.name for f in dataclasses.fields(cfg)]
    full, _ = env._compute_rewards(captured, reached_goal, term, trunc)
    parts = {}
    for name in fields:
        saved = getattr(cfg, name)
        setattr(cfg, name, 0.0)
        without, _ = env._compute_rewards(captured, reached_goal, term, trunc)
        setattr(cfg, name, saved)
        parts[name] = full - without
    parts["<hard-coded>"] = full - sum(parts.values())
    return full, parts


def scripted(mode: int) -> ActionFn:
    return lambda obs, env: np.tile([mode, 2], (env.num_pursuers, 1))


def threat_chase(obs, env: MultiAgentPursuitEnv) -> np.ndarray:
    """Chase the nearest evader (observation slot order) that threatens my station, else guard."""
    limit = env.pursuer_cfg.intercept_priority_distance
    acts = np.zeros((env.num_pursuers, 2), dtype=np.int64)
    acts[:, 1] = 2  # zero nudge bin
    for i, p in enumerate(env.pursuers):
        station = env.stations[p.assigned_station]
        acts[i, 0] = PURSUER_MODE_GUARD
        for slot, e in enumerate(env._nearest_evaders(p)[:3]):
            if np.linalg.norm(e.position - station.position) < limit:
                acts[i, 0] = PURSUER_MODE_CHASE_FIRST + slot
                break
    return acts


def checkpoint_policy(path: str, config: MultiAgentConfig) -> ActionFn:
    from stable_baselines3 import PPO

    wrapper = PursuerTrainingEnv(config=config)
    model = PPO.load(path, env=wrapper, device="cpu")

    def act(obs, env):
        a, _ = model.predict(obs["pursuers"].flatten(), deterministic=True)
        return np.asarray(a).reshape(env.num_pursuers, 2)

    return act


POLICIES: Dict[str, ActionFn] = {
    "return": scripted(PURSUER_MODE_RETURN),
    "guard": scripted(PURSUER_MODE_GUARD),
    "chase": scripted(PURSUER_MODE_CHASE_FIRST),
    "threat": threat_chase,
}


def run(label: str, act_fn: ActionFn, config: MultiAgentConfig, seed: int) -> float:
    env = MultiAgentPursuitEnv(config=config)
    obs, _ = env.reset(seed=seed)
    n = env.num_pursuers
    sums = defaultdict(lambda: np.zeros(n))
    total = np.zeros(n)
    ctx = defaultdict(float)
    states = defaultdict(int)
    steps = 0

    while True:
        action = act_fn(obs, env)
        obs, rewards, term, trunc, info = env.step({"pursuers": action, "evaders": None})
        full, parts = attribute(env, info["captured"], info["reached_goal"], term, trunc)
        if not np.allclose(full, rewards["pursuers"]):
            print("  WARNING: attribution does not reproduce the step reward (reward fn not pure?)")
        for k, v in parts.items():
            sums[k] += v
        total += full
        steps += 1
        for p in env.pursuers:
            station = env.stations[p.assigned_station]
            ctx["dist_to_station"] += np.linalg.norm(p.position - station.position) / n
            ctx["radar_contacts"] += len(p.radar_contacts) / n
            ctx["battery"] += p.battery / n
            states[p.state.name] += 1
        if term or trunc:
            break

    if all(e.is_captured for e in env.evaders):
        outcome = "PURSUER WIN"
    elif term:
        outcome = "EVADER WIN (station lost)"
    else:
        outcome = "timeout"
    captures = sum(e.is_captured for e in env.evaders)

    print(f"\n=== {label} (seed {seed}): {steps} steps, {outcome}, captures={captures} ===")
    print(f"  mean per step: dist_to_station={ctx['dist_to_station'] / steps:5.1f} m  "
          f"radar_contacts={ctx['radar_contacts'] / steps:4.2f}  battery={ctx['battery'] / steps:5.1f}")
    print("  states: " + ", ".join(f"{k}={100 * v / (steps * n):.0f}%"
                                   for k, v in sorted(states.items(), key=lambda kv: -kv[1])))
    print(f"  {'term':<26}{'episode total/pursuer':>22}{'per step/pursuer':>18}")
    for k, v in sorted(sums.items(), key=lambda kv: -abs(kv[1].mean())):
        if abs(v.mean()) < 1e-9:
            continue
        print(f"  {k:<26}{v.mean():>22.2f}{v.mean() / steps:>18.4f}")
    print(f"  {'TOTAL':<26}{total.mean():>22.2f}{total.mean() / steps:>18.4f}")
    env.close()
    return float(total.mean())


def main() -> int:
    parser = argparse.ArgumentParser(description="Attribute per-step pursuer reward to config terms")
    parser.add_argument("--policies", nargs="+", default=["return", "guard", "threat"],
                        choices=list(POLICIES), help="Scripted policies to trace")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1000])
    parser.add_argument("--checkpoint", default=None, help="Also trace this PPO checkpoint (deterministic)")
    parser.add_argument("--config", default=None, help="config.json/yaml (default: quick preset)")
    args = parser.parse_args()

    config = MultiAgentConfig.load(args.config) if args.config else get_quick_pursuer_training_config()
    config.pursuer.decision_mode = "rl"

    summary = []
    for name in args.policies:
        for seed in args.seeds:
            summary.append((name, seed, run(name.upper(), POLICIES[name], config, seed)))
    if args.checkpoint:
        policy = checkpoint_policy(args.checkpoint, config)
        for seed in args.seeds:
            summary.append(("checkpoint", seed, run(f"CHECKPOINT {Path(args.checkpoint).name}", policy, config, seed)))

    print("\n=== Summary: episode total per pursuer ===")
    for name, seed, tot in summary:
        print(f"  {name:<12} seed {seed}: {tot:8.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
