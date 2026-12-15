#!/usr/bin/env python3
"""
Pursuer action histogram for a trained RL-mode policy.

Loads the most recent checkpoint of a pursuer training run (read-only), plays a
few episodes against the heuristic evaders, and prints how often the policy
chose each mode: guard, return, chase_1, chase_2, chase_3. Use it to spot a
policy that has collapsed into a single mode.

The script never imports train_multi and never spawns subprocess envs, so it
cannot interfere with a training process that is still running.

Examples:
    python tools/action_histogram.py                     # newest checkpoint of newest mode_rl_v1 run
    python tools/action_histogram.py --episodes 10
    python tools/action_histogram.py --best              # best/pursuer_model.pt instead of checkpoints/
    python tools/action_histogram.py --checkpoint models/<run>/checkpoints/pursuer_model_300000.pt
"""

import argparse
import re
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

warnings.filterwarnings("ignore")

from src.multi_config import MultiAgentConfig, get_quick_pursuer_training_config
from src.mappo import TeamController, load_policy
from src.multi_environment import (
    MultiAgentPursuitEnv,
    PURSUER_MODE_NAMES,
    PURSUER_NUM_MODES,
)

MIN_FILE_AGE_S = 5.0  # a checkpoint younger than this may still be being written
STEP_RE = re.compile(r"pursuer_model_(\d+)\.pt$")


def find_run_dir(models_dir: Path, run_prefix: str, run: Optional[str]) -> Optional[Path]:
    """Newest run directory matching the prefix (or the one named by --run)."""
    if run is not None:
        p = Path(run)
        return p if p.is_dir() else models_dir / run
    candidates = sorted(d for d in models_dir.glob(f"{run_prefix}_pursuers_*") if d.is_dir())
    return candidates[-1] if candidates else None


def checkpoint_candidates(run_dir: Path) -> List[Path]:
    """Checkpoints in the run, highest step count first, excluding files that may be mid-write."""
    files = []
    now = time.time()
    for f in (run_dir / "checkpoints").glob("pursuer_model_*.pt"):
        m = STEP_RE.search(f.name)
        if not m:
            continue
        age = now - f.stat().st_mtime
        if age < MIN_FILE_AGE_S:
            print(f"  skipping {f.name}: modified {age:.1f}s ago (may be mid-write)")
            continue
        files.append((int(m.group(1)), f))
    files.sort(reverse=True)
    return [f for _, f in files]


def load_model(paths: List[Path], env: MultiAgentPursuitEnv):
    """Try each checkpoint in order until one loads; returns (policy, path) or (None, None)."""
    for path in paths:
        try:
            policy = load_policy(path)
        except Exception as e:  # partial file, old SB3 .zip, ...
            print(f"  could not load {path.name}: {type(e).__name__}: {e}")
            continue
        if policy.action_space != env.pursuer_action_space:
            print(f"  {path.name}: action space {policy.action_space} does not match env "
                  f"{env.pursuer_action_space}")
            continue
        return policy, path
    return None, None


def build_config(config_path: Optional[str]) -> MultiAgentConfig:
    if config_path:
        return MultiAgentConfig.load(config_path)
    cfg = get_quick_pursuer_training_config()
    cfg.pursuer.decision_mode = "rl"
    return cfg


def run_episodes(policy, env: MultiAgentPursuitEnv, episodes: int, deterministic: bool, seed: int):
    """Play episodes; return per-pursuer mode counts, effective-state counts, and episode summaries."""
    n = env.num_pursuers
    chosen = [Counter() for _ in range(n)]       # raw policy choice per pursuer
    effective = Counter()                        # pursuer state after overrides / arbitration
    summaries = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        ctrl = TeamController(policy, deterministic=deterministic)  # fresh LSTM memory
        steps = captures = redirects = 0
        done = False
        while not done:
            action = ctrl.act(obs["pursuers"])
            for i in range(n):
                chosen[i][int(action[i, 0])] += 1
            obs, _, term, trunc, info = env.step({"pursuers": action, "evaders": None})
            effective.update(info["pursuer_states"])
            captures += len(info["captured"])
            redirects += info.get("pursuer_redirects", 0)
            steps += 1
            done = term or trunc
        multi = env
        if all(e.is_captured for e in multi.evaders):
            outcome = "PURSUER WIN (all captured)"
        elif term:
            outcome = "EVADER WIN (station captured)"
        else:
            outcome = "timeout"
        summaries.append((ep, steps, outcome, captures, redirects))
    return chosen, effective, summaries


def print_report(label: str, chosen, effective, summaries, threshold: float) -> Optional[str]:
    """Print one histogram block; return a collapse description if one mode dominates."""
    n = len(chosen)
    total = sum(sum(c.values()) for c in chosen)
    all_modes = Counter()
    for c in chosen:
        all_modes.update(c)

    print(f"\n=== {label}: {len(summaries)} episodes, {total:,} pursuer-decisions ===")
    header = f"{'mode':<10}{'count':>9}{'pct':>8}  " + "  ".join(f"p{i:<5}" for i in range(n))
    print(header)
    print("-" * len(header))
    for m in range(PURSUER_NUM_MODES):
        cnt = all_modes[m]
        pcts = "  ".join(
            f"{100.0 * chosen[i][m] / max(1, sum(chosen[i].values())):5.1f}%" for i in range(n)
        )
        print(f"{PURSUER_MODE_NAMES[m]:<10}{cnt:>9}{100.0 * cnt / max(1, total):7.1f}%  {pcts}")

    print("\nEffective pursuer state after battery override / arbitration:")
    eff_total = max(1, sum(effective.values()))
    for state, cnt in sorted(effective.items(), key=lambda kv: -kv[1]):
        print(f"  {state:<13}{cnt:>9}{100.0 * cnt / eff_total:7.1f}%")

    print("\nEpisodes:")
    for ep, steps, outcome, captures, redirects in summaries:
        print(f"  ep {ep}: {steps:>5} steps  {outcome:<30} captures={captures}  redirects={redirects}")

    if not all_modes:
        return None
    top_mode, top_cnt = all_modes.most_common(1)[0]
    share = top_cnt / max(1, total)
    if share >= threshold:
        return f"{PURSUER_MODE_NAMES[top_mode]} chosen {100 * share:.1f}% of the time"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Histogram of pursuer modes chosen by a trained policy")
    parser.add_argument("--run-prefix", default="mode_rl_v1", help="Run name prefix under models/")
    parser.add_argument("--run", default=None, help="Explicit run directory (overrides --run-prefix)")
    parser.add_argument("--checkpoint", default=None, help="Explicit checkpoint .pt (overrides discovery)")
    parser.add_argument("--best", action="store_true", help="Use <run>/best/pursuer_model.pt")
    parser.add_argument("--config", default=None, help="config.json/yaml of the run (default: the run's config.json, else the quick preset)")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--sampling", choices=["deterministic", "stochastic", "both"], default="both")
    parser.add_argument("--collapse-threshold", type=float, default=0.90,
                        help="Share of one mode (deterministic run) that counts as collapse")
    args = parser.parse_args()

    models_dir = REPO_ROOT / "models"

    # ---- locate checkpoint(s) ----
    if args.checkpoint:
        paths = [Path(args.checkpoint)]
        run_dir = paths[0].parent.parent
    else:
        run_dir = find_run_dir(models_dir, args.run_prefix, args.run)
        if run_dir is None or not run_dir.is_dir():
            print(f"No run directory matching '{args.run_prefix}_pursuers_*' under {models_dir}")
            return 1
        if args.best:
            paths = [run_dir / "best" / "pursuer_model.pt"]
        else:
            paths = checkpoint_candidates(run_dir)
        if not paths:
            print(f"No loadable checkpoints found in {run_dir}")
            return 1

    print(f"Run:        {run_dir}")
    config_path = args.config
    if config_path is None and (run_dir / "config.json").exists():
        config_path = str(run_dir / "config.json")  # the run's own scenario (radar, radio, evaders)
    config = build_config(config_path)
    print(f"Config:     {config_path or 'quick preset'}")
    env = MultiAgentPursuitEnv(config=config, train_pursuers=True, train_evaders=False)
    model, path = load_model(paths, env)
    if model is None:
        print("No checkpoint could be loaded.")
        return 1
    print(f"Checkpoint: {path}")
    print(f"Env:        {env.num_pursuers} pursuers, action space {env.pursuer_action_space} each, "
          f"decision_mode={config.pursuer.decision_mode}, "
          f"claim_arbitration={config.pursuer.claim_arbitration}")

    # ---- play ----
    modes = ["deterministic", "stochastic"] if args.sampling == "both" else [args.sampling]
    verdicts = {}
    for sampling in modes:
        chosen, effective, summaries = run_episodes(
            model, env, args.episodes, deterministic=(sampling == "deterministic"), seed=args.seed
        )
        verdicts[sampling] = print_report(sampling, chosen, effective, summaries, args.collapse_threshold)

    # ---- verdict ----
    print("\n=== Verdict ===")
    det = verdicts.get("deterministic")
    sto = verdicts.get("stochastic")
    if det and sto:
        print(f"COLLAPSED: {det} (deterministic) and {sto} (stochastic). "
              "The action distribution itself has collapsed, not just the argmax.")
    elif det:
        print(f"Argmax collapse: {det} (deterministic), but the stochastic distribution still varies.")
    elif "deterministic" in verdicts:
        print("Not collapsed: no single mode exceeds "
              f"{100 * args.collapse_threshold:.0f}% of deterministic decisions.")
    else:
        print("(run with --sampling deterministic or both for a collapse verdict)")

    env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
