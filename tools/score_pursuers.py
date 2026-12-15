#!/usr/bin/env python3
"""
Score a pursuer model (or the heuristic) on a fixed set of games.

Deterministic actions, heuristic evaders, quick preset unless --preset default.
Prints one markdown table row: captures per game, capture rate, pursuer wins,
games with a station lost, average game length and the guard / return / chase
share of the policy's decisions.

    python tools/score_pursuers.py --model models/<run>/final/pursuer_model.pt \
        --sensing radar --comms --radar-range 15 --num-evaders 5 --name "radio, seed 1"
    python tools/score_pursuers.py --model heuristic --seeds 100:130
"""

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.multi_config import (  # noqa: E402
    add_comms_args, apply_comms_args, get_default_multi_config, get_quick_pursuer_training_config,
)
from src.multi_environment import MultiAgentPursuitEnv  # noqa: E402


def build_config(args):
    cfg = get_quick_pursuer_training_config() if args.preset == "quick" else get_default_multi_config()
    apply_comms_args(cfg, args)
    if args.radar_range is not None:
        cfg.pursuer.radar_range = args.radar_range
    if args.num_evaders is not None:
        cfg.evader.num_evaders = args.num_evaders
    if args.num_stations is not None:
        cfg.station.num_stations = args.num_stations
    if args.model == "heuristic":
        cfg.pursuer.decision_mode = "heuristic"
    return cfg


def play(job):
    args, seeds = job
    import torch
    torch.set_num_threads(1)
    model = None
    if args.model != "heuristic":
        from src.mappo import load_team_controller
        model = load_team_controller(args.model)
    out = []
    for seed in seeds:
        cfg = build_config(args)
        env = MultiAgentPursuitEnv(cfg, train_pursuers=model is not None, train_evaders=False)
        obs, _ = env.reset(seed=seed)
        if model is not None:
            model.reset()  # fresh LSTM memory every game
        modes = np.zeros(5)
        for t in range(cfg.arena.max_steps):
            a = None
            if model is not None:
                a = model.act(obs["pursuers"])
                for m in np.asarray(a)[:, 0]:
                    modes[int(m)] += 1
            obs, _, term, trunc, _ = env.step({"pursuers": a})
            if term or trunc:
                break
        caps = sum(e.is_captured for e in env.evaders)
        lost = any(not s.is_active for s in env.stations) or any(e.is_at_goal for e in env.evaders)
        out.append((caps, caps == env.num_evaders, lost, t + 1, modes, env.num_evaders))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help="MAPPO .pt model, or 'heuristic'")
    p.add_argument("--name", default=None, help="Row label (default: the model path)")
    p.add_argument("--preset", choices=["default", "quick"], default="quick")
    p.add_argument("--seeds", default="100:130", help="start:stop (stop excluded)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--radar-range", type=float, default=None)
    p.add_argument("--num-evaders", type=int, default=None)
    p.add_argument("--num-stations", type=int, default=None)
    add_comms_args(p)
    args = p.parse_args()

    lo, hi = (int(x) for x in args.seeds.split(":"))
    seeds = list(range(lo, hi))
    chunks = [seeds[i::args.workers] for i in range(args.workers) if seeds[i::args.workers]]
    with Pool(len(chunks)) as pool:
        res = [r for part in pool.map(play, [(args, c) for c in chunks]) for r in part]

    n = len(res)
    caps = sum(r[0] for r in res)
    n_ev = res[0][5]
    modes = sum(r[4] for r in res)
    modes = modes / max(modes.sum(), 1)
    mode_txt = "" if args.model == "heuristic" else \
        f"{100 * modes[0]:.0f} / {100 * modes[1]:.0f} / {100 * modes[2:].sum():.0f}"
    print(f"| {args.name or args.model} | {caps / n:.2f} | {100 * caps / (n_ev * n):.1f}% | "
          f"{sum(r[1] for r in res)} / {n} | {sum(r[2] for r in res)} / {n} | "
          f"{np.mean([r[3] for r in res]):.0f} | {mode_txt} |")


if __name__ == "__main__":
    main()
