#!/usr/bin/env python3
"""
Live Multi-Agent Pursuit-Evasion Simulation
===========================================
Real-time tactical view built for demos. Drawing lives in src/tactical_viz.py
(shared with simulate_multi.py); this script owns the window, the loop, and
the CLI. Visuals only: nothing here changes agent behaviour.

What you see
- Pursuer shape + colour per mode (guard / chase / return / recharge), with a
  pulse and tag whenever a pursuer switches mode or target.
- Arrowed links from each chasing pursuer to the evader it has claimed, a
  reticle on that evader and a badge listing every claimant.
- Fading path traces coloured by mode, a stats overlay, and an event log.

Usage:
    python live_simulation.py                                   # heuristic pursuers & evaders
    python live_simulation.py --pursuer-model models/<run>/final/pursuer_model.pt
    python live_simulation.py --speed 2 --fullscreen
    MPLBACKEND=Agg python live_simulation.py --max-steps 100 --snapshot frame.png   # headless
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.multi_config import (
    add_comms_args,
    apply_comms_args,
    MultiAgentConfig,
    get_default_multi_config,
    get_quick_pursuer_training_config,
)
from src.multi_environment import MultiAgentPursuitEnv
from src.tactical_viz import TacticalRenderer, VisualConfig


def load_model(path: Optional[str], label: str):
    if not path:
        return None
    if not Path(path).exists():
        print(f"WARNING: {label} model not found at {path}; using heuristic {label}s")
        return None
    from src.mappo import load_team_controller
    model = load_team_controller(path)
    print(f"Loaded {label} model: {path}")
    return model


def outcome_text(env: MultiAgentPursuitEnv, terminated: bool) -> str:
    if all(e.is_captured for e in env.evaders):
        return "PURSUERS WIN — ALL EVADERS CAPTURED"
    if terminated:
        return "STATION LOST — EVADERS WIN"
    return "TIME OUT — STATIONS HELD"


class LiveSimulation:
    """Window + loop around TacticalRenderer."""

    def __init__(self, config: MultiAgentConfig, pursuer_model=None, evader_model=None,
                 speed: float = 1.0, fullscreen: bool = False, seed: Optional[int] = None,
                 comms_overlay: bool = False):
        self.config = config
        self.pursuer_model = pursuer_model
        self.evader_model = evader_model
        self.speed = speed
        self.vcfg = VisualConfig()

        self.env = MultiAgentPursuitEnv(config)
        self.obs, _ = self.env.reset(seed=seed)
        for model in (pursuer_model, evader_model):
            if model is not None:
                model.reset()  # clear each agent's LSTM memory
        self.renderer = TacticalRenderer(self.env, comms_overlay=comms_overlay)

        self.done = False
        self.terminated = False
        self.step_count = 0
        self.rewards = {'pursuers': 0.0, 'evaders': 0.0}

        self._setup_figure(fullscreen)

    def _setup_figure(self, fullscreen: bool):
        plt.style.use('dark_background')
        self.fig = plt.figure(figsize=(16, 9.5), dpi=100)
        self.fig.patch.set_facecolor(self.vcfg.BG)
        gs = self.fig.add_gridspec(2, 2, height_ratios=[3.2, 1], width_ratios=[3.3, 1],
                                   left=0.005, right=0.995, top=0.995, bottom=0.005,
                                   hspace=0.03, wspace=0.02)
        self.ax_main = self.fig.add_subplot(gs[:, 0])
        self.ax_log = self.fig.add_subplot(gs[0, 1])
        self.ax_legend = self.fig.add_subplot(gs[1, 1])
        for ax in (self.ax_main, self.ax_log, self.ax_legend):
            ax.axis('off')
        if fullscreen:
            try:
                self.fig.canvas.manager.full_screen_toggle()
            except Exception:
                pass
        # C toggles the radio overlay (matplotlib binds it to "back" by default)
        plt.rcParams['keymap.back'] = [k for k in plt.rcParams['keymap.back'] if k != 'c']
        self.fig.canvas.mpl_connect('key_press_event', self._on_key)

    def _on_key(self, event):
        if event.key in ('c', 'C'):
            self.renderer.set_comms_overlay(not self.renderer.comms_overlay)
            print(f"Radio overlay {'on' if self.renderer.comms_overlay else 'off'}")

    # ------------------------------------------------------------------ loop
    def step(self):
        pursuer_actions = evader_actions = None
        # MAPPO models: each agent runs the shared network on its own observation
        if self.pursuer_model is not None:
            pursuer_actions = self.pursuer_model.act(self.obs['pursuers'])
        if self.evader_model is not None:
            evader_actions = self.evader_model.act(self.obs['evaders'])

        self.obs, rewards, terminated, truncated, info = self.env.step(
            {'pursuers': pursuer_actions, 'evaders': evader_actions})
        self.renderer.observe(info)
        self.rewards['pursuers'] += float(rewards['pursuers'].sum())
        self.rewards['evaders'] += float(rewards['evaders'].sum())
        self.step_count += 1
        self.terminated = terminated
        self.done = terminated or truncated

    def draw(self):
        self.renderer.draw_arena(self.ax_main)
        self.renderer.draw_event_log(self.ax_log, title="EVENTS")
        self.renderer.draw_legend(self.ax_legend)
        if self.done:
            self.ax_main.text(0.5, 0.06, outcome_text(self.env, self.terminated), transform=self.ax_main.transAxes,
                              fontsize=16, fontweight='bold', color=self.vcfg.HUD_TEXT, ha='center', va='center',
                              zorder=30, bbox=dict(boxstyle='round,pad=0.5', facecolor=self.vcfg.HUD_BG,
                                                   edgecolor=self.vcfg.ARENA_EDGE, linewidth=1.5))
        self.fig.canvas.draw()

    def run(self, max_steps: Optional[int] = None, snapshot: Optional[str] = None):
        headless = matplotlib.get_backend().lower().startswith('agg')
        frame_dt = self.env.arena_cfg.dt / max(self.speed, 1e-3)

        print("=" * 60)
        print("  LIVE MULTI-AGENT PURSUIT SIMULATION")
        print("=" * 60)
        print(f"Arena radius: {self.config.arena.radius} m   stations: {len(self.env.stations)}   "
              f"pursuers: {self.env.num_pursuers}   evaders: {self.env.num_evaders}")
        print(f"Pursuers: {'RL policy' if self.pursuer_model else 'heuristic'} "
              f"(decision_mode={self.config.pursuer.decision_mode})   "
              f"Evaders: {'RL policy' if self.evader_model else 'heuristic'}")
        print(f"Speed: {self.speed}x   {'headless' if headless else 'interactive'}")
        print("=" * 60)

        frames = 0
        t_start = time.perf_counter()
        while not self.done and (max_steps is None or self.step_count < max_steps):
            if not headless and not plt.fignum_exists(self.fig.number):
                break
            t0 = time.perf_counter()
            self.step()
            self.draw()
            frames += 1
            if not headless:
                plt.pause(max(0.001, frame_dt - (time.perf_counter() - t0)))
        elapsed = time.perf_counter() - t_start

        print(f"\nSteps: {self.step_count}   sim time: {self.env.current_time:.1f} s   "
              f"render: {frames / max(elapsed, 1e-6):.1f} fps")
        print(f"Captures: {self.renderer.captures}   redirects: {self.renderer.redirects_total}")
        print(f"Pursuer reward: {self.rewards['pursuers']:.2f}   evader reward: {self.rewards['evaders']:.2f}")
        if self.done:
            print(f"Outcome: {outcome_text(self.env, self.terminated)}")

        if snapshot:
            self.fig.savefig(snapshot, dpi=110, facecolor=self.fig.get_facecolor())
            print(f"Snapshot saved: {snapshot}")
        if not headless and plt.fignum_exists(self.fig.number):
            plt.show()


def build_config(args) -> MultiAgentConfig:
    """
    The scenario: the one the pursuer (else evader) model was trained on, when a model
    is given and --preset is not; otherwise the preset. Flags passed on the command line
    (--num-evaders, --sensing, --comms, ...) are applied on top.
    """
    from src.mappo import model_config
    config = None
    if args.preset is None:
        config = model_config(args.pursuer_model) or model_config(args.evader_model)
        if config is not None:
            print("Scenario: the one the model was trained on")
    if config is None:
        config = get_quick_pursuer_training_config() if args.preset == "quick" else get_default_multi_config()
    if args.num_stations is not None:
        config.station.num_stations = args.num_stations
    if args.num_evaders is not None:
        config.evader.num_evaders = args.num_evaders
    if args.arena_radius is not None:
        config.arena.radius = args.arena_radius
    return apply_comms_args(config, args)


def main():
    parser = argparse.ArgumentParser(description="Live multi-agent pursuit-evasion demo")
    parser.add_argument('--preset', choices=['default', 'quick'], default=None,
                        help="Scenario (default: the one the model was trained on, else 'default')")
    parser.add_argument('--pursuer-model', type=str, default=None, help="MAPPO .pt model for pursuers (else heuristic)")
    parser.add_argument('--evader-model', type=str, default=None, help="MAPPO .pt model for evaders (else heuristic)")
    parser.add_argument('--speed', type=float, default=1.0, help="Playback speed multiplier")
    parser.add_argument('--fullscreen', action='store_true')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--max-steps', type=int, default=None, help="Stop after N steps (smoke runs)")
    parser.add_argument('--snapshot', type=str, default=None, help="Save the final frame to this PNG")
    parser.add_argument('--num-stations', type=int, default=None)
    parser.add_argument('--num-evaders', type=int, default=None)
    parser.add_argument('--arena-radius', type=float, default=None)
    parser.add_argument('--comms-overlay', action='store_true', help="Draw pursuer radio traffic (C toggles)")
    add_comms_args(parser)
    args = parser.parse_args()

    config = build_config(args)
    sim = LiveSimulation(
        config,
        pursuer_model=load_model(args.pursuer_model, "pursuer"),
        evader_model=load_model(args.evader_model, "evader"),
        speed=args.speed, fullscreen=args.fullscreen, seed=args.seed,
        comms_overlay=args.comms_overlay,
    )
    try:
        sim.run(max_steps=args.max_steps, snapshot=args.snapshot)
    except KeyboardInterrupt:
        print("\nStopped by user")
    finally:
        sim.env.close()


if __name__ == '__main__':
    main()
