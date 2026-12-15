#!/usr/bin/env python3
"""
Multi-Agent Simulation, Batch Evaluation & Recording
====================================================
Same tactical view as live_simulation.py (drawing lives in src/tactical_viz.py),
plus batch evaluation without rendering and frame recording to GIF / MP4.
Visuals only: nothing here changes agent behaviour.

Usage:
    python simulate_multi.py                                    # one heuristic episode, rendered
    python simulate_multi.py --pursuer-model models/<run>/final/pursuer_model.pt
    python simulate_multi.py --episodes 10 --no-render          # batch stats only
    python simulate_multi.py --save-video demo.gif              # record (GIF needs nothing extra)
    python simulate_multi.py --save-video demo.mp4              # MP4 if ffmpeg is on PATH, else falls back to GIF
"""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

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


def _load_model(path: Optional[str], label: str):
    if not path:
        return None
    if not Path(path).exists():
        print(f"WARNING: {label} model not found at {path}; using heuristic {label}s")
        return None
    from src.mappo import load_team_controller
    model = load_team_controller(path)
    print(f"Loaded {label} model: {path}")
    return model


def _outcome(env: MultiAgentPursuitEnv, terminated: bool) -> str:
    if all(e.is_captured for e in env.evaders):
        return "PURSUERS WIN — ALL EVADERS CAPTURED"
    if terminated:
        return "STATION LOST — EVADERS WIN"
    return "TIME OUT — STATIONS HELD"


class EliteMultiAgentSimulator:
    """Episode runner with optional rendering and recording."""

    def __init__(
        self,
        config: MultiAgentConfig,
        pursuer_model_path: Optional[str] = None,
        evader_model_path: Optional[str] = None,
        fullscreen: bool = False,
        record_video: bool = False,
        comms_overlay: bool = False,
    ):
        self.config = config
        self.comms_overlay = comms_overlay
        self.vcfg = VisualConfig()
        self.record_video = record_video
        self.fullscreen = fullscreen
        self.env = MultiAgentPursuitEnv(config=config)
        self.pursuer_model = _load_model(pursuer_model_path, "pursuer")
        self.evader_model = _load_model(evader_model_path, "evader")
        self.fig = None
        self.renderer: Optional[TacticalRenderer] = None

    # ---------------------------------------------------------------- figure
    def _ensure_figure(self):
        if self.fig is not None:
            return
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
        if self.fullscreen and not self.record_video:
            try:
                self.fig.canvas.manager.full_screen_toggle()
            except Exception:
                pass

    def render_frame(self, done: bool = False, terminated: bool = False) -> Optional[np.ndarray]:
        """Draw the current state; returns an RGB frame when recording."""
        self._ensure_figure()
        self.renderer.draw_arena(self.ax_main)
        self.renderer.draw_event_log(self.ax_log)
        self.renderer.draw_legend(self.ax_legend)
        if done:
            self.ax_main.text(0.5, 0.06, _outcome(self.env, terminated), transform=self.ax_main.transAxes,
                              fontsize=16, fontweight='bold', color=self.vcfg.HUD_TEXT, ha='center',
                              va='center', zorder=30,
                              bbox=dict(boxstyle='round,pad=0.5', facecolor=self.vcfg.HUD_BG,
                                        edgecolor=self.vcfg.ARENA_EDGE, linewidth=1.5))
        self.fig.canvas.draw()
        if self.record_video:
            rgba = np.asarray(self.fig.canvas.buffer_rgba())
            return rgba[..., :3].copy()
        if not matplotlib.get_backend().lower().startswith('agg'):
            plt.pause(0.001)
        return None

    # ---------------------------------------------------------------- episodes
    def run_episode(
        self,
        render: bool = True,
        render_delay: float = 0.02,
        verbose: bool = True,
        save_video: Optional[str] = None,
        seed: Optional[int] = None,
        max_steps: Optional[int] = None,
    ) -> Dict[str, Any]:
        obs, _ = self.env.reset(seed=seed)
        for model in (self.pursuer_model, self.evader_model):
            if model is not None:
                model.reset()  # clear each agent's LSTM memory
        if self.renderer is None:
            self.renderer = TacticalRenderer(self.env, comms_overlay=self.comms_overlay)
        else:
            self.renderer.reset_episode()

        stats: Dict[str, Any] = {
            'steps': 0, 'captures': [], 'goals_reached': [],
            'pursuer_rewards': 0.0, 'evader_rewards': 0.0,
            'frames': [] if save_video else None,
        }
        done = terminated = False
        t_start = time.perf_counter()

        while not done and (max_steps is None or stats['steps'] < max_steps):
            pursuer_actions = evader_actions = None
            # MAPPO models: each agent runs the shared network on its own observation
            if self.pursuer_model is not None:
                pursuer_actions = self.pursuer_model.act(obs['pursuers'])
            if self.evader_model is not None:
                evader_actions = self.evader_model.act(obs['evaders'])

            obs, rewards, terminated, truncated, info = self.env.step(
                {'pursuers': pursuer_actions, 'evaders': evader_actions})
            done = terminated or truncated
            self.renderer.observe(info)

            stats['steps'] += 1
            stats['pursuer_rewards'] += float(rewards['pursuers'].sum())
            stats['evader_rewards'] += float(rewards['evaders'].sum())
            stats['captures'].extend(info.get('captured', []))
            stats['goals_reached'].extend(info.get('reached_goal', []))

            if render:
                frame = self.render_frame(done=done, terminated=terminated)
                if save_video and frame is not None:
                    stats['frames'].append(frame)
                if render_delay and not self.record_video:
                    time.sleep(render_delay)

        stats['num_captured'] = sum(e.is_captured for e in self.env.evaders)
        stats['num_at_goal'] = sum(e.is_at_goal for e in self.env.evaders)
        stats['final_active_evaders'] = self.env.num_evaders - stats['num_captured'] - stats['num_at_goal']
        stats['stations_lost'] = sum(not s.is_active for s in self.env.stations)
        stats['redirects'] = self.renderer.redirects_total
        stats['outcome'] = _outcome(self.env, terminated)
        stats['wall_time'] = time.perf_counter() - t_start

        if verbose:
            print(f"\n--- Episode complete: {stats['outcome']} ---")
            print(f"Steps: {stats['steps']}   sim time: {self.env.current_time:.1f} s   "
                  f"wall: {stats['wall_time']:.1f} s")
            print(f"Captures: {stats['num_captured']}   stations lost: {stats['stations_lost']}   "
                  f"redirects: {stats['redirects']}")
            print(f"Pursuer reward: {stats['pursuer_rewards']:.2f}   evader reward: {stats['evader_rewards']:.2f}")

        if save_video and stats['frames']:
            self._save_video(stats['frames'], save_video)
        return stats

    def run_batch(self, num_episodes: int, render: bool = False, verbose: bool = True,
                  seed: Optional[int] = None) -> Dict[str, Any]:
        all_stats: List[Dict[str, Any]] = []
        for i in range(num_episodes):
            if verbose:
                print(f"\nEpisode {i + 1}/{num_episodes}")
            all_stats.append(self.run_episode(render=render, verbose=verbose,
                                              seed=None if seed is None else seed + i))
        n_ev = self.config.evader.num_evaders
        agg = {
            'num_episodes': num_episodes,
            'avg_steps': float(np.mean([s['steps'] for s in all_stats])),
            'avg_captures': float(np.mean([s['num_captured'] for s in all_stats])),
            'capture_rate': float(np.mean([s['num_captured'] / n_ev for s in all_stats])),
            'pursuer_wins': sum(s['num_captured'] == n_ev for s in all_stats),
            'stations_lost': sum(s['stations_lost'] > 0 for s in all_stats),
            'avg_pursuer_reward': float(np.mean([s['pursuer_rewards'] for s in all_stats])),
            'avg_evader_reward': float(np.mean([s['evader_rewards'] for s in all_stats])),
        }
        if verbose:
            print(f"\n{'=' * 50}\nBatch results ({num_episodes} episodes)\n{'=' * 50}")
            print(f"Avg steps: {agg['avg_steps']:.1f}")
            print(f"Avg captures: {agg['avg_captures']:.2f}  (capture rate {agg['capture_rate'] * 100:.1f}%)")
            print(f"Pursuer wins: {agg['pursuer_wins']}   episodes with a station lost: {agg['stations_lost']}")
            print(f"Avg pursuer reward: {agg['avg_pursuer_reward']:.2f}   "
                  f"avg evader reward: {agg['avg_evader_reward']:.2f}")
        return agg

    # ---------------------------------------------------------------- video
    def _save_video(self, frames: List[np.ndarray], path: str, fps: int = 20):
        out = Path(path)
        if out.suffix.lower() == '.mp4':
            ffmpeg = shutil.which('ffmpeg')
            if ffmpeg:
                h, w, _ = frames[0].shape
                cmd = [ffmpeg, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                       '-s', f'{w}x{h}', '-r', str(fps), '-i', '-', '-c:v', 'libx264',
                       '-pix_fmt', 'yuv420p', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', str(out)]
                proc = subprocess.run(cmd, input=b''.join(f.tobytes() for f in frames))
                if proc.returncode == 0:
                    print(f"Video saved: {out}  ({len(frames)} frames @ {fps} fps)")
                    return
                print("ffmpeg failed; falling back to GIF")
            else:
                print("ffmpeg not found on PATH; writing a GIF instead")
            out = out.with_suffix('.gif')
        from PIL import Image
        images = [Image.fromarray(f) for f in frames]
        images[0].save(str(out), save_all=True, append_images=images[1:],
                       duration=int(1000 / fps), loop=0, optimize=False)
        print(f"GIF saved: {out}  ({len(frames)} frames @ {fps} fps)")

    def close(self):
        self.env.close()
        if self.fig is not None:
            plt.close(self.fig)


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
    parser = argparse.ArgumentParser(description="Multi-agent pursuit simulation, batch evaluation and recording")
    parser.add_argument("--preset", choices=["default", "quick"], default=None,
                        help="Scenario (default: the one the model was trained on, else 'default')")
    parser.add_argument("--pursuer-model", type=str, default=None, help="MAPPO .pt model for pursuers (else heuristic)")
    parser.add_argument("--evader-model", type=str, default=None, help="MAPPO .pt model for evaders (else heuristic)")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--no-render", action="store_true", help="Disable rendering (batch evaluation)")
    parser.add_argument("--save-video", type=str, default=None, help="Record the episode to .gif or .mp4")
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--delay", type=float, default=0.02, help="Extra delay between rendered frames (s)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None, help="Stop an episode after N steps (smoke runs)")
    # Overrides only apply when passed; otherwise the tuned config is used
    parser.add_argument("--num-stations", type=int, default=None)
    parser.add_argument("--num-evaders", type=int, default=None)
    parser.add_argument("--arena-radius", type=float, default=None)
    parser.add_argument("--comms-overlay", action="store_true", help="Draw pursuer radio traffic")
    add_comms_args(parser)
    args = parser.parse_args()

    config = build_config(args)
    sim = EliteMultiAgentSimulator(
        config,
        pursuer_model_path=args.pursuer_model,
        evader_model_path=args.evader_model,
        fullscreen=args.fullscreen,
        record_video=args.save_video is not None,
        comms_overlay=args.comms_overlay,
    )
    try:
        if args.episodes == 1:
            sim.run_episode(render=not args.no_render, render_delay=args.delay,
                            save_video=args.save_video, seed=args.seed, max_steps=args.max_steps)
            if not args.no_render and not args.save_video and not matplotlib.get_backend().lower().startswith('agg'):
                plt.show()
        else:
            sim.run_batch(args.episodes, render=not args.no_render, seed=args.seed)
    except KeyboardInterrupt:
        print("\nStopped by user")
    finally:
        sim.close()


if __name__ == "__main__":
    main()
