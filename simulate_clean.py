#!/usr/bin/env python3
"""
Clean & Spacious Multi-Agent Simulation
=======================================
Light-themed, minimalist visualization with organized layout.

Usage:
    python simulate_clean.py                      # Default view
    python simulate_clean.py --pursuer-model path # With trained model
    python simulate_clean.py --fullscreen         # Fullscreen mode
    python simulate_clean.py --save-video out.mp4 # Save recording
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge
from collections import deque
from typing import Optional
import time


from src.multi_config import MultiAgentConfig, get_default_multi_config
from src.multi_environment import MultiAgentPursuitEnv
from src.mappo import load_team_controller
from src.multi_agents import PursuerState, EvaderRole


class CleanVisualizer:
    """Clean, spacious visualization with light theme."""
    
    # Light color palette
    COLORS = {
        # Background
        'bg': '#f8f9fa',
        'arena_bg': '#ffffff',
        'grid': '#e9ecef',
        'grid_major': '#dee2e6',
        
        # Arena
        'arena_edge': '#495057',
        'arena_fill': '#f8f9fa',
        
        # Stations
        'station': '#339af0',
        'station_captured': '#ff6b6b',
        'station_zone': '#339af020',
        'station_patrol': '#74c0fc',
        
        # Pursuers - Blue shades
        'pursuer_guard': '#228be6',
        'pursuer_chase': '#fa5252',
        'pursuer_return': '#fab005',
        'pursuer_recharge': '#7950f2',
        
        # Evaders - Orange/Red shades
        'evader': '#fd7e14',
        'evader_leader': '#e8590c',
        'evader_decoy': '#ffa94d',
        'evader_captured': '#adb5bd',
        
        # UI
        'text': '#212529',
        'text_light': '#6c757d',
        'panel_bg': '#ffffff',
        'panel_border': '#dee2e6',
        'success': '#40c057',
        'warning': '#fab005',
        'danger': '#fa5252',
        
        # Trails
        'trail_p': '#74c0fc',
        'trail_e': '#ffc078',
    }
    
    def __init__(self, config: MultiAgentConfig, 
                 pursuer_model_path: Optional[str] = None,
                 evader_model_path: Optional[str] = None,
                 fullscreen: bool = False):
        self.config = config
        self.C = self.COLORS
        
        # Create environment
        self.env = MultiAgentPursuitEnv(
            config=config,
            train_pursuers=pursuer_model_path is not None,
            train_evaders=evader_model_path is not None,
        )
        
        # Load models
        self.pursuer_model = load_team_controller(pursuer_model_path)
        self.evader_model = load_team_controller(evader_model_path)
        
        # Setup figure - wide layout with side panel
        plt.style.use('default')
        self.fig = plt.figure(figsize=(18, 10), dpi=100)
        self.fig.patch.set_facecolor(self.C['bg'])
        
        # Create layout: main arena + right info panel
        self.gs = self.fig.add_gridspec(1, 2, width_ratios=[3, 1], wspace=0.02)
        
        # Main arena
        self.ax_arena = self.fig.add_subplot(self.gs[0, 0])
        self.ax_arena.set_facecolor(self.C['arena_bg'])
        
        # Info panel
        self.ax_info = self.fig.add_subplot(self.gs[0, 1])
        self.ax_info.set_facecolor(self.C['panel_bg'])
        self.ax_info.axis('off')
        
        if fullscreen:
            plt.get_current_fig_manager().full_screen_toggle()
        
        # State
        self.radar_angle = 0
        self.trails = {
            'pursuers': [deque(maxlen=100) for _ in range(self.env.num_pursuers)],
            'evaders': [deque(maxlen=100) for _ in range(self.env.num_evaders)],
        }
        
    def _draw_arena_elements(self):
        """Draw arena background elements."""
        C = self.C
        R = self.config.arena.radius
        
        # Arena boundary
        arena = Circle((0, 0), R, facecolor=C['arena_fill'], 
                      edgecolor=C['arena_edge'], linewidth=2.5, zorder=1)
        self.ax_arena.add_patch(arena)
        
        # Subtle grid - concentric circles
        for r in np.arange(15, R, 15):
            circle = Circle((0, 0), r, fill=False, color=C['grid'], 
                          linewidth=0.8, linestyle='-', alpha=0.6, zorder=2)
            self.ax_arena.add_patch(circle)
        
        # Crosshair
        self.ax_arena.plot([-R*0.95, R*0.95], [0, 0], color=C['grid_major'], 
                          linewidth=1, alpha=0.5, zorder=2)
        self.ax_arena.plot([0, 0], [-R*0.95, R*0.95], color=C['grid_major'], 
                          linewidth=1, alpha=0.5, zorder=2)
        
        # Range labels
        for r in [15, 30, 45]:
            if r < R:
                self.ax_arena.text(r*0.707, r*0.707, f'{r}m', fontsize=7, 
                                  color=C['text_light'], ha='center', va='center')
    
    def _draw_station(self, station, idx: int):
        """Draw a station."""
        C = self.C
        pos = station.position
        
        # Patrol zone
        patrol = Circle(pos, self.config.pursuer.guard_patrol_radius,
                       fill=False, color=C['station_patrol'], linewidth=1.5, 
                       linestyle='--', alpha=0.6, zorder=3)
        self.ax_arena.add_patch(patrol)
        
        # Station core
        color = C['station'] if station.is_active else C['station_captured']
        core = Circle(pos, station.radius, facecolor=color, 
                     edgecolor='white', linewidth=2, alpha=0.9, zorder=5)
        self.ax_arena.add_patch(core)
        
        # Label
        self.ax_arena.text(pos[0], pos[1], f'S{idx}', fontsize=10, 
                          fontweight='bold', color='white', ha='center', va='center', zorder=6)
        
        # Capture progress
        if station.capture_progress > 0 and station.is_active:
            theta = np.linspace(0, 2*np.pi*station.capture_progress, 30)
            r = station.radius + 2
            x = pos[0] + r * np.cos(theta)
            y = pos[1] + r * np.sin(theta)
            self.ax_arena.plot(x, y, color=C['danger'], linewidth=3, zorder=7)
    
    def _draw_pursuer(self, pursuer, idx: int):
        """Draw a pursuer agent."""
        C = self.C
        pos = pursuer.position
        
        # State colors
        state_colors = {
            PursuerState.GUARDING: C['pursuer_guard'],
            PursuerState.INTERCEPTING: C['pursuer_chase'],
            PursuerState.RETURNING: C['pursuer_return'],
            PursuerState.RECHARGING: C['pursuer_recharge'],
        }
        color = state_colors.get(pursuer.state, C['pursuer_guard'])
        
        # Trail
        trail = self.trails['pursuers'][idx]
        if len(trail) > 1:
            arr = np.array(trail)
            self.ax_arena.plot(arr[:, 0], arr[:, 1], color=C['trail_p'], 
                             linewidth=2, alpha=0.4, zorder=8)
        
        # Radar (when intercepting)
        if pursuer.state == PursuerState.INTERCEPTING:
            radar = Circle(pos, pursuer.radar_range, fill=True, 
                          color=C['pursuer_guard'], alpha=0.08, zorder=3)
            self.ax_arena.add_patch(radar)
            
            # Sweep
            sweep = Wedge(pos, pursuer.radar_range, 
                         np.degrees(self.radar_angle),
                         np.degrees(self.radar_angle + 45),
                         facecolor=C['pursuer_guard'], alpha=0.15, zorder=4)
            self.ax_arena.add_patch(sweep)
        
        # Velocity arrow
        if np.linalg.norm(pursuer.velocity) > 0.1:
            self.ax_arena.arrow(pos[0], pos[1], 
                              pursuer.velocity[0]*2, pursuer.velocity[1]*2,
                              head_width=1.5, head_length=1, 
                              fc='white', ec='white', alpha=0.8, zorder=12)
        
        # Agent body
        self.ax_arena.scatter(pos[0], pos[1], s=500, c=color, 
                            edgecolors='white', linewidths=2.5, 
                            marker='o', zorder=13)
        
        # Direction line
        end = pos + pursuer.heading * 5
        self.ax_arena.plot([pos[0], end[0]], [pos[1], end[1]], 
                          color='white', linewidth=2.5, zorder=14)
        
        # ID
        self.ax_arena.text(pos[0]+4, pos[1]+4, f'P{idx}', fontsize=9,
                          fontweight='bold', color=C['text'],
                          bbox=dict(boxstyle='round,pad=0.25', 
                                   facecolor='white', edgecolor=color, linewidth=2),
                          zorder=15)
        
        # Target line
        if pursuer.target_evader_id is not None:
            target = next((e for e in self.env.evaders 
                          if e.evader_id == pursuer.target_evader_id and not e.is_captured), None)
            if target:
                self.ax_arena.plot([pos[0], target.position[0]], 
                                 [pos[1], target.position[1]],
                                 color=C['pursuer_chase'], linewidth=1.5, 
                                 linestyle='--', alpha=0.4, zorder=9)
    
    def _draw_evader(self, evader, idx: int):
        """Draw an evader agent."""
        C = self.C
        
        if evader.is_captured:
            return
        
        pos = evader.position
        
        # Role styling
        if evader.role == EvaderRole.LEADER:
            color, marker = C['evader_leader'], '^'
        elif evader.role == EvaderRole.DECOY:
            color, marker = C['evader_decoy'], 'D'
        else:
            color, marker = C['evader'], 'o'
        
        # Trail
        trail = self.trails['evaders'][idx]
        if len(trail) > 1:
            arr = np.array(trail)
            self.ax_arena.plot(arr[:, 0], arr[:, 1], color=C['trail_e'], 
                             linewidth=2, alpha=0.4, zorder=8)
        
        # Velocity arrow
        if np.linalg.norm(evader.velocity) > 0.1:
            self.ax_arena.arrow(pos[0], pos[1],
                              evader.velocity[0]*1.5, evader.velocity[1]*1.5,
                              head_width=1.2, head_length=0.8,
                              fc='white', ec='white', alpha=0.7, zorder=12)
        
        # Body
        self.ax_arena.scatter(pos[0], pos[1], s=400, c=color,
                            edgecolors='white', linewidths=2.5,
                            marker=marker, zorder=13)
        
        # Direction
        end = pos + evader.heading * 4
        self.ax_arena.plot([pos[0], end[0]], [pos[1], end[1]],
                          color='white', linewidth=2, zorder=14)
        
        # ID + chase count
        chase_text = f"({len(evader.chasing_pursuers)})" if evader.chasing_pursuers else ""
        self.ax_arena.text(pos[0]-4, pos[1]-5, f'E{idx}{chase_text}', fontsize=9,
                          fontweight='bold', color=C['text'],
                          bbox=dict(boxstyle='round,pad=0.25',
                                   facecolor='white', edgecolor=color, linewidth=2),
                          zorder=15)
    
    def _draw_info_panel(self, step: int, time: float):
        """Draw organized info panel on the right."""
        C = self.C
        ax = self.ax_info
        ax.clear()
        ax.set_facecolor(C['panel_bg'])
        ax.axis('off')
        
        # Calculate statistics
        active = sum(1 for e in self.env.evaders if not e.is_captured and not e.is_at_goal)
        captured = sum(1 for e in self.env.evaders if e.is_captured)
        escaped = sum(1 for e in self.env.evaders if e.is_at_goal)
        stations_lost = sum(1 for s in self.env.stations if not s.is_active)
        
        # Header
        y_pos = 0.95
        ax.text(0.5, y_pos, 'SIMULATION STATUS', fontsize=14, fontweight='bold',
               color=C['text'], ha='center', transform=ax.transAxes)
        y_pos -= 0.06
        
        # Time and step
        ax.text(0.5, y_pos, f'Step: {step} | Time: {time:.1f}s', fontsize=10,
               color=C['text_light'], ha='center', transform=ax.transAxes)
        y_pos -= 0.08
        
        # Separator
        ax.axhline(y=y_pos, xmin=0.1, xmax=0.9, color=C['panel_border'], linewidth=1)
        y_pos -= 0.04
        
        # Evader status section
        ax.text(0.1, y_pos, 'EVADERS', fontsize=12, fontweight='bold',
               color=C['evader'], transform=ax.transAxes)
        y_pos -= 0.05
        
        status_text = f"Active: {active}  |  Captured: {captured}  |  Escaped: {escaped}"
        ax.text(0.1, y_pos, status_text, fontsize=10, color=C['text'], transform=ax.transAxes)
        y_pos -= 0.06
        
        # Evader list
        for i, e in enumerate(self.env.evaders):
            if e.is_captured:
                status, color = "Captured", C['text_light']
            elif e.is_at_goal:
                status, color = "Escaped", C['success']
            else:
                dist = np.linalg.norm(e.goal - e.position)
                status, color = f"{dist:.1f}m", C['text']
            
            chase_info = f" [Chased by {len(e.chasing_pursuers)}]" if e.chasing_pursuers else ""
            role_short = e.role.name[:3]
            text = f"E{i} ({role_short}): {status}{chase_info}"
            ax.text(0.1, y_pos, text, fontsize=9, color=color, transform=ax.transAxes)
            y_pos -= 0.04
        
        y_pos -= 0.02
        ax.axhline(y=y_pos, xmin=0.1, xmax=0.9, color=C['panel_border'], linewidth=1)
        y_pos -= 0.04
        
        # Station status
        ax.text(0.1, y_pos, 'STATIONS', fontsize=12, fontweight='bold',
               color=C['station'], transform=ax.transAxes)
        y_pos -= 0.05
        
        for i, s in enumerate(self.env.stations):
            if s.is_active:
                status = "Secure" if s.capture_progress == 0 else f"Capturing {s.capture_progress*100:.0f}%"
                color = C['success'] if s.capture_progress == 0 else C['warning']
            else:
                status, color = "CAPTURED", C['danger']
            
            ax.text(0.1, y_pos, f"S{i}: {status}", fontsize=9, 
                   color=color, transform=ax.transAxes)
            y_pos -= 0.04
        
        y_pos -= 0.02
        ax.axhline(y=y_pos, xmin=0.1, xmax=0.9, color=C['panel_border'], linewidth=1)
        y_pos -= 0.04
        
        # Pursuer status
        ax.text(0.1, y_pos, 'PURSUERS', fontsize=12, fontweight='bold',
               color=C['pursuer_guard'], transform=ax.transAxes)
        y_pos -= 0.05
        
        state_icons = {
            PursuerState.GUARDING: '🛡️',
            PursuerState.INTERCEPTING: '⚡',
            PursuerState.RETURNING: '↩️',
            PursuerState.RECHARGING: '🔋',
        }
        
        for i, p in enumerate(self.env.pursuers):
            icon = state_icons.get(p.state, '?')
            battery_bar = '█' * int(p.battery_percent / 20) + '░' * (5 - int(p.battery_percent / 20))
            target = f"→E{p.target_evader_id}" if p.target_evader_id else ""
            
            text = f"P{i} {icon} {battery_bar} {p.battery_percent:.0f}% {target}"
            ax.text(0.1, y_pos, text, fontsize=9, color=C['text'], transform=ax.transAxes)
            y_pos -= 0.04
        
        y_pos -= 0.02
        ax.axhline(y=y_pos, xmin=0.1, xmax=0.9, color=C['panel_border'], linewidth=1)
        y_pos -= 0.04
        
        # Legend
        ax.text(0.1, y_pos, 'LEGEND', fontsize=12, fontweight='bold',
               color=C['text'], transform=ax.transAxes)
        y_pos -= 0.05
        
        legend_items = [
            (C['pursuer_guard'], "Guard"),
            (C['pursuer_chase'], "Chasing"),
            (C['pursuer_return'], "Returning"),
            (C['evader'], "Evader"),
            (C['evader_leader'], "Leader"),
            (C['evader_decoy'], "Decoy"),
        ]
        
        for color, label in legend_items:
            ax.scatter([0.12], [y_pos], s=80, c=color, marker='o',
                      transform=ax.transAxes, zorder=10)
            ax.text(0.18, y_pos, label, fontsize=9, 
                   color=C['text'], transform=ax.transAxes, va='center')
            y_pos -= 0.04
    
    def render(self, step: int = 0, time: float = 0.0):
        """Render the complete frame."""
        C = self.C
        R = self.config.arena.radius
        
        # Clear arena
        self.ax_arena.clear()
        self.ax_arena.set_facecolor(C['arena_bg'])
        self.ax_arena.set_xlim(-R*1.1, R*1.1)
        self.ax_arena.set_ylim(-R*1.1, R*1.1)
        self.ax_arena.set_aspect('equal')
        self.ax_arena.axis('off')
        
        # Draw elements
        self._draw_arena_elements()
        
        for i, s in enumerate(self.env.stations):
            self._draw_station(s, i)
        
        for i, p in enumerate(self.env.pursuers):
            self._draw_pursuer(p, i)
        
        for i, e in enumerate(self.env.evaders):
            self._draw_evader(e, i)
        
        # Info panel
        self._draw_info_panel(step, time)
        
        self.fig.canvas.draw()
        plt.pause(0.001)
    
    def run_episode(self, render_delay: float = 0.05, save_video: Optional[str] = None):
        """Run a full episode."""
        obs, info = self.env.reset()
        for model in (self.pursuer_model, self.evader_model):
            if model is not None:
                model.reset()  # clear each agent's LSTM memory
        
        frames = []
        step = 0
        done = False
        
        print("\n" + "="*50)
        print("  CLEAN MULTI-AGENT SIMULATION")
        print("="*50)
        
        while not done:
            # Get actions
            p_act = None
            e_act = None
            
            # MAPPO models: each agent runs the shared network on its own observation
            if self.pursuer_model:
                p_act = self.pursuer_model.act(obs['pursuers'])
            
            if self.evader_model:
                e_act = self.evader_model.act(obs['evaders'])
            
            # Step
            obs, rewards, term, trunc, info = self.env.step({
                'pursuers': p_act, 'evaders': e_act
            })
            done = term or trunc
            step += 1
            
            # Update trails
            for i, p in enumerate(self.env.pursuers):
                self.trails['pursuers'][i].append(p.position.copy())
            for i, e in enumerate(self.env.evaders):
                if not e.is_captured:
                    self.trails['evaders'][i].append(e.position.copy())
            
            # Render
            self.render(step, self.env.current_time)
            
            if save_video:
                self.fig.canvas.draw()
                frames.append(np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy())
            
            time.sleep(render_delay)
            self.radar_angle = (self.radar_angle + 0.2) % (2 * np.pi)
        
        # Summary
        captured = sum(1 for e in self.env.evaders if e.is_captured)
        escaped = sum(1 for e in self.env.evaders if e.is_at_goal)
        
        print(f"\nEpisode Complete!")
        print(f"Steps: {step}")
        print(f"Captured: {captured}")
        print(f"Escaped: {escaped}")
        
        if save_video and frames:
            self._save_video(frames, save_video)
        
        return {'steps': step, 'captures': captured, 'escapes': escaped}
    
    def _save_video(self, frames, path):
        """Save frames as video."""
        try:
            import imageio
            imageio.mimsave(path, frames, fps=20)
            print(f"Video saved: {path}")
        except ImportError:
            print("pip install imageio to save videos")
    
    def close(self):
        self.env.close()
        plt.close(self.fig)


def main():
    parser = argparse.ArgumentParser(description='Clean Multi-Agent Simulation')
    parser.add_argument('--pursuer-model', type=str, help='Pursuer model path')
    parser.add_argument('--evader-model', type=str, help='Evader model path')
    parser.add_argument('--speed', type=float, default=1.0, help='Speed multiplier')
    parser.add_argument('--fullscreen', action='store_true')
    parser.add_argument('--save-video', type=str, help='Save to video file')
    args = parser.parse_args()
    
    from src.mappo import model_config
    # Play the scenario the model was trained on (radar, radio, team sizes), if one is given
    config = (model_config(args.pursuer_model) or model_config(args.evader_model)
              or get_default_multi_config())
    
    vis = CleanVisualizer(config, args.pursuer_model, args.evader_model, args.fullscreen)
    
    try:
        vis.run_episode(render_delay=0.05/args.speed, save_video=args.save_video)
    except KeyboardInterrupt:
        print("\nStopped by user")
    finally:
        vis.close()


if __name__ == '__main__':
    main()
