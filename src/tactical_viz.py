"""
Tactical Renderer
=================
Shared arena drawing for live_simulation.py and simulate_multi.py.

Visuals only: reads pursuer/evader/station state and the per-step ``info``
dict, never writes back into the environment.

Style: a tactical operations display. Slate/graphite background, thin
precise linework, muted accents. One warm accent marks the active (chase)
state; one alert colour is reserved for captures, redirects and station loss.

What it shows
- Track symbols per pursuer state: guard (hollow circle), chase (circle with
  core dot and a heading leader), return (hollow diamond), recharge (dashed
  circle). A thin pulse ring + short tag after every state/target change.
- A thin arrowed link from each chasing pursuer to its claimed evader, a
  bracket track box on that evader, and the claimants listed beside it.
- Short, tapered, direction-showing trails coloured by the agent's state.
- Auto-framing camera fitted to the action (aspect-matched to the axes), with
  an inset minimap of the full arena and the current viewport.
- A stats overlay, an event log, and a single unified legend.
"""

import math
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib.colors as mcolors
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, Polygon, Rectangle, RegularPolygon

from src.multi_agents import EvaderRole, PursuerState


class VisualConfig:
    """Colour palette. Muted ops-display theme."""
    BG = '#1a1e24'            # figure
    BG_ARENA = '#222830'      # arena axes
    ARENA_FILL = '#222830'
    ARENA_EDGE = '#3d4655'
    GRID = '#2e3641'
    GRID_MAJOR = '#39424f'
    GRID_TEXT = '#6b7482'

    # Pursuer states: cool, desaturated; chase is the single warm accent
    PURSUER_GUARD = '#8ea9c1'
    PURSUER_CHASE = '#d9a441'
    PURSUER_RETURN = '#7f9c99'
    PURSUER_RECHARGE = '#8a929c'

    # Evaders: one brick hue, lightness variants per role
    EVADER_LEADER = '#d0776a'
    EVADER_FOLLOWER = '#b8776d'
    EVADER_DECOY = '#c98f66'
    EVADER_CAPTURED = '#5d646e'

    STATION_ACTIVE = '#9fb3c8'
    STATION_PATROL = '#55606e'

    # The only alert colour: captures, redirects, station attack / loss
    ALERT = '#e0563b'
    STATION_LOST = ALERT
    CAPTURE_FLASH = '#f0a58f'
    RETICLE = '#d9a441'

    HUD_BG = '#1a1e24d9'
    HUD_TEXT = '#c9d1d9'
    HUD_DIM = '#7d8590'


STATE_LABEL = {
    PursuerState.GUARDING: 'GUARD',
    PursuerState.INTERCEPTING: 'CHASE',
    PursuerState.RETURNING: 'RETURN',
    PursuerState.RECHARGING: 'RECHARGE',
}


def state_color(state: PursuerState, vcfg: VisualConfig) -> str:
    return {
        PursuerState.GUARDING: vcfg.PURSUER_GUARD,
        PursuerState.INTERCEPTING: vcfg.PURSUER_CHASE,
        PursuerState.RETURNING: vcfg.PURSUER_RETURN,
        PursuerState.RECHARGING: vcfg.PURSUER_RECHARGE,
    }.get(state, vcfg.PURSUER_GUARD)


def role_color(role: EvaderRole, vcfg: VisualConfig) -> str:
    return {
        EvaderRole.LEADER: vcfg.EVADER_LEADER,
        EvaderRole.FOLLOWER: vcfg.EVADER_FOLLOWER,
        EvaderRole.DECOY: vcfg.EVADER_DECOY,
    }.get(role, vcfg.EVADER_FOLLOWER)


def _fmt_time(seconds: float) -> str:
    m, s = divmod(max(0.0, seconds), 60.0)
    return f"{int(m):02d}:{s:04.1f}"


LW = 1.1          # standard line weight (points)
MONO = 'monospace'


# =============================================================================
# Helpers: trails, events, particles
# =============================================================================

class TrailTracker:
    """Per-agent position history with the colour the agent had at each point."""

    def __init__(self, count: int, maxlen: int = 25):
        self.points: List[deque] = [deque(maxlen=maxlen) for _ in range(count)]

    def record(self, index: int, position: np.ndarray, color: str):
        self.points[index].append((float(position[0]), float(position[1]), color))

    def clear(self):
        for d in self.points:
            d.clear()

    def draw(self, ax, index: int, max_width: float = 1.3, zorder: int = 8):
        pts = self.points[index]
        n = len(pts)
        if n < 2:
            return
        xy = np.array([(x, y) for x, y, _ in pts])
        segments = np.stack([xy[:-1], xy[1:]], axis=1)
        ramp = np.linspace(0.05, 0.7, n - 1)
        colors = [mcolors.to_rgba(pts[i + 1][2], alpha=float(ramp[i])) for i in range(n - 1)]
        widths = 0.3 + (max_width - 0.3) * ramp
        ax.add_collection(LineCollection(segments, colors=colors, linewidths=widths,
                                         capstyle='round', zorder=zorder))


class EventLog:
    """Timestamped, colour-coded event lines for the side panel."""

    def __init__(self, maxlen: int = 8):
        self.events: deque = deque(maxlen=maxlen)

    def add(self, t: float, text: str, color: str):
        self.events.append((t, text, color))

    def clear(self):
        self.events.clear()


class ParticleSystem:
    """Short-lived burst used for captures."""

    def __init__(self):
        self.particles: List[Dict] = []

    def emit_burst(self, position: np.ndarray, color: str, count: int = 12, rng=np.random):
        for i in range(count):
            angle = 2 * math.pi * i / count + rng.uniform(-0.2, 0.2)
            speed = rng.uniform(4, 10)
            self.particles.append({
                'pos': np.array(position, dtype=float),
                'vel': np.array([math.cos(angle), math.sin(angle)]) * speed,
                'color': color, 'life': 0.5, 'max': 0.5, 'size': rng.uniform(2.5, 5),
            })

    def update(self, dt: float):
        for p in self.particles:
            p['life'] -= dt
            p['pos'] = p['pos'] + p['vel'] * dt
            p['vel'] = p['vel'] * 0.88
        self.particles = [p for p in self.particles if p['life'] > 0]

    def draw(self, ax):
        for p in self.particles:
            alpha = 0.8 * p['life'] / p['max']
            ax.scatter(p['pos'][0], p['pos'][1], s=p['size'] ** 2 * 2, c=p['color'],
                       alpha=alpha, edgecolors='none', zorder=16)


class CommsOverlay:
    """
    Pursuer radio traffic (src/comms.py) for the arena: messages in flight as
    dashed lines, a ring on a pursuer when a report tells it about an evader its
    own radar is not showing, a grey dot where a report expired unread, and log
    lines. Reads the broker and info['comms']; changes nothing in the game.
    """

    TOPIC = "pursuers/threats"
    RING_FRAMES = 10
    DOT_FRAMES = 12
    LOG_EVERY_S = 2.0          # one log line per (receiver, evader) at most this often

    def __init__(self):
        self.rings: Dict[int, int] = {}                     # pursuer_id -> frames left
        self.dots: List[List] = []                          # [position, frames left]
        self._last_logged: Dict[Tuple[int, int], float] = {}

    def clear(self):
        self.rings.clear()
        self.dots.clear()
        self._last_logged.clear()

    def observe(self, env, events, log: "EventLog", vcfg: "VisualConfig"):
        t = env.current_time
        by_id = {p.pursuer_id: p for p in env.pursuers}
        for ev in events or []:
            if ev.topic != self.TOPIC or ev.receiver not in by_id:
                continue
            rx = by_id[ev.receiver]
            eid = ev.payload.get('evader_id') if isinstance(ev.payload, dict) else None
            if ev.kind == 'delivered':
                own = rx.radar_contacts.get(eid)
                if own is not None and own.time_detected >= t - 1e-6:
                    continue                                  # its own radar already shows it
                self.rings[rx.pursuer_id] = self.RING_FRAMES
                key = (rx.pursuer_id, eid)
                if t - self._last_logged.get(key, -1e9) >= self.LOG_EVERY_S:
                    self._last_logged[key] = t
                    log.add(t, f"P{ev.sender} -> P{rx.pursuer_id}  E{eid} "
                               f"({ev.deliver_at - ev.payload.get('seen_at', ev.deliver_at):.1f} s old)",
                            vcfg.PURSUER_GUARD)
            elif ev.kind == 'expired':
                self.dots.append([rx.position.copy(), self.DOT_FRAMES])

    def draw(self, ax, env, vcfg: "VisualConfig", body: float):
        t = env.current_time
        # In flight: one dashed line per sender -> receiver pair with a report still
        # delayed (receiver in range), fading as the newest one nears delivery
        by_id = {p.pursuer_id: p for p in env.pursuers}
        for p in env.pursuers:
            if p.radio is None:
                continue
            newest: Dict[int, float] = {}
            for m in p.radio.inbox.peek():
                if m.is_due(t) or m.sender_pos is None or m.sender not in by_id:
                    continue
                if np.linalg.norm(p.position - m.sender_pos) > p.comm_range:
                    continue
                span = max(m.deliver_at - m.sent_at, 1e-6)
                frac = float(np.clip((t - m.sent_at) / span, 0.0, 1.0))
                newest[m.sender] = min(newest.get(m.sender, 1.0), frac)
            for sid, frac in newest.items():
                src = by_id[sid].position
                ax.plot([src[0], p.position[0]], [src[1], p.position[1]],
                        color=vcfg.PURSUER_GUARD, linewidth=0.8, linestyle=(0, (3, 3)),
                        alpha=0.7 - 0.45 * frac, zorder=9)
        for pid, left in list(self.rings.items()):
            p = env.pursuers[pid]
            grow = 1.0 - left / self.RING_FRAMES
            ax.add_patch(Circle(tuple(p.position), body * (1.6 + 2.2 * grow), fill=False,
                                edgecolor=vcfg.PURSUER_GUARD, linewidth=0.9, alpha=0.8 * (1 - grow), zorder=12))
            self.rings[pid] = left - 1
            if left <= 1:
                del self.rings[pid]
        for d in self.dots:
            ax.add_patch(Circle(tuple(d[0]), body * 0.45, facecolor=vcfg.EVADER_CAPTURED,
                                edgecolor='none', alpha=0.9 * d[1] / self.DOT_FRAMES, zorder=12))
            d[1] -= 1
        self.dots = [d for d in self.dots if d[1] > 0]


# =============================================================================
# Renderer
# =============================================================================

class TacticalRenderer:
    """
    Draws one frame of the arena plus the side panels.

    Call ``observe(info)`` once after every ``env.step`` (it detects events and
    records trails), then ``draw_arena(ax)`` and the panel methods.
    """

    PULSE_FRAMES = 14
    TAG_FRAMES = 22
    CAM_MIN_HALF = 30.0       # metres: never zoom tighter than this half-height
    CAM_PAD = 1.12            # padding factor around the action bounding box
    CAM_MARGIN = 4.0          # metres added beyond the outermost ring / symbol
    CAM_SMOOTH = 0.12         # per-frame exponential smoothing of the camera

    def __init__(self, env, vcfg: Optional[VisualConfig] = None, trail_len: int = 25,
                 auto_frame: bool = True, comms_overlay: bool = False):
        self.env = env
        self.comms = CommsOverlay()
        self.comms_overlay = False
        self.set_comms_overlay(comms_overlay)
        self.vcfg = vcfg or VisualConfig()
        self.R = float(env.arena_cfg.radius)
        self.body = max(1.0, self.R * 0.016)           # track symbol radius in metres
        self.auto_frame = auto_frame
        self.trails_p = TrailTracker(env.num_pursuers, trail_len)
        self.trails_e = TrailTracker(env.num_evaders, trail_len)
        self.log = EventLog()
        self.particles = ParticleSystem()
        self.captures = 0
        self.redirects_total = 0
        self.frame = 0
        self._pulse: Dict[int, int] = {}                # pursuer_id -> frames left
        self._tag: Dict[int, Tuple[str, int]] = {}      # pursuer_id -> (text, frames left)
        self._capture_marks: List[Tuple[np.ndarray, int]] = []
        self._cam: Optional[np.ndarray] = None          # [cx, cy, half_height]
        self.reset_episode()

    # ---------------------------------------------------------------- state
    def set_comms_overlay(self, on: bool):
        """Show radio traffic. Turns on event recording in the environment's broker."""
        self.comms_overlay = bool(on)
        bus = getattr(self.env, 'bus', None)
        if bus is not None and on:
            bus.record_events = True
        if not on:
            self.comms.clear()

    def reset_episode(self):
        env = self.env
        self.comms.clear()
        self.trails_p.clear()
        self.trails_e.clear()
        self.particles.particles.clear()
        self.captures = 0
        self.redirects_total = 0
        self.frame = 0
        self._pulse.clear()
        self._tag.clear()
        self._capture_marks.clear()
        self._cam = None
        self._prev_state = {p.pursuer_id: p.state for p in env.pursuers}
        self._prev_target = {p.pursuer_id: p.target_evader_id for p in env.pursuers}
        self._target_held = {p.pursuer_id: 0 for p in env.pursuers}   # steps on current target
        self._state_held = {p.pursuer_id: 0 for p in env.pursuers}    # steps in current state
        self._prev_captured = {e.evader_id for e in env.evaders if e.is_captured}
        self._station_half = {s.station_id: False for s in env.stations}
        self._station_lost = {s.station_id: not s.is_active for s in env.stations}

    def observe(self, info: Optional[dict] = None):
        """Detect events after an env step and record trail points."""
        env, vcfg = self.env, self.vcfg
        t = env.current_time
        info = info or {}
        redirects = int(info.get('pursuer_redirects', 0))
        self.redirects_total += redirects
        hold = int(0.5 / env.arena_cfg.dt)
        if self.comms_overlay:
            self.comms.observe(env, info.get('comms'), self.log, vcfg)

        for p in env.pursuers:
            pid = p.pursuer_id
            color = state_color(p.state, vcfg)
            self.trails_p.record(pid, p.position, color)

            prev_s, prev_t = self._prev_state[pid], self._prev_target[pid]
            chasing = p.state == PursuerState.INTERCEPTING and p.target_evader_id is not None
            if p.state != prev_s:
                label = STATE_LABEL.get(p.state, p.state.name)
                target = f" E{p.target_evader_id}" if chasing else ""
                self._pulse[pid] = self.PULSE_FRAMES
                self._tag[pid] = (f"→ {label}{target}", self.TAG_FRAMES)
                # Log only if the previous mode was held >= 0.5 s (RL policies can flicker per step);
                # the pulse and tag above still show every change on the arena.
                if self._state_held[pid] >= hold:
                    self.log.add(t, f"P{pid} → {label}{target}", color)
            elif chasing and p.target_evader_id != prev_t:
                why = "redirected" if redirects > 0 else "retargets"
                self._pulse[pid] = self.PULSE_FRAMES
                self._tag[pid] = (f"→ E{p.target_evader_id}", self.TAG_FRAMES)
                # Log only deliberate switches: previous target held >= 0.5 s.
                if redirects > 0 or self._target_held[pid] >= hold:
                    self.log.add(t, f"P{pid} {why} → E{p.target_evader_id}",
                                 vcfg.ALERT if redirects > 0 else color)
            self._target_held[pid] = self._target_held[pid] + 1 if p.target_evader_id == prev_t else 0
            self._state_held[pid] = self._state_held[pid] + 1 if p.state == prev_s else 0
            self._prev_state[pid], self._prev_target[pid] = p.state, p.target_evader_id

        for e in env.evaders:
            if e.is_captured:
                pts = self.trails_e.points[e.evader_id]
                for _ in range(3):
                    if pts:
                        pts.popleft()
                if e.evader_id not in self._prev_captured:
                    self._prev_captured.add(e.evader_id)
                    self.captures += 1
                    self.particles.emit_burst(e.position, vcfg.CAPTURE_FLASH)
                    self._capture_marks.append((e.position.copy(), 60))
                    by = [p.pursuer_id for p in env.pursuers if p.target_evader_id == e.evader_id]
                    by_txt = f" by P{by[0]}" if by else ""
                    self.log.add(t, f"CAPTURE E{e.evader_id}{by_txt}", vcfg.ALERT)
            else:
                self.trails_e.record(e.evader_id, e.position, role_color(e.role, vcfg))

        for s in env.stations:
            sid = s.station_id
            if s.is_active and s.capture_progress >= 0.5 and not self._station_half[sid]:
                self._station_half[sid] = True
                self.log.add(t, f"S{sid} under attack — {s.capture_progress * 100:.0f}%", vcfg.ALERT)
            if s.capture_progress < 0.5:
                self._station_half[sid] = False
            if not s.is_active and not self._station_lost[sid]:
                self._station_lost[sid] = True
                self.log.add(t, f"S{sid} LOST", vcfg.ALERT)

    # ---------------------------------------------------------------- camera
    @staticmethod
    def _axes_aspect(ax) -> float:
        """Display aspect (width / height) of the axes box."""
        bbox = ax.get_position()
        w_in, h_in = ax.figure.get_size_inches()
        return max(1e-3, (bbox.width * w_in) / (bbox.height * h_in))

    def _update_camera(self, ax) -> Tuple[float, float, float, float]:
        env, R = self.env, self.R
        aspect = self._axes_aspect(ax)
        if not self.auto_frame:
            hy = R * 1.04
            hx = hy * aspect
            self.body = max(0.5, hy * 0.021)
            return -hx, hx, -hy, hy

        # Stations count with their patrol ring so rings and capture arcs are never cut off
        ring = max(env.pursuer_cfg.guard_patrol_radius, max(s.radius for s in env.stations) + 3.0)
        pts = [s.position + d for s in env.stations for d in ((ring, ring), (-ring, -ring))] \
            + [p.position for p in env.pursuers] \
            + [e.position for e in env.evaders if not e.is_captured]
        pts = np.asarray(pts, dtype=float)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        center = (lo + hi) / 2.0
        half = (hi - lo) / 2.0 * self.CAM_PAD + self.CAM_MARGIN
        hy = max(half[1], half[0] / aspect, self.CAM_MIN_HALF)
        hy = min(hy, R * 1.04)
        target = np.array([center[0], center[1], hy])

        if self._cam is None:
            self._cam = target
        else:
            self._cam = self._cam + (target - self._cam) * self.CAM_SMOOTH
        cx, cy, hy = self._cam
        hx = hy * aspect
        self.body = max(0.5, hy * 0.021)   # symbol size tracks the zoom: constant on-screen size
        return cx - hx, cx + hx, cy - hy, cy + hy

    # ---------------------------------------------------------------- arena
    def draw_arena(self, ax):
        env, vcfg, R = self.env, self.vcfg, self.R
        self.frame += 1
        ax.clear()
        ax.set_facecolor(vcfg.BG_ARENA)
        ax.axis('off')
        x0, x1, y0, y1 = self._update_camera(ax)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect('auto')   # limits already match the axes aspect, so circles stay round

        ax.add_patch(Circle((0, 0), R, facecolor=vcfg.ARENA_FILL, edgecolor=vcfg.ARENA_EDGE,
                            linewidth=LW, zorder=1))
        self._draw_grid(ax)
        for s in env.stations:
            self._draw_station(ax, s)

        for i in range(env.num_pursuers):
            self.trails_p.draw(ax, i, zorder=8)
        for i in range(env.num_evaders):
            self.trails_e.draw(ax, i, zorder=8)

        if self.comms_overlay:
            self.comms.draw(ax, env, vcfg, self.body)
        claims = self._draw_target_links(ax)
        for e in env.evaders:
            self._draw_evader(ax, e, claims.get(e.evader_id, []))
        for p in env.pursuers:
            self._draw_pursuer(ax, p)

        self._draw_capture_marks(ax)
        self.particles.update(env.arena_cfg.dt)
        self.particles.draw(ax)
        self._draw_stats_overlay(ax)
        self._draw_minimap(ax, (x0, x1, y0, y1))

    def _draw_grid(self, ax):
        vcfg, R = self.vcfg, self.R
        step = 20.0 if R >= 60 else 10.0
        for r in np.arange(step, R, step):
            ax.add_patch(Circle((0, 0), r, fill=False, color=vcfg.GRID, linewidth=0.5,
                                linestyle=(0, (1, 3)), zorder=2))
            ax.text(r * 0.707, r * 0.707, f'{r:.0f} m', fontsize=6, family=MONO, color=vcfg.GRID_TEXT,
                    ha='center', va='center', zorder=2, clip_on=True)
        ax.plot([-R, R], [0, 0], color=vcfg.GRID_MAJOR, linewidth=0.5, zorder=2)
        ax.plot([0, 0], [-R, R], color=vcfg.GRID_MAJOR, linewidth=0.5, zorder=2)

    def _draw_station(self, ax, station):
        env, vcfg = self.env, self.vcfg
        pos = station.position
        color = vcfg.STATION_ACTIVE if station.is_active else vcfg.STATION_LOST
        ax.add_patch(Circle(pos, env.pursuer_cfg.radar_range, fill=False, color=color,
                            linewidth=0.5, linestyle=(0, (1, 3)), alpha=0.5, zorder=3))
        ax.add_patch(Circle(pos, env.pursuer_cfg.guard_patrol_radius, fill=False,
                            color=vcfg.STATION_PATROL, linewidth=0.8, linestyle=(0, (4, 3)), zorder=3))
        ax.add_patch(Circle(pos, station.radius, fill=False, edgecolor=color, linewidth=1.3, zorder=5))
        ax.add_patch(Circle(pos, station.radius * 0.22, facecolor=color, edgecolor='none', zorder=5))
        ax.text(pos[0] + station.radius + 1.2, pos[1], f'S{station.station_id}', fontsize=8, family=MONO,
                color=color, ha='left', va='center', zorder=6, clip_on=True)
        if station.is_active and station.capture_progress > 0:
            theta = np.linspace(0, 2 * math.pi * station.capture_progress, 60)
            r = station.radius + 1.4
            ax.plot(pos[0] + r * np.cos(theta), pos[1] + r * np.sin(theta),
                    color=vcfg.ALERT, linewidth=2.0, zorder=7, solid_capstyle='butt')
            ax.text(pos[0], pos[1] + station.radius + 3.0, f'{station.capture_progress * 100:.0f}%',
                    fontsize=7.5, family=MONO, color=vcfg.ALERT, ha='center', zorder=7, clip_on=True)
        elif not station.is_active:
            ax.text(pos[0], pos[1] + station.radius + 3.0, 'LOST', fontsize=7.5, family=MONO,
                    color=vcfg.ALERT, ha='center', zorder=7, clip_on=True)

    # ---------------------------------------------------------------- symbols
    def _oriented_polygon(self, local_pts: Sequence[Tuple[float, float]], pos, heading, scale: float) -> np.ndarray:
        ang = math.atan2(heading[1], heading[0])
        c, s = math.cos(ang), math.sin(ang)
        pts = np.array(local_pts) * scale
        rot = np.array([[c, -s], [s, c]])
        return pts @ rot.T + np.asarray(pos)

    def _symbol(self, ax, kind: str, pos, b: float, color: str, heading=(1.0, 0.0), zorder: int = 13):
        """Thin-line track symbol. Shared by the arena and the legend."""
        pos = np.asarray(pos, dtype=float)
        hd = np.asarray(heading, dtype=float)
        if kind == 'guard':
            ax.add_patch(Circle(pos, b, fill=False, edgecolor=color, linewidth=LW, zorder=zorder))
            tip = pos + hd * b * 1.9
            ax.plot([pos[0] + hd[0] * b, tip[0]], [pos[1] + hd[1] * b, tip[1]], color=color, linewidth=LW, zorder=zorder)
        elif kind == 'chase':
            ax.add_patch(Circle(pos, b, fill=False, edgecolor=color, linewidth=LW, zorder=zorder))
            ax.add_patch(Circle(pos, b * 0.36, facecolor=color, edgecolor='none', zorder=zorder))
            tip = pos + hd * b * 2.6
            ax.plot([pos[0] + hd[0] * b, tip[0]], [pos[1] + hd[1] * b, tip[1]], color=color, linewidth=LW, zorder=zorder)
        elif kind == 'return':
            ax.add_patch(RegularPolygon(pos, numVertices=4, radius=b * 1.2, orientation=0.0,
                                        fill=False, edgecolor=color, linewidth=LW, zorder=zorder))
            tip = pos + hd * b * 2.1
            ax.plot([pos[0] + hd[0] * b * 1.2, tip[0]], [pos[1] + hd[1] * b * 1.2, tip[1]], color=color, linewidth=LW, zorder=zorder)
        elif kind == 'recharge':
            ax.add_patch(Circle(pos, b, fill=False, edgecolor=color, linewidth=LW,
                                linestyle=(0, (2, 1.5)), zorder=zorder))
        elif kind in ('leader', 'follower', 'decoy'):
            pts = self._oriented_polygon([(1.4, 0.0), (-1.0, 0.9), (-1.0, -0.9)], pos, hd, b)
            ax.add_patch(Polygon(pts, closed=True, fill=(kind == 'leader'), facecolor=color, edgecolor=color,
                                 linewidth=LW, linestyle=(0, (2, 1.5)) if kind == 'decoy' else 'solid',
                                 zorder=zorder))
        elif kind == 'captured':
            ax.plot([pos[0] - b, pos[0] + b], [pos[1] - b, pos[1] + b], color=color, linewidth=LW, zorder=zorder)
            ax.plot([pos[0] - b, pos[0] + b], [pos[1] + b, pos[1] - b], color=color, linewidth=LW, zorder=zorder)
        elif kind == 'trackbox':
            r, L = b * 2.2, b * 0.9
            for sx in (-1, 1):
                for sy in (-1, 1):
                    cx, cy = pos[0] + sx * r, pos[1] + sy * r
                    ax.plot([cx, cx - sx * L], [cy, cy], color=color, linewidth=0.9, zorder=zorder)
                    ax.plot([cx, cx], [cy, cy - sy * L], color=color, linewidth=0.9, zorder=zorder)
        elif kind == 'radio':
            ax.plot([pos[0] - hd[0] * b * 3, pos[0] + hd[0] * b * 3], [pos[1] - hd[1] * b * 3, pos[1] + hd[1] * b * 3],
                    color=color, linewidth=0.8, linestyle=(0, (3, 3)), zorder=zorder)
        elif kind == 'link':
            ax.add_patch(FancyArrowPatch(tuple(pos - hd * b * 3), tuple(pos + hd * b * 3), arrowstyle='-|>',
                                         mutation_scale=9, color=color, linewidth=0.9, zorder=zorder))

    def _draw_target_links(self, ax) -> Dict[int, List[int]]:
        """Thin arrowed links pursuer -> claimed evader. Returns evader_id -> [pursuer ids]."""
        env, vcfg = self.env, self.vcfg
        evaders = {e.evader_id: e for e in env.evaders}
        claims: Dict[int, List[int]] = {}
        for p in env.pursuers:
            if p.state != PursuerState.INTERCEPTING or p.target_evader_id is None:
                continue
            e = evaders.get(p.target_evader_id)
            if e is None or e.is_captured:
                continue
            claims.setdefault(e.evader_id, []).append(p.pursuer_id)
            ax.add_patch(FancyArrowPatch(
                tuple(p.position), tuple(e.position), arrowstyle='-|>', mutation_scale=9,
                color=state_color(p.state, vcfg), linewidth=0.9, alpha=0.75, zorder=10,
                shrinkA=self.body * 3.5, shrinkB=self.body * 4.2))
        return claims

    def _draw_pursuer(self, ax, p):
        vcfg, b = self.vcfg, self.body
        pos, hd = p.position, p.heading
        color = state_color(p.state, vcfg)
        pid = p.pursuer_id
        kind = {PursuerState.INTERCEPTING: 'chase', PursuerState.RETURNING: 'return',
                PursuerState.RECHARGING: 'recharge'}.get(p.state, 'guard')
        self._symbol(ax, kind, pos, b, color, hd)

        # Label (plain text, no box)
        ax.text(pos[0] + b * 1.5, pos[1] + b * 1.2, f'P{pid}', fontsize=7, family=MONO,
                color=color, ha='left', va='bottom', zorder=15, clip_on=True)

        # Thin battery bar under the symbol
        frac = float(np.clip(p.battery / p.battery_capacity, 0, 1))
        bw, bh = b * 2.6, b * 0.22
        bx, by = pos[0] - bw / 2, pos[1] - b * 1.9
        ax.add_patch(Rectangle((bx, by), bw, bh, facecolor=vcfg.ARENA_EDGE, edgecolor='none', zorder=14))
        ax.add_patch(Rectangle((bx, by), bw * frac, bh, facecolor=vcfg.ALERT if frac < 0.2 else vcfg.HUD_DIM,
                               edgecolor='none', zorder=14))

        # Mode-change pulse + tag
        left = self._pulse.get(pid, 0)
        if left > 0:
            k = 1.0 - left / self.PULSE_FRAMES
            ax.add_patch(Circle(pos, b * (1.6 + 4.5 * k), fill=False, edgecolor=color,
                                linewidth=0.9, alpha=0.8 * (1 - k), zorder=12))
            self._pulse[pid] = left - 1
        tag = self._tag.get(pid)
        if tag:
            text, tleft = tag
            alpha = min(1.0, tleft / 6.0)
            ax.text(pos[0], pos[1] - b * 2.6, text, fontsize=7, family=MONO, color=color,
                    ha='center', va='top', alpha=alpha, zorder=15,
                    bbox=dict(boxstyle='square,pad=0.15', facecolor=vcfg.HUD_BG, edgecolor='none', alpha=alpha), clip_on=True)
            if tleft > 1:
                self._tag[pid] = (text, tleft - 1)
            else:
                del self._tag[pid]

    def _draw_evader(self, ax, e, claimants: List[int]):
        vcfg, b = self.vcfg, self.body
        if e.is_captured:
            return
        pos, hd = e.position, e.heading
        color = role_color(e.role, vcfg)
        kind = {EvaderRole.LEADER: 'leader', EvaderRole.DECOY: 'decoy'}.get(e.role, 'follower')
        self._symbol(ax, kind, pos, b, color, hd)
        ax.text(pos[0] - b * 2.6, pos[1] - b * 2.6, f'E{e.evader_id}', fontsize=7, family=MONO,
                color=color, ha='right', va='top', zorder=15, clip_on=True)
        if claimants:
            self._symbol(ax, 'trackbox', pos, b, vcfg.RETICLE, zorder=11)
            r = b * 2.2
            ax.text(pos[0] + r, pos[1] + r + b * 0.3, ' '.join(f'P{i}' for i in sorted(claimants)),
                    fontsize=6.5, family=MONO, color=vcfg.RETICLE, ha='right', va='bottom', zorder=15)

    def _draw_capture_marks(self, ax):
        vcfg, b = self.vcfg, self.body
        keep = []
        for pos, left in self._capture_marks:
            alpha = min(1.0, left / 20.0)
            ax.plot([pos[0] - b, pos[0] + b], [pos[1] - b, pos[1] + b], color=vcfg.EVADER_CAPTURED,
                    linewidth=LW, alpha=alpha, zorder=9)
            ax.plot([pos[0] - b, pos[0] + b], [pos[1] + b, pos[1] - b], color=vcfg.EVADER_CAPTURED,
                    linewidth=LW, alpha=alpha, zorder=9)
            if left > 1:
                keep.append((pos, left - 1))
        self._capture_marks = keep

    # ---------------------------------------------------------------- panels
    def _draw_stats_overlay(self, ax):
        env, vcfg = self.env, self.vcfg
        n_ev = env.num_evaders
        secure = sum(1 for s in env.stations if s.is_active)
        lines = [
            (f"T {_fmt_time(env.current_time)}", vcfg.HUD_TEXT),
            (f"CAPTURES {self.captures} / {n_ev}", vcfg.HUD_TEXT),
            (f"STATIONS {secure} / {len(env.stations)} secure",
             vcfg.ALERT if secure < len(env.stations) else vcfg.HUD_TEXT),
        ]
        if self.redirects_total:
            lines.append((f"REDIRECTS {self.redirects_total}", vcfg.HUD_DIM))
        bus = getattr(env, 'bus', None)
        if self.comms_overlay and bus is not None:
            st = bus.stats_for(CommsOverlay.TOPIC)
            lines.append((f"RADIO sent {st['sent']} read {st['delivered']}", vcfg.HUD_DIM))
            lines.append((f"      expired {st['expired']} lost {st['lost']}", vcfg.HUD_DIM))
        lines.append(("", vcfg.HUD_TEXT))
        full, empty = '▉', '░'
        for p in env.pursuers:
            label = STATE_LABEL.get(p.state, p.state.name)
            tgt = f"→ E{p.target_evader_id}" if (p.state == PursuerState.INTERCEPTING
                                                      and p.target_evader_id is not None) else ""
            batt = int(round(p.battery / p.battery_capacity * 5))
            lines.append((f"P{p.pursuer_id} ● {label:<8} {tgt:<5} {full * batt}{empty * (5 - batt)}",
                          state_color(p.state, vcfg)))
        y0, dy = 0.985, 0.03
        ax.add_patch(Rectangle((0.008, y0 - dy * len(lines) - 0.012), 0.30, dy * len(lines) + 0.022,
                               transform=ax.transAxes, facecolor=vcfg.HUD_BG, edgecolor=vcfg.ARENA_EDGE,
                               linewidth=0.8, zorder=20))
        for i, (text, color) in enumerate(lines):
            ax.text(0.018, y0 - dy * i, text, transform=ax.transAxes, fontsize=8.5, family=MONO,
                    color=color, ha='left', va='top', zorder=21)

    def _draw_minimap(self, ax, view: Tuple[float, float, float, float]):
        """Inset: full arena, agents and the current viewport, in axes-fraction coordinates."""
        env, vcfg, R = self.env, self.vcfg, self.R
        aspect = self._axes_aspect(ax)
        w = 0.17
        h = w * aspect                      # square on screen
        mx, my = 0.012, 0.015               # lower-left corner
        cx, cy = mx + w / 2, my + h / 2
        sx, sy = (w * 0.44) / R, (h * 0.44) / R

        def f(pt):
            return cx + pt[0] * sx, cy + pt[1] * sy

        T = ax.transAxes
        ax.add_patch(Rectangle((mx, my), w, h, transform=T, facecolor=vcfg.HUD_BG,
                               edgecolor=vcfg.ARENA_EDGE, linewidth=0.8, zorder=22))
        ax.add_patch(Ellipse((cx, cy), 2 * R * sx, 2 * R * sy, transform=T, fill=False,
                             edgecolor=vcfg.GRID_MAJOR, linewidth=0.7, zorder=23))
        for s in env.stations:
            x, y = f(s.position)
            ax.add_patch(Rectangle((x - 0.006, y - 0.006 * aspect), 0.012, 0.012 * aspect, transform=T,
                                   facecolor=vcfg.STATION_ACTIVE if s.is_active else vcfg.ALERT,
                                   edgecolor='none', zorder=24))
        for p in env.pursuers:
            x, y = f(p.position)
            ax.add_patch(Ellipse((x, y), 0.008, 0.008 * aspect, transform=T,
                                 facecolor=state_color(p.state, vcfg), edgecolor='none', zorder=25))
        for e in env.evaders:
            if e.is_captured:
                continue
            x, y = f(e.position)
            ax.add_patch(Ellipse((x, y), 0.008, 0.008 * aspect, transform=T,
                                 facecolor=role_color(e.role, vcfg), edgecolor='none', zorder=25))
        x0, x1, y0, y1 = view
        vx0, vy0 = f((x0, y0))
        vx1, vy1 = f((x1, y1))
        # clip the viewport rectangle to the minimap box
        vx0, vx1 = max(vx0, mx), min(vx1, mx + w)
        vy0, vy1 = max(vy0, my), min(vy1, my + h)
        ax.add_patch(Rectangle((vx0, vy0), vx1 - vx0, vy1 - vy0, transform=T, fill=False,
                               edgecolor=vcfg.HUD_TEXT, linewidth=0.7, zorder=26))

    def draw_event_log(self, ax, title: str = "EVENTS"):
        vcfg = self.vcfg
        ax.clear()
        ax.axis('off')
        ax.text(0.02, 0.97, title, transform=ax.transAxes, fontsize=9, family=MONO,
                color=vcfg.HUD_DIM, ha='left', va='top')
        ax.plot([0.02, 0.98], [0.935, 0.935], transform=ax.transAxes, color=vcfg.ARENA_EDGE, linewidth=0.8)
        events = list(self.log.events)
        for i, (t, text, color) in enumerate(reversed(events)):
            alpha = 1.0 if i == 0 else max(0.35, 1.0 - 0.09 * i)
            ax.text(0.02, 0.89 - i * 0.075, f"{_fmt_time(t)}  {text}", transform=ax.transAxes,
                    fontsize=8, family=MONO, color=color, alpha=alpha, ha='left', va='top')
        if not events:
            ax.text(0.02, 0.89, "no events yet", transform=ax.transAxes, fontsize=8,
                    family=MONO, color=vcfg.HUD_DIM, ha='left', va='top')

    def draw_legend(self, ax, title: str = "LEGEND"):
        """Single unified legend, drawn with the same symbol routines as the arena."""
        vcfg = self.vcfg
        ax.clear()
        ax.axis('off')
        aspect = self._axes_aspect(ax)
        H = 10.0
        W = H * aspect
        ax.set_xlim(0, W)
        ax.set_ylim(0, H)
        ax.set_aspect('auto')
        ax.text(0.2, H - 0.3, title, fontsize=9, family=MONO, color=vcfg.HUD_DIM, ha='left', va='top', clip_on=True)
        ax.plot([0.2, W - 0.2], [H - 1.0, H - 1.0], color=vcfg.ARENA_EDGE, linewidth=0.8)

        items = [
            ('guard', vcfg.PURSUER_GUARD, 'guard'), ('chase', vcfg.PURSUER_CHASE, 'chase'),
            ('return', vcfg.PURSUER_RETURN, 'return'), ('recharge', vcfg.PURSUER_RECHARGE, 'recharge'),
            ('leader', vcfg.EVADER_LEADER, 'evader leader'), ('follower', vcfg.EVADER_FOLLOWER, 'evader follower'),
            ('decoy', vcfg.EVADER_DECOY, 'evader decoy'), ('captured', vcfg.EVADER_CAPTURED, 'captured'),
            ('link', vcfg.PURSUER_CHASE, 'claimed target'), ('trackbox', vcfg.RETICLE, 'claimed evader'),
        ]
        if self.comms_overlay:
            items.append(('radio', vcfg.PURSUER_GUARD, 'radio message'))
        cols = 2
        rows = math.ceil(len(items) / cols)
        top, dy = H - 1.7, (H - 2.2) / rows
        colw = (W - 0.4) / cols
        b = 0.24
        for i, (kind, color, label) in enumerate(items):
            r, c = i % rows, i // rows
            x = 0.7 + c * colw
            y = top - r * dy
            # symbols were designed for equal-aspect data; compensate x for this axes' scale
            self._symbol(ax, kind, (x, y), b, color, heading=(1.0, 0.0), zorder=5)
            ax.text(x + b * 4.2, y, label, fontsize=8, family=MONO, color=vcfg.HUD_TEXT, ha='left', va='center', clip_on=True)
