"""
One Team's View of the Game, for Multi-Agent Training
=====================================================
MAPPO (src/mappo.py) trains one network that every agent of a team runs on its own
observation. This module turns MultiAgentPursuitEnv into what it trains on:

    TeamEnv          one game seen by one team (the other team plays its heuristic).
                     Each step returns, for every agent of the team:
                       obs     what the agent itself sees (28 numbers, 34 with the radio)
                       state   what the centralized critic sees: the agent's own observation
                               plus the true state of the whole game (global_state())
                       active  False for an evader that was captured earlier
                     and a per-agent reward, blended with the team mean.
    SerialGames      several TeamEnvs in this process
    ProcessGames     several TeamEnvs, one worker process each
    make_games()     picks one of the two

Only the critic reads `state`, and only during training, so a trained pursuer still acts
on what its own radar and radio give it.
"""

from __future__ import annotations

import multiprocessing as mp
from copy import deepcopy
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .multi_config import MultiAgentConfig
from .multi_environment import (
    MultiAgentPursuitEnv,
    PURSUER_NUM_MODES,
    PURSUER_NUM_NUDGE_BINS,
)

TEAMS = ("pursuers", "evaders")
PURSUER_ACTION_WIDTH = 2
EVADER_ACTION_WIDTH = 3


def action_width(team: str) -> int:
    return PURSUER_ACTION_WIDTH if team == "pursuers" else EVADER_ACTION_WIDTH


def per_agent_action_space(team: str, pursuer_decision_mode: str = "rl") -> spaces.Space:
    """The action ONE agent takes, matching what MultiAgentPursuitEnv.step() expects per row."""
    if team == "pursuers":
        if pursuer_decision_mode == "rl":
            return spaces.MultiDiscrete([PURSUER_NUM_MODES, PURSUER_NUM_NUDGE_BINS])
        # heuristic decision mode: [throttle, heading_nudge]
        return spaces.Box(low=np.array([0.0, -1.0], dtype=np.float32),
                          high=np.array([1.0, 1.0], dtype=np.float32), dtype=np.float32)
    if team == "evaders":
        # [throttle, heading_adj, scatter_signal]
        return spaces.Box(low=np.array([0.0, -1.0, 0.0], dtype=np.float32),
                          high=np.array([1.0, 1.0, 1.0], dtype=np.float32), dtype=np.float32)
    raise ValueError(f"team must be one of {TEAMS}, got {team!r}")


def blend_team_rewards(own: np.ndarray, team_weight: float) -> np.ndarray:
    """r_i = (1 - w) * own_i + w * mean(own). w=0: purely individual, w=1: pure team reward."""
    own = np.asarray(own, dtype=np.float32)
    if own.size == 0:
        return own
    return ((1.0 - team_weight) * own + team_weight * own.mean()).astype(np.float32)


# ---------------------------------------------------------------------------- global state

PURSUER_FEATURES = 6   # rel x, rel y, vx, vy, state, battery
EVADER_FEATURES = 6    # rel x, rel y, vx, vy, captured, reached goal
STATION_FEATURES = 4   # rel x, rel y, capture progress, active


def global_state_dim(env: MultiAgentPursuitEnv) -> int:
    """Length of global_state() for this game's team sizes (time + own position + entities)."""
    return (1 + 2 + PURSUER_FEATURES * env.num_pursuers + EVADER_FEATURES * env.num_evaders
            + STATION_FEATURES * env.station_cfg.num_stations)


def global_state(env: MultiAgentPursuitEnv, team: str) -> np.ndarray:
    """
    The true state of the game, centred on each agent of `team`: (n_agents, global_state_dim).

    Every pursuer, evader and station is listed in a fixed order with its position relative
    to the agent, so the critic can tell what matters to this agent in particular. Positions
    are divided by the arena radius and speeds by each side's top speed. This is everything
    a pursuer's radar may miss, which is what lets the critic judge its moves fairly.
    """
    R = env.arena_cfg.radius
    p_speed = env.pursuer_cfg.max_speed
    e_speed = env.evader_cfg.max_speed

    time_frac = env.step_count / max(1, env.arena_cfg.max_steps)
    p_pos = np.array([p.position for p in env.pursuers], dtype=np.float32).reshape(-1, 2)
    p_rest = np.array([[*(p.velocity / p_speed), p.state.value / 4.0,
                        p.battery / p.battery_capacity] for p in env.pursuers],
                      dtype=np.float32).reshape(-1, 4)
    e_pos = np.array([e.position for e in env.evaders], dtype=np.float32).reshape(-1, 2)
    e_rest = np.array([[*(e.velocity / e_speed), float(e.is_captured), float(e.is_at_goal)]
                       for e in env.evaders], dtype=np.float32).reshape(-1, 4)
    s_pos = np.array([s.position for s in env.stations], dtype=np.float32).reshape(-1, 2)
    s_rest = np.array([[s.capture_progress, float(s.is_active)] for s in env.stations],
                      dtype=np.float32).reshape(-1, 2)

    agents = env.pursuers if team == "pursuers" else env.evaders
    rows = []
    for agent in agents:
        me = np.asarray(agent.position, dtype=np.float32)
        rows.append(np.concatenate([
            [time_frac], me / R,
            np.concatenate([(p_pos - me) / R, p_rest], axis=1).ravel(),
            np.concatenate([(e_pos - me) / R, e_rest], axis=1).ravel(),
            np.concatenate([(s_pos - me) / R, s_rest], axis=1).ravel(),
        ]))
    return np.asarray(rows, dtype=np.float32).reshape(len(agents), global_state_dim(env))


# ---------------------------------------------------------------------------- one game

class TeamEnv:
    """
    One game, seen from one team. The other team plays its heuristic.

    reset() -> obs dict;  step(actions) -> (obs dict, rewards, terminated, truncated, info)
      obs dict: {"obs": (n, obs_dim), "state": (n, obs_dim + global_state_dim),
                 "active": (n,) bool}
      rewards:  (n,) per agent, blended with the team mean; 0 once an evader is out

    Captured evaders stay in their slot until the game ends, so the agent count is fixed:
    their observation is zeroed and `active` tells the trainer to ignore them.
    """

    def __init__(self, config: Optional[MultiAgentConfig] = None, team: str = "pursuers",
                 team_reward_weight: Optional[float] = None):
        if team not in TEAMS:
            raise ValueError(f"team must be one of {TEAMS}, got {team!r}")
        self.team = team
        self.other = "evaders" if team == "pursuers" else "pursuers"
        self.multi_env = MultiAgentPursuitEnv(
            config=config,
            train_pursuers=(team == "pursuers"),
            train_evaders=(team == "evaders"),
        )
        env = self.multi_env
        cfg = env.config
        self.team_reward_weight = (cfg.training.team_reward_weight
                                   if team_reward_weight is None else float(team_reward_weight))
        if team == "pursuers":
            self.n_agents = env.num_pursuers
            self.observation_space = env.pursuer_observation_space
        else:
            self.n_agents = env.num_evaders
            self.observation_space = env.evader_observation_space
        self.action_space = per_agent_action_space(team, env.pursuer_decision_mode)
        self.obs_dim = self.observation_space.shape[0]
        self.state_dim = self.obs_dim + global_state_dim(env)

    def spec(self) -> Dict:
        return dict(n_agents=self.n_agents, obs_dim=self.obs_dim, state_dim=self.state_dim,
                    action_space=self.action_space)

    def _active(self) -> np.ndarray:
        if self.team == "evaders":
            return np.array([not e.is_captured for e in self.multi_env.evaders], dtype=bool)
        return np.ones(self.n_agents, dtype=bool)

    def _team_obs(self, obs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        active = self._active()
        own = np.asarray(obs[self.team], dtype=np.float32).copy()
        own[~active] = 0.0
        state = np.concatenate([own, global_state(self.multi_env, self.team)], axis=1)
        state[~active] = 0.0
        return {"obs": own, "state": state, "active": active}

    def reset(self, seed: Optional[int] = None):
        obs, _ = self.multi_env.reset(seed=seed)
        return self._team_obs(obs)

    def step(self, actions):
        width = self.action_space.shape[0] if self.action_space.shape else 1
        actions = np.asarray(actions).reshape(self.n_agents, width)
        was_active = self._active()
        obs, rewards, terminated, truncated, info = self.multi_env.step({
            self.team: actions,
            self.other: None,
        })
        own = np.asarray(rewards[self.team], dtype=np.float32)
        shaped = blend_team_rewards(own, self.team_reward_weight)
        shaped[~was_active] = 0.0
        info = dict(info)
        info["team_reward"] = float(own.sum())
        if terminated or truncated:
            env = self.multi_env
            info["episode"] = {
                "team_reward": None,  # filled in by the game runner, which sums it over steps
                "length": env.step_count,
                "captured": int(sum(e.is_captured for e in env.evaders)),
                "num_evaders": env.num_evaders,
                "station_lost": bool(any(not s.is_active for s in env.stations)
                                     or any(e.is_at_goal for e in env.evaders)),
            }
        return self._team_obs(obs), shaped, bool(terminated), bool(truncated), info

    def close(self):
        self.multi_env.close()


# ---------------------------------------------------------------------------- many games

def _stack(dicts: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    return {k: np.stack([d[k] for d in dicts]) for k in dicts[0]}


class _AutoReset:
    """Wraps a TeamEnv: resets it when a game ends and tracks each game's team return."""

    def __init__(self, env: TeamEnv, seed: Optional[int]):
        self.env = env
        self.next_seed = seed
        self.team_return = 0.0

    def reset(self):
        seed, self.next_seed = self.next_seed, None  # only the first game is seeded
        self.team_return = 0.0
        return self.env.reset(seed=seed)

    def step(self, actions):
        obs, rew, term, trunc, info = self.env.step(actions)
        self.team_return += info["team_reward"]
        done = term or trunc
        if done:
            info["episode"]["team_reward"] = self.team_return
            obs = self.reset()
        return obs, rew, done, info


class SerialGames:
    """n games stepped one after another in this process."""

    def __init__(self, config: MultiAgentConfig, team: str, n_games: int,
                 seed: Optional[int] = None, team_reward_weight: Optional[float] = None):
        self.games = [_AutoReset(TeamEnv(deepcopy(config), team, team_reward_weight),
                                 None if seed is None else seed + i) for i in range(n_games)]
        self.n_games = n_games
        self.spec = self.games[0].env.spec()

    def reset(self) -> Dict[str, np.ndarray]:
        return _stack([g.reset() for g in self.games])

    def step(self, actions: np.ndarray):
        out = [g.step(a) for g, a in zip(self.games, actions)]
        obs, rew, done, infos = zip(*out)
        return _stack(list(obs)), np.stack(rew), np.array(done, dtype=bool), list(infos)

    def close(self):
        for g in self.games:
            g.env.close()


def _worker(remote, parent_remote, config, team, seed, team_reward_weight):
    parent_remote.close()
    import torch
    torch.set_num_threads(1)
    game = _AutoReset(TeamEnv(config, team, team_reward_weight), seed)
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                remote.send(game.step(data))
            elif cmd == "reset":
                remote.send(game.reset())
            elif cmd == "spec":
                remote.send(game.env.spec())
            elif cmd == "close":
                game.env.close()
                remote.close()
                break
    except (KeyboardInterrupt, EOFError):
        pass


class ProcessGames:
    """n games, one worker process each (same interface as SerialGames)."""

    def __init__(self, config: MultiAgentConfig, team: str, n_games: int,
                 seed: Optional[int] = None, team_reward_weight: Optional[float] = None):
        ctx = mp.get_context("forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn")
        self.n_games = n_games
        self.remotes, self.procs = [], []
        for i in range(n_games):
            remote, work_remote = ctx.Pipe()
            p = ctx.Process(target=_worker, daemon=True,
                            args=(work_remote, remote, deepcopy(config), team,
                                  None if seed is None else seed + i, team_reward_weight))
            p.start()
            work_remote.close()
            self.remotes.append(remote)
            self.procs.append(p)
        self.remotes[0].send(("spec", None))
        self.spec = self.remotes[0].recv()

    def reset(self) -> Dict[str, np.ndarray]:
        for r in self.remotes:
            r.send(("reset", None))
        return _stack([r.recv() for r in self.remotes])

    def step(self, actions: np.ndarray):
        for r, a in zip(self.remotes, actions):
            r.send(("step", a))
        obs, rew, done, infos = zip(*[r.recv() for r in self.remotes])
        return _stack(list(obs)), np.stack(rew), np.array(done, dtype=bool), list(infos)

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except (BrokenPipeError, EOFError):
                pass
        for p in self.procs:
            p.join(timeout=5)


def make_games(config: MultiAgentConfig, team: str = "pursuers", n_games: int = 1,
               seed: Optional[int] = None, team_reward_weight: Optional[float] = None,
               use_subprocess: Optional[bool] = None):
    """n_games parallel games of one team. Game i is seeded with seed + i (first game only)."""
    if use_subprocess is None:
        use_subprocess = n_games > 1
    cls = ProcessGames if use_subprocess else SerialGames
    return cls(config, team, n_games, seed=seed, team_reward_weight=team_reward_weight)
