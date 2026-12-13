"""
Shared-Policy (Parameter-Sharing) Training
==========================================
Train ONE policy network that every agent of a team runs on its own observation.

The default wrappers (PursuerTrainingEnv / EvaderTrainingEnv) give a single network the
whole team: all observations glued into one vector in, every agent's action out, and one
summed reward. Here each agent is its own row instead:

    pursuer i's 28 numbers -> shared network -> [mode, nudge_bin] for pursuer i

Stable-Baselines3 only trains "one agent", so each agent of each game is presented to it
as a separate environment. With 8 games and 4 pursuers, PPO sees a VecEnv of 32
environments. One real game step advances all 4 of that game's agents together, and they
reset together when the game ends.

Layers:
    TeamEnv              one game, one team: obs (n_agents, dim), action (n_agents, k),
                         reward (n_agents,) per-agent, blended with the team mean
    SerialTeamVecEnv     several TeamEnvs in this process (SubprocVecEnv runs them in
                         worker processes instead; it stacks array rewards as-is)
    SharedAgentVecEnv    flattens (games, agents, ...) into (games * agents, ...)

Use make_shared_vec_env() to build the stack, and predict_team_actions() to run a trained
model (shared or team-level) inside a simulator.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Optional, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import SubprocVecEnv, VecEnv, VecEnvWrapper, VecMonitor

from .multi_config import MultiAgentConfig
from .multi_environment import (
    MultiAgentPursuitEnv,
    PURSUER_NUM_MODES,
    PURSUER_NUM_NUDGE_BINS,
)

TEAMS = ("pursuers", "evaders")
EVADER_ACTION_DIM = 3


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


class TeamEnv(gym.Env):
    """
    One game, seen from one team. The other team plays its heuristic.

    observation: (n_agents, obs_dim)   each row is that agent's own observation
    action:      (n_agents, ...)       each row is that agent's action
    reward:      (n_agents,) float32   per-agent reward, blended with the team mean

    Captured evaders stay in their slot until the game ends (VecEnvs need a fixed agent
    count): their observation is zeroed, their reward is 0 after the capture step, and the
    environment already ignores their actions.
    """

    metadata = {"render_modes": []}

    def __init__(self, config: Optional[MultiAgentConfig] = None, team: str = "pursuers",
                 team_reward_weight: Optional[float] = None):
        super().__init__()
        if team not in TEAMS:
            raise ValueError(f"team must be one of {TEAMS}, got {team!r}")
        self.team = team
        self.other = "evaders" if team == "pursuers" else "pursuers"
        self.multi_env = MultiAgentPursuitEnv(
            config=config,
            train_pursuers=(team == "pursuers"),
            train_evaders=(team == "evaders"),
        )
        cfg = self.multi_env.config
        self.team_reward_weight = (cfg.training.shared_team_reward_weight
                                   if team_reward_weight is None else float(team_reward_weight))

        if team == "pursuers":
            self.n_agents = self.multi_env.num_pursuers
            self.agent_observation_space = self.multi_env.pursuer_observation_space
        else:
            self.n_agents = self.multi_env.num_evaders
            self.agent_observation_space = self.multi_env.evader_observation_space
        self.agent_action_space = per_agent_action_space(team, self.multi_env.pursuer_decision_mode)

        obs_dim = self.agent_observation_space.shape[0]
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf,
                                            shape=(self.n_agents, obs_dim), dtype=np.float32)
        # Not used by SB3 (SharedAgentVecEnv exposes the per-agent space); kept for completeness.
        self.action_space = self.agent_action_space

    # ------------------------------------------------------------------ helpers
    def _inactive_mask(self) -> np.ndarray:
        if self.team == "evaders":
            return np.array([e.is_captured for e in self.multi_env.evaders], dtype=bool)
        return np.zeros(self.n_agents, dtype=bool)

    def _team_obs(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        team_obs = np.asarray(obs[self.team], dtype=np.float32).copy()
        team_obs[self._inactive_mask()] = 0.0
        return team_obs

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = self.multi_env.reset(seed=seed, options=options)
        return self._team_obs(obs), info

    def step(self, action):
        width = self.agent_action_space.shape[0] if self.agent_action_space.shape else 1
        actions = np.asarray(action).reshape(self.n_agents, width)
        was_inactive = self._inactive_mask()

        obs, rewards, terminated, truncated, info = self.multi_env.step({
            self.team: actions,
            self.other: None,
        })

        own = np.asarray(rewards[self.team], dtype=np.float32)
        team_reward = float(own.sum())
        shaped = blend_team_rewards(own, self.team_reward_weight)
        shaped[was_inactive] = 0.0  # out of the game before this step: nothing to learn from

        info = dict(info)
        info["team_reward"] = team_reward
        return self._team_obs(obs), shaped, terminated, truncated, info

    def close(self):
        self.multi_env.close()


class SerialTeamVecEnv(VecEnv):
    """
    Runs several TeamEnvs in this process, with SubprocVecEnv's auto-reset semantics.

    SB3's DummyVecEnv stores rewards in a float buffer of shape (num_envs,), which cannot
    hold a TeamEnv's per-agent reward array, hence this small replacement.
    """

    def __init__(self, env_fns: Sequence):
        self.envs: List[TeamEnv] = [fn() for fn in env_fns]
        first = self.envs[0]
        super().__init__(len(self.envs), first.observation_space, first.action_space)
        self._actions = None

    def reset(self):
        observations = []
        for i, env in enumerate(self.envs):
            maybe_options = {"options": self._options[i]} if self._options[i] else {}
            obs, self.reset_infos[i] = env.reset(seed=self._seeds[i], **maybe_options)
            observations.append(obs)
        self._reset_seeds()
        self._reset_options()
        return np.stack(observations)

    def step_async(self, actions: np.ndarray) -> None:
        self._actions = actions

    def step_wait(self):
        observations, rewards, dones, infos = [], [], [], []
        for i, env in enumerate(self.envs):
            obs, reward, terminated, truncated, info = env.step(self._actions[i])
            done = terminated or truncated
            info["TimeLimit.truncated"] = truncated and not terminated
            if done:
                info["terminal_observation"] = obs
                obs, self.reset_infos[i] = env.reset()
            observations.append(obs)
            rewards.append(reward)
            dones.append(done)
            infos.append(info)
        return np.stack(observations), np.stack(rewards), np.array(dones), infos

    def close(self) -> None:
        for env in self.envs:
            env.close()

    def get_attr(self, attr_name: str, indices=None) -> List[Any]:
        return [getattr(self.envs[i], attr_name) for i in self._get_indices(indices)]

    def set_attr(self, attr_name: str, value: Any, indices=None) -> None:
        for i in self._get_indices(indices):
            setattr(self.envs[i], attr_name, value)

    def env_method(self, method_name: str, *method_args, indices=None, **method_kwargs) -> List[Any]:
        return [getattr(self.envs[i], method_name)(*method_args, **method_kwargs)
                for i in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper_class, indices=None) -> List[bool]:
        return [False for _ in self._get_indices(indices)]


class SharedAgentVecEnv(VecEnvWrapper):
    """
    Presents every agent of every game as its own environment.

    Wraps a VecEnv of TeamEnvs (games, agents, ...) and exposes (games * agents, ...):
    env index k = game (k // n_agents), agent (k % n_agents). All agents of a game are
    done on the same step, because the game ends for the whole team at once.
    """

    def __init__(self, venv: VecEnv, n_agents: int, agent_observation_space: spaces.Space,
                 agent_action_space: spaces.Space):
        self.n_games = venv.num_envs
        self.n_agents = n_agents
        super().__init__(venv, observation_space=agent_observation_space,
                         action_space=agent_action_space)
        self.num_envs = self.n_games * n_agents
        self.reset_infos = [{} for _ in range(self.num_envs)]
        self._seeds = [None for _ in range(self.num_envs)]
        self._options = [{} for _ in range(self.num_envs)]

    def _flat(self, team_array: np.ndarray) -> np.ndarray:
        return np.asarray(team_array).reshape(self.num_envs, *np.asarray(team_array).shape[2:])

    def seed(self, seed: Optional[int] = None):
        # One seed per game; the game's agents share it.
        if seed is None:
            return self.venv.seed(None)
        game_seeds = self.venv.seed(seed)
        return [s for s in game_seeds for _ in range(self.n_agents)]

    def reset(self):
        obs = self.venv.reset()
        game_reset_infos = getattr(self.venv, "reset_infos", [{}] * self.n_games)
        self.reset_infos = [dict(game_reset_infos[g]) for g in range(self.n_games)
                            for _ in range(self.n_agents)]
        return self._flat(obs)

    def step_async(self, actions: np.ndarray) -> None:
        actions = np.asarray(actions)
        self.venv.step_async(actions.reshape(self.n_games, self.n_agents, *actions.shape[1:]))

    def step_wait(self):
        obs, rewards, dones, game_infos = self.venv.step_wait()
        infos = []
        for g in range(self.n_games):
            for a in range(self.n_agents):
                info = {k: v for k, v in game_infos[g].items() if k != "terminal_observation"}
                info["agent_index"] = a
                if "terminal_observation" in game_infos[g]:
                    info["terminal_observation"] = np.asarray(game_infos[g]["terminal_observation"])[a]
                infos.append(info)
        flat_dones = np.repeat(np.asarray(dones, dtype=bool), self.n_agents)
        return self._flat(obs), self._flat(rewards).astype(np.float32), flat_dones, infos

    def get_attr(self, attr_name: str, indices=None) -> List[Any]:
        return self.venv.get_attr(attr_name, self._game_indices(indices))

    def set_attr(self, attr_name: str, value: Any, indices=None) -> None:
        return self.venv.set_attr(attr_name, value, self._game_indices(indices))

    def env_method(self, method_name: str, *method_args, indices=None, **method_kwargs) -> List[Any]:
        return self.venv.env_method(method_name, *method_args,
                                    indices=self._game_indices(indices), **method_kwargs)

    def env_is_wrapped(self, wrapper_class, indices=None) -> List[bool]:
        return self.venv.env_is_wrapped(wrapper_class, self._game_indices(indices))

    def _game_indices(self, indices):
        if indices is None:
            return None
        if isinstance(indices, int):
            indices = [indices]
        return sorted({i // self.n_agents for i in indices})


def make_shared_vec_env(
    config: MultiAgentConfig,
    team: str = "pursuers",
    n_games: int = 1,
    seed: Optional[int] = None,
    use_subprocess: Optional[bool] = None,
    team_reward_weight: Optional[float] = None,
    monitor: bool = True,
) -> VecEnv:
    """
    Build the parameter-sharing VecEnv: n_games games, one environment per agent.

    use_subprocess defaults to True when n_games > 1 (one worker process per game).
    monitor=True adds VecMonitor so SB3 logs per-agent episode reward and length.
    """
    def make_one(cfg=config):
        def _init():
            return TeamEnv(config=deepcopy(cfg), team=team, team_reward_weight=team_reward_weight)
        return _init

    if use_subprocess is None:
        use_subprocess = n_games > 1
    env_fns = [make_one() for _ in range(n_games)]
    games = SubprocVecEnv(env_fns) if use_subprocess else SerialTeamVecEnv(env_fns)

    # Spaces from a throwaway instance (SubprocVecEnv keeps the real ones in workers)
    probe = TeamEnv(config=deepcopy(config), team=team, team_reward_weight=team_reward_weight)
    venv = SharedAgentVecEnv(games, probe.n_agents, probe.agent_observation_space,
                             probe.agent_action_space)
    probe.close()

    if seed is not None:
        venv.seed(seed)
    if monitor:
        venv = VecMonitor(venv)
    return venv


def is_shared_policy_model(model, team_obs: np.ndarray) -> bool:
    """True when the model expects ONE agent's observation (a parameter-sharing model)."""
    team_obs = np.asarray(team_obs)
    return tuple(model.observation_space.shape) == tuple(team_obs.shape[1:])


def predict_team_actions(model, team_obs: np.ndarray, action_width: int,
                         deterministic: bool = True) -> np.ndarray:
    """
    Actions for a whole team, from either kind of trained model.

    team_obs is (n_agents, obs_dim), as MultiAgentPursuitEnv returns it.
    - shared-policy model: every row is passed as its own observation (a batch of n_agents)
    - team-level model (PursuerTrainingEnv / EvaderTrainingEnv): the rows are flattened
      into one observation, and the joint action is split back into rows
    Returns an array of shape (n_agents, action_width).
    """
    team_obs = np.asarray(team_obs, dtype=np.float32)
    n_agents = team_obs.shape[0]
    if is_shared_policy_model(model, team_obs):
        actions, _ = model.predict(team_obs, deterministic=deterministic)
    else:
        actions, _ = model.predict(team_obs.flatten(), deterministic=deterministic)
    return np.asarray(actions).reshape(n_agents, action_width)
