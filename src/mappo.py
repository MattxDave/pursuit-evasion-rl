"""
MAPPO with Memory
=================
Multi-Agent PPO with a centralized critic and a recurrent (LSTM) actor.

    Actor  (one network, shared by every agent of a team, used in play and in training)
        own observation -> MLP -> LSTM -> action
        Each agent runs its own copy of the LSTM state, so it remembers evaders that have
        left its radar and radio reports it heard a moment ago. It sees nothing else.

    Critic (training only)
        own observation + the true state of the whole game -> MLP -> value
        It judges each agent's moves knowing where every evader really is, which gives the
        actor a much cleaner learning signal than a critic that is as blind as the actor.

The recipe follows "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games"
(Yu et al., 2022): agent-specific global state, value normalization, clipped value loss,
recurrent training on chunks of 16 steps, few epochs.

Saved models are a single torch file (.pt) holding the actor, the critic and the settings
they were built with. Load one with load_policy(); run it in a game with TeamController.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces

FORMAT = "mappo-v1"


# ============================================================================ settings

@dataclass
class MappoSettings:
    """Network and update settings. Filled from TrainingConfig by from_training_config()."""
    learning_rate: float = 5e-4
    n_steps: int = 400              # game steps per game per update
    n_epochs: int = 5
    num_minibatches: int = 16
    chunk_len: int = 16             # LSTM is trained on chunks of this many steps
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 1.0
    max_grad_norm: float = 10.0
    huber_delta: float = 10.0
    policy_layers: Tuple[int, ...] = (128, 128)
    value_layers: Tuple[int, ...] = (128, 128)
    lstm_hidden: int = 64
    use_lstm: bool = True

    @classmethod
    def from_training_config(cls, t) -> "MappoSettings":
        return cls(
            learning_rate=t.learning_rate, n_steps=t.n_steps, n_epochs=t.n_epochs,
            num_minibatches=t.num_minibatches, chunk_len=t.chunk_len, gamma=t.gamma,
            gae_lambda=t.gae_lambda, clip_range=t.clip_range, ent_coef=t.ent_coef,
            vf_coef=t.vf_coef, max_grad_norm=t.max_grad_norm,
            policy_layers=tuple(t.policy_layers), value_layers=tuple(t.value_layers),
            lstm_hidden=t.lstm_hidden, use_lstm=t.use_lstm,
        )


def _space_to_dict(space: spaces.Space) -> Dict:
    if isinstance(space, spaces.MultiDiscrete):
        return {"type": "multidiscrete", "nvec": [int(n) for n in space.nvec]}
    if isinstance(space, spaces.Box):
        return {"type": "box", "low": space.low.tolist(), "high": space.high.tolist()}
    raise TypeError(f"Unsupported action space {space}")


def _space_from_dict(d: Dict) -> spaces.Space:
    if d["type"] == "multidiscrete":
        return spaces.MultiDiscrete(d["nvec"])
    return spaces.Box(low=np.array(d["low"], dtype=np.float32),
                      high=np.array(d["high"], dtype=np.float32), dtype=np.float32)


def _mlp(in_dim: int, layers: Sequence[int]) -> Tuple[nn.Module, int]:
    mods, d = [], in_dim
    for h in layers:
        lin = nn.Linear(d, h)
        nn.init.orthogonal_(lin.weight, gain=np.sqrt(2))
        nn.init.zeros_(lin.bias)
        mods += [lin, nn.ReLU()]
        d = h
    return nn.Sequential(*mods), d


# ============================================================================ networks

class Actor(nn.Module):
    """Shared policy: own observation -> MLP -> (LSTM) -> action distribution."""

    def __init__(self, obs_dim: int, action_space: spaces.Space, s: MappoSettings):
        super().__init__()
        self.action_space = action_space
        self.use_lstm = s.use_lstm
        self.hidden = s.lstm_hidden if s.use_lstm else 0
        self.norm = nn.LayerNorm(obs_dim)
        self.body, d = _mlp(obs_dim, s.policy_layers)
        if self.use_lstm:
            self.lstm = nn.LSTMCell(d, self.hidden)
            for name, p in self.lstm.named_parameters():
                if "weight" in name:
                    nn.init.orthogonal_(p)
                else:
                    nn.init.zeros_(p)
            self.lstm_norm = nn.LayerNorm(self.hidden)
            d = self.hidden
        if isinstance(action_space, spaces.MultiDiscrete):
            self.nvec = [int(n) for n in action_space.nvec]
            self.head = nn.Linear(d, sum(self.nvec))
        else:
            self.nvec = None
            self.head = nn.Linear(d, action_space.shape[0])
            self.log_std = nn.Parameter(torch.full((action_space.shape[0],), -0.5))
        nn.init.orthogonal_(self.head.weight, gain=0.01)
        nn.init.zeros_(self.head.bias)

    def initial_state(self, n: int, device="cpu") -> Tuple[torch.Tensor, torch.Tensor]:
        z = torch.zeros(n, max(self.hidden, 1), device=device)
        return z, z.clone()

    def _features(self, obs, hc, starts):
        x = self.body(self.norm(obs))
        if not self.use_lstm:
            return x, hc
        h, c = hc
        keep = (1.0 - starts.float()).unsqueeze(-1)  # new game: forget the last one
        h, c = self.lstm(x, (h * keep, c * keep))
        return self.lstm_norm(h), (h, c)

    def _dist(self, x):
        out = self.head(x)
        if self.nvec is not None:
            return [torch.distributions.Categorical(logits=l)
                    for l in torch.split(out, self.nvec, dim=-1)]
        return torch.distributions.Normal(out, self.log_std.exp().expand_as(out))

    @staticmethod
    def _log_prob_entropy(dist, actions):
        if isinstance(dist, list):
            lp = sum(d.log_prob(actions[:, i].long()) for i, d in enumerate(dist))
            ent = sum(d.entropy() for d in dist)
            return lp, ent
        return dist.log_prob(actions).sum(-1), dist.entropy().sum(-1)

    def act(self, obs, hc, starts, deterministic=False):
        """One step for a batch of agents. Returns actions, log probs, new LSTM state."""
        x, hc = self._features(obs, hc, starts)
        dist = self._dist(x)
        if isinstance(dist, list):
            if deterministic:
                a = torch.stack([d.probs.argmax(-1) for d in dist], dim=-1)
            else:
                a = torch.stack([d.sample() for d in dist], dim=-1)
        else:
            a = dist.mean if deterministic else dist.sample()
        lp, _ = self._log_prob_entropy(dist, a)
        return a, lp, hc

    def evaluate_sequence(self, obs, hc, starts, actions):
        """obs (L, B, d), starts (L, B), actions (L, B, k) -> log probs, entropy (L*B,)."""
        L = obs.shape[0]
        feats = []
        for t in range(L):
            x, hc = self._features(obs[t], hc, starts[t])
            feats.append(x)
        dist = self._dist(torch.cat(feats, dim=0))
        return self._log_prob_entropy(dist, actions.reshape(-1, actions.shape[-1]))


class Critic(nn.Module):
    """Centralized value: own observation + true game state -> value (normalized)."""

    def __init__(self, state_dim: int, s: MappoSettings):
        super().__init__()
        self.norm = nn.LayerNorm(state_dim)
        self.body, d = _mlp(state_dim, s.value_layers)
        self.head = nn.Linear(d, 1)
        nn.init.orthogonal_(self.head.weight, gain=1.0)
        nn.init.zeros_(self.head.bias)

    def forward(self, state):
        return self.head(self.body(self.norm(state))).squeeze(-1)


class ValueNorm(nn.Module):
    """Running mean and variance of the value targets (MAPPO's value normalization)."""

    def __init__(self, beta: float = 0.99999, eps: float = 1e-5):
        super().__init__()
        self.beta, self.eps = beta, eps
        self.register_buffer("mean", torch.zeros(()))
        self.register_buffer("mean_sq", torch.zeros(()))
        self.register_buffer("debias", torch.zeros(()))

    def _stats(self):
        mean = self.mean / self.debias.clamp(min=self.eps)
        mean_sq = self.mean_sq / self.debias.clamp(min=self.eps)
        var = (mean_sq - mean ** 2).clamp(min=1e-2)
        return mean, var

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        w = self.beta
        self.mean.mul_(w).add_(x.mean() * (1 - w))
        self.mean_sq.mul_(w).add_((x ** 2).mean() * (1 - w))
        self.debias.mul_(w).add_(1 - w)

    def normalize(self, x):
        mean, var = self._stats()
        return (x - mean) / var.sqrt()

    def denormalize(self, x):
        mean, var = self._stats()
        return x * var.sqrt() + mean


# ============================================================================ saved policy

class MappoPolicy(nn.Module):
    """Actor + critic + value normalizer, with the settings to rebuild them."""

    def __init__(self, team: str, obs_dim: int, state_dim: int, action_space: spaces.Space,
                 settings: MappoSettings):
        super().__init__()
        self.team = team
        self.obs_dim, self.state_dim = obs_dim, state_dim
        self.action_space = action_space
        self.settings = settings
        self.actor = Actor(obs_dim, action_space, settings)
        self.critic = Critic(state_dim, settings)
        self.value_norm = ValueNorm()

    def save(self, path, extra: Optional[Dict] = None) -> Path:
        path = Path(path)
        if path.suffix != ".pt":
            path = path.with_suffix(".pt")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "format": FORMAT, "team": self.team, "obs_dim": self.obs_dim,
            "state_dim": self.state_dim, "action_space": _space_to_dict(self.action_space),
            "settings": asdict(self.settings), "weights": self.state_dict(),
            "extra": extra or {},
        }, path)
        return path


def load_policy(path, device="cpu") -> MappoPolicy:
    """Load a model saved by train_multi.py (a .pt file)."""
    path = Path(path)
    if path.suffix == ".zip":
        raise ValueError(
            f"{path} is not a MAPPO model. Train one with train_multi.py; it saves .pt files.")
    if not path.exists() and path.with_suffix(".pt").exists():
        path = path.with_suffix(".pt")
    blob = torch.load(path, map_location=device, weights_only=False)
    if blob.get("format") != FORMAT:
        raise ValueError(f"{path} is not a MAPPO model (format {blob.get('format')!r})")
    s = dict(blob["settings"])
    s["policy_layers"] = tuple(s["policy_layers"])
    s["value_layers"] = tuple(s["value_layers"])
    policy = MappoPolicy(blob["team"], blob["obs_dim"], blob["state_dim"],
                         _space_from_dict(blob["action_space"]), MappoSettings(**s))
    policy.load_state_dict(blob["weights"])
    policy.eval()
    policy.extra = blob.get("extra", {})
    return policy


class TeamController:
    """
    Runs a trained actor for a whole team inside a simulator, one game step at a time.

        ctrl = TeamController(load_policy("models/<run>/best/pursuer_model.pt"))
        ctrl.reset()                        # at the start of every game
        actions = ctrl.act(obs["pursuers"]) # (n_agents, action width)

    Each agent keeps its own LSTM memory between calls; reset() clears it. The team can be
    any size, because every agent runs the same network on its own observation.
    """

    def __init__(self, policy: MappoPolicy, deterministic: bool = True):
        self.policy = policy
        self.deterministic = deterministic
        self._hc = None
        self._starts = None

    def reset(self):
        self._hc = None

    @torch.no_grad()
    def act(self, team_obs: np.ndarray) -> np.ndarray:
        obs = torch.as_tensor(np.asarray(team_obs, dtype=np.float32))
        n = obs.shape[0]
        if self._hc is None or self._hc[0].shape[0] != n:
            self._hc = self.policy.actor.initial_state(n)
            self._starts = torch.ones(n)
        a, _, self._hc = self.policy.actor.act(obs, self._hc, self._starts, self.deterministic)
        self._starts = torch.zeros(n)
        a = a.numpy()
        if isinstance(self.policy.action_space, spaces.Box):
            a = np.clip(a, self.policy.action_space.low, self.policy.action_space.high)
        return a


def model_config(path):
    """
    The game settings a saved model was trained on (a MultiAgentConfig), or None.

    train_multi.py stores them inside the .pt file; for older .pt files the run's
    config.json (two folders up, e.g. models/<run>/best/pursuer_model.pt) is used.
    The simulators start from these settings, so a model trained with radar-only
    sensing, the radio or 5 evaders plays the game it was trained on.
    """
    from .multi_config import MultiAgentConfig
    if not path:
        return None
    path = Path(path)
    if not path.exists() and path.with_suffix(".pt").exists():
        path = path.with_suffix(".pt")
    if path.suffix == ".pt" and path.exists():
        blob = torch.load(path, map_location="cpu", weights_only=False)
        data = (blob.get("extra") or {}).get("config")
        if data:
            return MultiAgentConfig.from_dict(data)
    for cfg_path in (path.parent.parent / "config.json", path.parent / "config.json"):
        if cfg_path.exists():
            return MultiAgentConfig.load(str(cfg_path))
    return None


def load_team_controller(path: Optional[str], deterministic: bool = True) -> Optional[TeamController]:
    """TeamController for a saved model, or None when path is empty (the team plays its heuristic)."""
    if not path:
        return None
    return TeamController(load_policy(path), deterministic=deterministic)


# ============================================================================ trainer

class MAPPOTrainer:
    """
    Trains a MappoPolicy on a set of parallel games (src/team_env.make_games()).

    One update: every game plays n_steps steps; GAE turns the rewards into advantages
    using the centralized critic; the actor and critic are then trained for n_epochs on
    chunks of chunk_len consecutive steps per agent, so the LSTM learns over time.
    """

    def __init__(self, team: str, spec: Dict, settings: MappoSettings,
                 seed: Optional[int] = None, device: str = "cpu",
                 tensorboard_dir: Optional[str] = None, log: Callable[[str], None] = print):
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        self.s = settings
        self.device = torch.device(device)
        self.policy = MappoPolicy(team, spec["obs_dim"], spec["state_dim"],
                                  spec["action_space"], settings).to(self.device)
        self.optimizer = torch.optim.Adam(
            list(self.policy.actor.parameters()) + list(self.policy.critic.parameters()),
            lr=settings.learning_rate, eps=1e-5)
        self.n_agents = spec["n_agents"]
        self.game_steps = 0
        self.updates = 0
        self.episodes: deque = deque(maxlen=50)
        self.log = log
        self.writer = None
        if tensorboard_dir:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(tensorboard_dir)
            except Exception:  # tensorboard is optional
                self.writer = None
        # Rollout state carried between updates
        self._obs = None
        self._starts = None
        self._hc = None

    # ------------------------------------------------------------------ rollout
    def _t(self, x, dtype=torch.float32):
        return torch.as_tensor(np.asarray(x), dtype=dtype, device=self.device)

    @torch.no_grad()
    def collect(self, games) -> Dict[str, torch.Tensor]:
        s, A, G = self.s, self.n_agents, games.n_games
        N = G * A
        if self._obs is None:
            self._obs = games.reset()
            self._starts = np.ones(G, dtype=bool)
            self._hc = self.policy.actor.initial_state(N, self.device)
        T = s.n_steps
        H = self._hc[0].shape[1]
        act_dim = (len(self.policy.actor.nvec) if self.policy.actor.nvec is not None
                   else self.policy.action_space.shape[0])
        buf = {
            "obs": torch.zeros(T, N, self.policy.obs_dim),
            "state": torch.zeros(T, N, self.policy.state_dim),
            "actions": torch.zeros(T, N, act_dim),
            "logp": torch.zeros(T, N),
            "values": torch.zeros(T, N),       # denormalized
            "rewards": torch.zeros(T, N),
            "dones": torch.zeros(T, N),
            "starts": torch.zeros(T, N),
            "active": torch.zeros(T, N),
            "h": torch.zeros(T, N, H),
            "c": torch.zeros(T, N, H),
        }
        for t in range(T):
            obs = self._t(self._obs["obs"]).reshape(N, -1)
            state = self._t(self._obs["state"]).reshape(N, -1)
            starts = self._t(np.repeat(self._starts, A))
            buf["h"][t], buf["c"][t] = self._hc[0], self._hc[1]
            a, lp, self._hc = self.policy.actor.act(obs, self._hc, starts)
            v = self.policy.value_norm.denormalize(self.policy.critic(state))
            env_a = a.cpu().numpy()
            if isinstance(self.policy.action_space, spaces.Box):
                env_a = np.clip(env_a, self.policy.action_space.low, self.policy.action_space.high)
            next_obs, rew, done, infos = games.step(env_a.reshape(G, A, -1))
            for info in infos:
                if "episode" in info:
                    self.episodes.append(info["episode"])
            buf["obs"][t], buf["state"][t], buf["actions"][t] = obs, state, a.float()
            buf["logp"][t], buf["values"][t] = lp, v
            buf["rewards"][t] = self._t(rew).reshape(N)
            buf["dones"][t] = self._t(np.repeat(done, A))
            buf["starts"][t] = starts
            buf["active"][t] = self._t(self._obs["active"]).reshape(N)
            self._obs, self._starts = next_obs, done
        self.game_steps += T * G
        # Bootstrap from the state after the last step (zero where that game just ended)
        last_v = self.policy.value_norm.denormalize(
            self.policy.critic(self._t(self._obs["state"]).reshape(N, -1)))
        adv = torch.zeros(T, N)
        gae = torch.zeros(N)
        for t in reversed(range(T)):
            next_v = last_v if t == T - 1 else buf["values"][t + 1]
            nonterminal = 1.0 - buf["dones"][t]
            delta = buf["rewards"][t] + s.gamma * next_v * nonterminal - buf["values"][t]
            gae = delta + s.gamma * s.gae_lambda * nonterminal * gae
            adv[t] = gae
        buf["returns"] = adv + buf["values"]
        buf["adv"] = adv
        return buf

    # ------------------------------------------------------------------ update
    def update(self, buf: Dict[str, torch.Tensor]) -> Dict[str, float]:
        s = self.s
        T, N = buf["rewards"].shape
        L = s.chunk_len if s.use_lstm else 1
        n_chunks = T // L
        T_used = n_chunks * L

        def chunks(x):  # (T, N, ...) -> (L, n_chunks * N, ...)
            x = x[:T_used]
            x = x.reshape(n_chunks, L, N, *x.shape[2:]).transpose(0, 1)
            return x.reshape(L, n_chunks * N, *x.shape[3:])

        active = buf["active"]
        adv = buf["adv"]
        a_mean = (adv * active).sum() / active.sum().clamp(min=1)
        a_std = (((adv - a_mean) ** 2 * active).sum() / active.sum().clamp(min=1)).sqrt()
        adv = (adv - a_mean) / (a_std + 1e-8)

        self.policy.value_norm.update(buf["returns"][active.bool()])
        old_v_norm = self.policy.value_norm.normalize(buf["values"])
        ret_norm = self.policy.value_norm.normalize(buf["returns"])

        data = {k: chunks(v) for k, v in {
            "obs": buf["obs"], "state": buf["state"], "actions": buf["actions"],
            "logp": buf["logp"], "starts": buf["starts"], "active": active,
            "adv": adv, "ret": ret_norm, "old_v": old_v_norm}.items()}
        h0 = chunks(buf["h"])[0]
        c0 = chunks(buf["c"])[0]
        n_seq = n_chunks * N
        mb = max(1, n_seq // s.num_minibatches)
        stats = {"policy_loss": [], "value_loss": [], "entropy": [], "clip_frac": [], "approx_kl": []}
        for _ in range(s.n_epochs):
            perm = torch.randperm(n_seq)
            for i in range(0, n_seq - mb + 1, mb):
                idx = perm[i:i + mb]
                d = {k: v[:, idx].to(self.device) for k, v in data.items()}
                lp, ent = self.policy.actor.evaluate_sequence(
                    d["obs"], (h0[idx].to(self.device), c0[idx].to(self.device)),
                    d["starts"], d["actions"])
                m = d["active"].reshape(-1)
                msum = m.sum().clamp(min=1)
                ratio = (lp - d["logp"].reshape(-1)).exp()
                a_ = d["adv"].reshape(-1)
                surr = torch.min(ratio * a_, ratio.clamp(1 - s.clip_range, 1 + s.clip_range) * a_)
                policy_loss = -(surr * m).sum() / msum
                entropy = (ent * m).sum() / msum

                v = self.policy.critic(d["state"].reshape(-1, d["state"].shape[-1]))
                old_v = d["old_v"].reshape(-1)
                ret = d["ret"].reshape(-1)
                v_clip = old_v + (v - old_v).clamp(-s.clip_range, s.clip_range)
                huber = nn.functional.huber_loss
                vl = torch.max(huber(v, ret, reduction="none", delta=s.huber_delta),
                               huber(v_clip, ret, reduction="none", delta=s.huber_delta))
                value_loss = (vl * m).sum() / msum

                loss = policy_loss - s.ent_coef * entropy + s.vf_coef * value_loss
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), s.max_grad_norm)
                self.optimizer.step()
                with torch.no_grad():
                    stats["policy_loss"].append(policy_loss.item())
                    stats["value_loss"].append(value_loss.item())
                    stats["entropy"].append(entropy.item())
                    stats["clip_frac"].append((((ratio - 1).abs() > s.clip_range).float() * m).sum().item() / msum.item())
                    stats["approx_kl"].append((((ratio - 1) - ratio.log()) * m).sum().item() / msum.item())
        self.updates += 1
        return {k: float(np.mean(v)) for k, v in stats.items()}

    # ------------------------------------------------------------------ main loop
    def episode_stats(self) -> Dict[str, float]:
        if not self.episodes:
            return {}
        eps = list(self.episodes)
        return {
            "team_reward": float(np.mean([e["team_reward"] for e in eps])),
            "length": float(np.mean([e["length"] for e in eps])),
            "capture_rate": float(np.mean([e["captured"] / max(1, e["num_evaders"]) for e in eps])),
            "station_lost": float(np.mean([e["station_lost"] for e in eps])),
        }

    def learn(self, games, total_game_steps: int,
              on_update: Optional[Callable[["MAPPOTrainer"], None]] = None):
        t0 = time.perf_counter()
        steps0 = self.game_steps
        target = self.game_steps + total_game_steps
        self.policy.train()
        while self.game_steps < target:
            buf = self.collect(games)
            stats = self.update(buf)
            elapsed = time.perf_counter() - t0
            fps = (self.game_steps - steps0) / max(elapsed, 1e-9)
            ep = self.episode_stats()
            if self.writer:
                for k, v in {**stats, **{f"rollout/{k}": v for k, v in ep.items()}}.items():
                    self.writer.add_scalar(k if "/" in k else f"train/{k}", v, self.game_steps)
                self.writer.add_scalar("time/game_steps_per_s", fps, self.game_steps)
            msg = (f"{self.game_steps:>10,} game steps | {fps:,.0f}/s | {elapsed / 60:5.1f} min")
            if ep:
                msg += (f" | team reward {ep['team_reward']:8.1f} | captured {100 * ep['capture_rate']:5.1f}%"
                        f" | station lost {100 * ep['station_lost']:4.0f}% | len {ep['length']:.0f}")
            msg += f" | entropy {stats['entropy']:.2f} | kl {stats['approx_kl']:.4f}"
            self.log(msg)
            if on_update is not None:
                on_update(self)
        return self.policy


@torch.no_grad()
def evaluate(policy: MappoPolicy, config, team: str, seeds: Sequence[int],
             deterministic: bool = True) -> Dict[str, float]:
    """Play one game per seed with this policy (the other team on its heuristic)."""
    from .team_env import TeamEnv
    was_training = policy.training
    policy.eval()
    ctrl = TeamController(policy, deterministic=deterministic)
    rewards, captured, lost, lengths = [], [], [], []
    for seed in seeds:
        env = TeamEnv(config, team)
        obs = env.reset(seed=int(seed))
        ctrl.reset()
        total, done = 0.0, False
        while not done:
            obs, _, term, trunc, info = env.step(ctrl.act(obs["obs"]))
            total += info["team_reward"]
            done = term or trunc
        e = info["episode"]
        rewards.append(total)
        captured.append(e["captured"] / max(1, e["num_evaders"]))
        lost.append(e["station_lost"])
        lengths.append(e["length"])
        env.close()
    policy.train(was_training)
    return {"team_reward": float(np.mean(rewards)), "capture_rate": float(np.mean(captured)),
            "station_lost": float(np.mean(lost)), "length": float(np.mean(lengths))}
