"""
Multi-Agent Training Script (MAPPO with memory)
===============================================
Train pursuers and evaders in the multi-agent pursuit-evasion environment with MAPPO
(src/mappo.py): one LSTM policy that every agent of a team runs on its own observation,
trained with a centralized critic that sees the whole game.

Supports:
- Training pursuers only (evaders use heuristics)
- Training evaders only (pursuers use heuristics)
- Alternating training (each team trains against the other's heuristic in turn)

Models are saved as .pt files: models/<run>/best/<team>_model.pt and final/<team>_model.pt.
"""

import argparse
from datetime import datetime
from pathlib import Path

from rich.console import Console

from src.mappo import MAPPOTrainer, MappoSettings, evaluate
from src.multi_config import (
    add_comms_args,
    apply_comms_args,
    MultiAgentConfig,
    get_default_multi_config,
    get_quick_pursuer_training_config,
)
from src.team_env import make_games

console = Console()

EVAL_SEEDS_START = 10_000  # evaluation games use their own seeds, apart from training games


class Run:
    """One team's trainer, its games, and the eval / checkpoint bookkeeping."""

    def __init__(self, config: MultiAgentConfig, args: argparse.Namespace, team: str,
                 log_dir: Path, model_dir: Path, verbose: bool = True):
        self.config, self.team = config, team
        self.model_dir = model_dir
        self.games = make_games(config, team=team, n_games=args.n_envs, seed=args.seed)
        settings = MappoSettings.from_training_config(config.training)
        self.trainer = MAPPOTrainer(
            team, self.games.spec, settings, seed=args.seed, device=args.device,
            tensorboard_dir=str(log_dir / f"tensorboard_{team}"),
            log=(lambda m: console.print(f"[dim]{m}[/dim]")) if verbose else (lambda m: None))
        t = config.training
        self.eval_seeds = range(EVAL_SEEDS_START, EVAL_SEEDS_START + t.eval_episodes)
        self.next_eval = t.eval_freq
        self.next_save = t.save_freq
        self.best = None
        spec = self.games.spec
        console.print(f"MAPPO {team}: {args.n_envs} games x {spec['n_agents']} agents | "
                      f"actor obs {spec['obs_dim']} -> LSTM {settings.lstm_hidden if settings.use_lstm else 'off'} | "
                      f"critic state {spec['state_dim']} | team reward weight {t.team_reward_weight}")

    def extra(self, trainer: MAPPOTrainer) -> dict:
        """Stored in every saved model, so the simulators can replay the training scenario."""
        return {"game_steps": trainer.game_steps, "config": self.config.to_dict()}

    def name(self) -> str:
        return f"{self.team[:-1]}_model"

    def on_update(self, trainer: MAPPOTrainer):
        t = self.config.training
        if trainer.game_steps >= self.next_save:
            self.next_save += t.save_freq
            trainer.policy.save(self.model_dir / "checkpoints" / f"{self.name()}_{trainer.game_steps}.pt",
                                extra=self.extra(trainer))
        if trainer.game_steps >= self.next_eval:
            self.next_eval += t.eval_freq
            r = evaluate(trainer.policy, self.config, self.team, self.eval_seeds)
            better = self.best is None or r["team_reward"] > self.best
            console.print(f"[cyan]eval at {trainer.game_steps:,}: team reward {r['team_reward']:.1f} | "
                          f"captured {100 * r['capture_rate']:.0f}% | station lost "
                          f"{100 * r['station_lost']:.0f}% | len {r['length']:.0f}"
                          f"{' | new best' if better else ''}[/cyan]")
            if trainer.writer:
                for k, v in r.items():
                    trainer.writer.add_scalar(f"eval/{k}", v, trainer.game_steps)
            if better:
                self.best = r["team_reward"]
                trainer.policy.save(self.model_dir / "best" / self.name(),
                                    extra={**self.extra(trainer), "eval": r})

    def learn(self, game_steps: int):
        self.trainer.learn(self.games, game_steps, on_update=self.on_update)

    def finish(self):
        path = self.trainer.policy.save(self.model_dir / "final" / self.name(),
                                        extra=self.extra(self.trainer))
        if self.best is None:  # never evaluated: the final model is the best we have
            self.trainer.policy.save(self.model_dir / "best" / self.name(), extra=self.extra(self.trainer))
        self.games.close()
        if self.trainer.writer:
            self.trainer.writer.close()
        return path


def _dirs(config: MultiAgentConfig, run_name: str):
    log_dir = Path(config.log_dir) / run_name
    model_dir = Path(config.model_dir) / run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    return log_dir, model_dir


def _banner(title: str, config: MultiAgentConfig, args, log_dir: Path, model_dir: Path):
    console.print(f"\n[bold cyan]{'='*60}[/bold cyan]")
    console.print(f"[bold]{title}[/bold]")
    console.print(f"[bold cyan]{'='*60}[/bold cyan]")
    console.print(f"Game steps: {args.timesteps:,} (over all {args.n_envs} games)")
    console.print(f"Decision mode: {config.pursuer.decision_mode}")
    console.print(f"Sensing: {config.comms.sensing} | radio: {'on' if config.comms.enabled else 'off'}")
    console.print(f"Stations: {config.station.num_stations} | pursuers: "
                  f"{config.station.num_stations * config.station.pursuers_per_station} | "
                  f"evaders: {config.evader.num_evaders}")
    console.print(f"Logs: {log_dir}\nModels: {model_dir}")
    console.print(f"[bold cyan]{'='*60}[/bold cyan]\n")


def train_team(config: MultiAgentConfig, args: argparse.Namespace, team: str):
    """Train one team with MAPPO; the other team plays its heuristic."""
    run_name = f"{args.name}_{team}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    log_dir, model_dir = _dirs(config, run_name)
    _banner(f"Training: {run_name} ({team.upper()}, MAPPO)", config, args, log_dir, model_dir)
    config.save(str(model_dir / "config.json"))
    run = Run(config, args, team, log_dir, model_dir)
    run.learn(args.timesteps)
    path = run.finish()
    console.print(f"\n[bold green]Training complete! Final model: {path}[/bold green]")
    console.print(f"Best model: {model_dir / 'best' / (run.name() + '.pt')}")
    return run.trainer.policy


def train_pursuers(config: MultiAgentConfig, args: argparse.Namespace):
    return train_team(config, args, "pursuers")


def train_evaders(config: MultiAgentConfig, args: argparse.Namespace):
    return train_team(config, args, "evaders")


def train_alternating(config: MultiAgentConfig, args: argparse.Namespace):
    """
    Train both teams in alternating phases of config.training.alternating_steps game steps.

    Each phase trains one team against the other team's heuristic (the environment has
    no hook for a learned opponent yet), so this is two interleaved runs, not true self-play.
    """
    run_name = f"{args.name}_alternating_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    log_dir, model_dir = _dirs(config, run_name)
    _banner(f"Alternating training: {run_name} (MAPPO)", config, args, log_dir, model_dir)
    config.save(str(model_dir / "config.json"))
    runs = [Run(config, args, "pursuers", log_dir, model_dir),
            Run(config, args, "evaders", log_dir, model_dir)]
    phase_steps = config.training.alternating_steps
    done, phase = 0, 0
    while done < args.timesteps:
        run = runs[phase % 2]
        console.print(f"\n[cyan]Phase {phase + 1}: training {run.team.upper()}[/cyan]")
        run.learn(phase_steps)
        done += phase_steps
        phase += 1
    for run in runs:
        console.print(f"[bold green]{run.team}: final model {run.finish()}[/bold green]")
    return runs[0].trainer.policy, runs[1].trainer.policy


def main():
    parser = argparse.ArgumentParser(description="Train multi-agent pursuit-evasion (MAPPO with memory)")
    
    # Training mode
    parser.add_argument(
        "--mode", type=str, default="pursuers",
        choices=["pursuers", "evaders", "alternating"],
        help="Training mode: pursuers, evaders, or alternating"
    )
    
    # Preset: "default" = TrainingConfig defaults, "quick" = short RL-mode pursuer run
    parser.add_argument(
        "--preset", type=str, default="default", choices=["default", "quick"],
        help="Training preset (quick = ~1.5M game steps, tuned pursuer rewards)"
    )
    parser.add_argument(
        "--decision-mode", type=str, default=None, choices=["rl", "heuristic"],
        help="Pursuer decision mode: rl (policy picks guard/return/chase) or heuristic (decide_action)"
    )
    parser.add_argument(
        "--device", type=str, default="cpu",
        help="Torch device (cpu is fastest for these small networks; cuda also accepted)"
    )
    parser.add_argument(
        "--team-reward-weight", type=float, default=None,
        help="Per-agent reward = (1-w)*own + w*team mean (default 0.5)"
    )
    parser.add_argument(
        "--no-lstm", action="store_true",
        help="Memoryless actor (MLP only), for comparison with the LSTM actor"
    )
    
    # Training parameters (None = take from the config/preset)
    parser.add_argument("--timesteps", type=int, default=None,
                        help="Total game steps, summed over all parallel games")
    parser.add_argument("--n-envs", type=int, default=None, help="Number of parallel games")
    parser.add_argument("--name", type=str, default="multi_agent", help="Experiment name")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed for the networks and the training games (game i gets seed + i)")
    
    # Environment overrides (None = keep the tuned values in src/multi_config.py)
    parser.add_argument("--num-stations", type=int, default=None, help="Number of stations")
    parser.add_argument("--num-evaders", type=int, default=None, help="Number of evaders")
    parser.add_argument("--arena-radius", type=float, default=None, help="Arena radius")
    
    # Pursuer overrides
    parser.add_argument("--radar-range", type=float, default=None, help="Pursuer radar range")
    parser.add_argument("--pursuer-speed", type=float, default=None, help="Pursuer max speed")
    
    # Evader overrides
    parser.add_argument("--evader-speed", type=float, default=None, help="Evader max speed")
    parser.add_argument("--detection-range", type=float, default=None, help="Evader detection range")
    add_comms_args(parser)
    
    args = parser.parse_args()
    
    # Build config
    if args.preset == "quick":
        config = get_quick_pursuer_training_config()
    else:
        config = get_default_multi_config()
    
    # Apply command line overrides only when given, so the tuned config is not silently replaced
    if args.decision_mode is not None:
        config.pursuer.decision_mode = args.decision_mode
    if args.num_stations is not None:
        config.station.num_stations = args.num_stations
    if args.num_evaders is not None:
        config.evader.num_evaders = args.num_evaders
    if args.arena_radius is not None:
        config.arena.radius = args.arena_radius
    if args.radar_range is not None:
        config.pursuer.radar_range = args.radar_range
    if args.pursuer_speed is not None:
        config.pursuer.max_speed = args.pursuer_speed
    if args.evader_speed is not None:
        config.evader.max_speed = args.evader_speed
    if args.detection_range is not None:
        config.evader.detection_range = args.detection_range
    apply_comms_args(config, args)
    if args.team_reward_weight is not None:
        config.training.team_reward_weight = args.team_reward_weight
    if args.no_lstm:
        config.training.use_lstm = False
    if args.device == "cpu":
        # The games run in worker processes; one thread here keeps the network from
        # competing with them for cores (the networks are small, so this is also fastest).
        import torch
        torch.set_num_threads(1)
    if args.timesteps is None:
        args.timesteps = config.training.total_timesteps
    if args.n_envs is None:
        args.n_envs = config.training.n_envs
    
    # Train
    if args.mode == "pursuers":
        train_pursuers(config, args)
    elif args.mode == "evaders":
        train_evaders(config, args)
    elif args.mode == "alternating":
        train_alternating(config, args)


if __name__ == "__main__":
    main()
