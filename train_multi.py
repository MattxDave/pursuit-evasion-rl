"""
Multi-Agent Training Script
===========================
Train pursuers and evaders in the multi-agent pursuit-evasion environment.

Supports:
- Training pursuers only (evaders use heuristics)
- Training evaders only (pursuers use heuristics)
- Alternating training (self-play)
"""

import argparse
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import (
    BaseCallback,
    EvalCallback,
    CheckpointCallback,
    CallbackList,
)
from stable_baselines3.common.monitor import Monitor

from src.multi_config import (
    add_comms_args,
    apply_comms_args,
    MultiAgentConfig,
    get_default_multi_config,
    get_quick_pursuer_training_config,
)
from src.multi_environment import (
    PursuerTrainingEnv,
    EvaderTrainingEnv,
)
from src.shared_policy import make_shared_vec_env

console = Console()


class ThroughputCallback(BaseCallback):
    """Print environment steps/s after each rollout so runs can be compared to the benchmark."""
    
    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self._t0 = None
        self._steps0 = 0
    
    def _on_training_start(self) -> None:
        import time
        self._t0 = time.perf_counter()
        self._steps0 = self.num_timesteps
    
    def _on_step(self) -> bool:
        return True
    
    def _on_rollout_end(self) -> None:
        import time
        elapsed = time.perf_counter() - self._t0
        done = self.num_timesteps - self._steps0
        if elapsed > 0:
            fps = done / elapsed
            self.logger.record("time/env_steps_per_s", fps)
            console.print(f"[dim]{self.num_timesteps:,} steps | {fps:,.0f} steps/s | {elapsed/60:.1f} min elapsed[/dim]")


def make_pursuer_env(config: MultiAgentConfig, seed: int = 0):
    """Create pursuer training environment."""
    def _init():
        env = PursuerTrainingEnv(config=config)
        env = Monitor(env)
        return env
    return _init


def make_evader_env(config: MultiAgentConfig, seed: int = 0):
    """Create evader training environment."""
    def _init():
        env = EvaderTrainingEnv(config=config)
        env = Monitor(env)
        return env
    return _init


def build_envs(config: MultiAgentConfig, args: argparse.Namespace, team: str):
    """
    Training and evaluation environments for one team, plus agents per game.

    Team policy (default): one environment per game; the network sees the whole team.
    Shared policy (--shared-policy): one environment per agent per game
    (src/shared_policy.py); the network sees one agent at a time.
    Returns (env, eval_env, agents_per_env): SB3 counts one timestep per environment,
    so a shared-policy run advances agents_per_env timesteps per game step.
    """
    if config.training.shared_policy:
        env = make_shared_vec_env(config, team=team, n_games=args.n_envs,
                                  use_subprocess=args.n_envs > 1)
        eval_env = make_shared_vec_env(config, team=team, n_games=1, use_subprocess=False)
        agents_per_game = env.num_envs // args.n_envs
        console.print(f"Shared policy: {args.n_envs} games x {agents_per_game} {team} "
                      f"= {env.num_envs} agent environments "
                      f"(team reward weight {config.training.shared_team_reward_weight})")
        return env, eval_env, agents_per_game

    make_env = make_pursuer_env if team == "pursuers" else make_evader_env
    if args.n_envs > 1:
        env = SubprocVecEnv([make_env(config, i) for i in range(args.n_envs)])
        console.print(f"Using SubprocVecEnv with {args.n_envs} processes")
    else:
        env = DummyVecEnv([make_env(config)])
    eval_env = DummyVecEnv([make_env(config)])
    return env, eval_env, 1


def train_pursuers(config: MultiAgentConfig, args: argparse.Namespace):
    """Train pursuer policy."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{args.name}_pursuers{'_shared' if config.training.shared_policy else ''}_{timestamp}"
    
    log_dir = Path(config.log_dir) / run_name
    model_dir = Path(config.model_dir) / run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    
    console.print(f"\n[bold cyan]{'='*60}[/bold cyan]")
    console.print(f"[bold]Training: {run_name} (PURSUERS)[/bold]")
    console.print(f"[bold cyan]{'='*60}[/bold cyan]")
    console.print(f"Timesteps: {args.timesteps:,}")
    console.print(f"Environments: {args.n_envs}")
    console.print(f"Decision mode: {config.pursuer.decision_mode}")
    console.print(f"Device: {args.device}")
    console.print(f"Stations: {config.station.num_stations}")
    console.print(f"Pursuers: {config.station.num_stations * config.station.pursuers_per_station}")
    console.print(f"Evaders: {config.evader.num_evaders}")
    console.print(f"Log directory: {log_dir}")
    console.print(f"Model directory: {model_dir}")
    console.print(f"[bold cyan]{'='*60}[/bold cyan]\n")
    
    # Create training and evaluation environments
    env, eval_env, agents_per_env = build_envs(config, args, "pursuers")
    
    # Create model
    policy_kwargs = dict(
        net_arch=dict(
            pi=list(config.training.policy_layers),
            vf=list(config.training.value_layers),
        )
    )
    
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=config.training.learning_rate,
        n_steps=config.training.n_steps,
        batch_size=config.training.batch_size,
        n_epochs=config.training.n_epochs,
        gamma=config.training.gamma,
        gae_lambda=config.training.gae_lambda,
        clip_range=config.training.clip_range,
        ent_coef=config.training.ent_coef,
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(log_dir / "tensorboard"),
        device=args.device,
        seed=args.seed,  # also seeds every training game (game i gets seed + i)
    )
    
    # Callbacks
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(model_dir / "best"),
        log_path=str(log_dir / "eval"),
        eval_freq=max(1, config.training.eval_freq // args.n_envs),  # SB3 counts vec-env calls
        n_eval_episodes=config.training.eval_episodes * agents_per_env,  # every agent ends its own episode
        deterministic=True,
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=max(1, config.training.save_freq // args.n_envs),  # SB3 counts vec-env calls
        save_path=str(model_dir / "checkpoints"),
        name_prefix="pursuer_model",
    )
    
    callbacks = CallbackList([eval_callback, checkpoint_callback, ThroughputCallback()])
    
    # Train
    console.print("\n[bold green]Starting pursuer training...[/bold green]")
    model.learn(
        total_timesteps=args.timesteps * agents_per_env,  # --timesteps counts game steps
        callback=callbacks,
        progress_bar=True,
    )
    
    # Save final model
    final_path = model_dir / "final" / "pursuer_model"
    final_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(final_path))
    console.print(f"\n[bold green]Training complete! Model saved to {final_path}[/bold green]")
    
    # Save config
    config.save(str(model_dir / "config.json"))
    
    env.close()
    eval_env.close()
    
    return model


def train_evaders(config: MultiAgentConfig, args: argparse.Namespace):
    """Train evader policy."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{args.name}_evaders{'_shared' if config.training.shared_policy else ''}_{timestamp}"
    
    log_dir = Path(config.log_dir) / run_name
    model_dir = Path(config.model_dir) / run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    
    console.print(f"\n[bold cyan]{'='*60}[/bold cyan]")
    console.print(f"[bold]Training: {run_name} (EVADERS)[/bold]")
    console.print(f"[bold cyan]{'='*60}[/bold cyan]")
    console.print(f"Timesteps: {args.timesteps:,}")
    console.print(f"Environments: {args.n_envs}")
    console.print(f"Evaders: {config.evader.num_evaders}")
    console.print(f"Log directory: {log_dir}")
    console.print(f"Model directory: {model_dir}")
    console.print(f"[bold cyan]{'='*60}[/bold cyan]\n")
    
    # Create training and evaluation environments
    env, eval_env, agents_per_env = build_envs(config, args, "evaders")
    
    policy_kwargs = dict(
        net_arch=dict(
            pi=list(config.training.policy_layers),
            vf=list(config.training.value_layers),
        )
    )
    
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=config.training.learning_rate,
        n_steps=config.training.n_steps,
        batch_size=config.training.batch_size,
        n_epochs=config.training.n_epochs,
        gamma=config.training.gamma,
        gae_lambda=config.training.gae_lambda,
        clip_range=config.training.clip_range,
        ent_coef=config.training.ent_coef,
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(log_dir / "tensorboard"),
        device=args.device,
        seed=args.seed,  # also seeds every training game (game i gets seed + i)
    )
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(model_dir / "best"),
        log_path=str(log_dir / "eval"),
        eval_freq=max(1, config.training.eval_freq // args.n_envs),  # SB3 counts vec-env calls
        n_eval_episodes=config.training.eval_episodes * agents_per_env,  # every agent ends its own episode
        deterministic=True,
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=max(1, config.training.save_freq // args.n_envs),  # SB3 counts vec-env calls
        save_path=str(model_dir / "checkpoints"),
        name_prefix="evader_model",
    )
    
    callbacks = CallbackList([eval_callback, checkpoint_callback])
    
    console.print("\n[bold green]Starting evader training...[/bold green]")
    model.learn(
        total_timesteps=args.timesteps * agents_per_env,  # --timesteps counts game steps
        callback=callbacks,
        progress_bar=True,
    )
    
    final_path = model_dir / "final" / "evader_model"
    final_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(final_path))
    console.print(f"\n[bold green]Training complete! Model saved to {final_path}[/bold green]")
    
    config.save(str(model_dir / "config.json"))
    
    env.close()
    eval_env.close()
    
    return model


def train_alternating(config: MultiAgentConfig, args: argparse.Namespace):
    """
    Train both pursuers and evaders with alternating phases.
    
    This creates a self-play dynamic where each side improves against the other.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{args.name}_selfplay{'_shared' if config.training.shared_policy else ''}_{timestamp}"
    
    log_dir = Path(config.log_dir) / run_name
    model_dir = Path(config.model_dir) / run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    
    console.print(f"\n[bold magenta]{'='*60}[/bold magenta]")
    console.print(f"[bold]Alternating Training (Self-Play): {run_name}[/bold]")
    console.print(f"[bold magenta]{'='*60}[/bold magenta]")
    console.print(f"Total timesteps: {args.timesteps:,}")
    console.print(f"Alternating every: {config.training.alternating_steps:,} steps")
    console.print(f"[bold magenta]{'='*60}[/bold magenta]\n")
    
    # Initialize both models
    pursuer_env, pursuer_eval_env, pursuer_agents = build_envs(config, args, "pursuers")
    evader_env, evader_eval_env, evader_agents = build_envs(config, args, "evaders")
    pursuer_eval_env.close()
    evader_eval_env.close()
    
    policy_kwargs = dict(
        net_arch=dict(
            pi=list(config.training.policy_layers),
            vf=list(config.training.value_layers),
        )
    )
    
    pursuer_model = PPO(
        "MlpPolicy",
        pursuer_env,
        verbose=0,
        learning_rate=config.training.learning_rate,
        n_steps=config.training.n_steps,
        batch_size=config.training.batch_size,
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(log_dir / "tensorboard_pursuers"),
        seed=args.seed,
    )
    
    evader_model = PPO(
        "MlpPolicy",
        evader_env,
        verbose=0,
        learning_rate=config.training.learning_rate,
        n_steps=config.training.n_steps,
        batch_size=config.training.batch_size,
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(log_dir / "tensorboard_evaders"),
        seed=args.seed,
    )
    
    # Alternating training loop
    total_steps = 0
    phase_steps = config.training.alternating_steps
    phase = 0
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Training...", total=args.timesteps)
        
        while total_steps < args.timesteps:
            if phase % 2 == 0:
                # Train pursuers
                console.print(f"\n[cyan]Phase {phase + 1}: Training PURSUERS[/cyan]")
                pursuer_model.learn(
                    total_timesteps=phase_steps * pursuer_agents,
                    reset_num_timesteps=False,
                    progress_bar=False,
                )
            else:
                # Train evaders
                console.print(f"\n[green]Phase {phase + 1}: Training EVADERS[/green]")
                evader_model.learn(
                    total_timesteps=phase_steps * evader_agents,
                    reset_num_timesteps=False,
                    progress_bar=False,
                )
            
            total_steps += phase_steps
            phase += 1
            progress.update(task, completed=total_steps)
            
            # Save checkpoints
            if phase % 4 == 0:  # Every 4 phases
                pursuer_model.save(str(model_dir / f"pursuer_phase_{phase}"))
                evader_model.save(str(model_dir / f"evader_phase_{phase}"))
    
    # Save final models
    pursuer_model.save(str(model_dir / "final" / "pursuer_model"))
    evader_model.save(str(model_dir / "final" / "evader_model"))
    config.save(str(model_dir / "config.json"))
    
    console.print(f"\n[bold green]Self-play training complete![/bold green]")
    console.print(f"Models saved to {model_dir}")
    
    pursuer_env.close()
    evader_env.close()
    
    return pursuer_model, evader_model


def main():
    parser = argparse.ArgumentParser(description="Train multi-agent pursuit-evasion")
    
    # Training mode
    parser.add_argument(
        "--mode", type=str, default="pursuers",
        choices=["pursuers", "evaders", "alternating"],
        help="Training mode: pursuers, evaders, or alternating (self-play)"
    )
    
    # Preset: "default" = TrainingConfig defaults, "quick" = short RL-mode pursuer run
    parser.add_argument(
        "--preset", type=str, default="default", choices=["default", "quick"],
        help="Training preset (quick = ~1.5M steps, small net, frequent eval)"
    )
    parser.add_argument(
        "--decision-mode", type=str, default=None, choices=["rl", "heuristic"],
        help="Pursuer decision mode: rl (policy picks guard/return/chase) or heuristic (decide_action)"
    )
    parser.add_argument(
        "--device", type=str, default="cpu",
        help="Torch device (cpu is fastest for these small MLPs; mps/cuda also accepted)"
    )
    
    parser.add_argument(
        "--shared-policy", action="store_true",
        help="Parameter sharing: one network that each agent runs on its own observation "
             "(src/shared_policy.py) instead of one network for the whole team"
    )
    parser.add_argument(
        "--team-reward-weight", type=float, default=None,
        help="Shared policy only: per-agent reward = (1-w)*own + w*team mean (default 0.5)"
    )
    
    # Training parameters (None = take from the config/preset)
    parser.add_argument("--timesteps", type=int, default=None, help="Total timesteps")
    parser.add_argument("--n-envs", type=int, default=None, help="Number of parallel environments")
    parser.add_argument("--name", type=str, default="multi_agent", help="Experiment name")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed for the network and the training games (game i gets seed + i)")
    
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
    if args.shared_policy:
        config.training.shared_policy = True
    if args.team_reward_weight is not None:
        config.training.shared_team_reward_weight = args.team_reward_weight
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
