"""
Multi-Agent Configuration
=========================
Configuration for multi-pursuer, multi-evader pursuit-evasion with stations.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Tuple
import json
import yaml
from pathlib import Path


@dataclass
class ArenaConfig:
    """Arena/playfield parameters."""
    radius: float = 80.0                    # Spacious arena
    capture_radius: float = 2.5             # Generous capture reach for pursuers
    station_capture_radius: float = 3.0     # Distance for evader to capture station
    dt: float = 0.1                         # Time step
    max_steps: int = 1500                   # 2.5 minutes max episode


@dataclass
class StationConfig:
    """Station/base configuration."""
    num_stations: int = 2                   # Number of stations to guard
    station_radius: float = 5.0             # Physical size of station (evader goal)
    pursuers_per_station: int = 2           # Pursuers guarding each station
    min_station_separation: float = 60.0    # Stations placed far apart (opposite sides)
    spawn_radius_from_center: float = 0.5   # Station spawn range (fraction of arena)
    capture_time: float = 2.0              # Time evader must stay at station to capture (2s = 20 steps)


@dataclass
class PursuerConfig:
    """Pursuer agent parameters."""
    max_speed: float = 12.0                 # Faster than evaders to allow interception
    turn_rate_deg: float = 200.0            # More agile for tighter turns
    
    # Radar system
    radar_range: float = 40.0               # Wider detection for earlier reaction
    radar_fov_deg: float = 360.0            # Field of view (360 = omnidirectional)
    
    # Communication
    comm_range: float = 60.0                # Longer comms so all pursuers can coordinate
    
    # Battery
    battery_capacity: float = 100.0
    battery_drain_rate: float = 0.10        # Less drain — pursuers need endurance
    battery_recharge_rate: float = 0.8      # Faster recharge at station
    
    # Behavior thresholds
    return_to_base_battery: float = 15.0    # Lower threshold — stay in fight longer
    intercept_priority_distance: float = 40.0  # Evader within this distance of an active station counts as a threat

    # Guard patrol behavior
    guard_patrol_radius: float = 7.0        # Tighter patrol perimeter around station
    guard_patrol_speed: float = 0.5         # Patrol speed as fraction of max
    max_chase_distance: float = 18.0        # Don't chase too far from station
    max_time_away_from_station: float = 6.0 # Seconds before forcing return

    # Decision-making
    decision_mode: str = "rl"               # "rl": policy picks guard/return/chase; "heuristic": decide_action() state machine
    hard_battery_override: bool = True      # In rl mode, force 'return' when battery < return_to_base_battery

    # Claim arbitration (post-decision, RL decisions only — never applied to decide_action()):
    # overlap on one evader is allowed unless it leaves a threatening evader unclaimed;
    # then the weaker claimant is redirected to it.
    claim_arbitration: bool = True
    claim_redirect_range: float = 30.0      # Only redirect to an unclaimed threat within this distance of the pursuer


@dataclass
class EvaderConfig:
    """Smart evader agent parameters."""
    num_evaders: int = 3                    # Number of evaders in flock
    max_speed: float = 12.5                 # Faster than pursuers — hard to catch
    turn_rate_deg: float = 600.0            # Extremely agile — can juke pursuers
    
    # Flock formation
    flock_separation: float = 3.0           # Preferred distance between evaders
    flock_cohesion: float = 0.5             # Cohesion strength
    flock_alignment: float = 0.3            # Alignment strength
    
    # Sensing
    detection_range: float = 50.0           # Wider early warning of pursuers
    comm_range: float = 35.0                # Better communication range
    
    # Mission
    goal_attraction: float = 0.9            # Strong bias toward attacking stations
    
    # Decoy behavior
    decoy_sacrifice_threshold: float = 0.4  # More willing to sacrifice for the team


@dataclass
class FlockConfig:
    """Flock coordination parameters."""
    formation_type: str = "wedge"           # wedge, line, diamond
    formation_spacing: float = 4.0          # Distance between evaders in formation
    leader_rotation: bool = True            # Rotate leader role
    
    # Communication protocol
    threat_broadcast_delay: float = 0.2     # Unused: pursuer radio delay is comms.threat_delay
    decoy_assignment_method: str = "nearest"  # nearest, random, designated


@dataclass
class CommsConfig:
    """
    Simulated radio between agents (src/comms.py, a broker on the game clock).

    Pursuer threat reports always travel through the broker. These switches
    decide whether anyone can use them:
    - sensing "full": pursuers see every evader's true position (the original game).
      "radar": a pursuer only knows evaders on its own radar (kept 2 s after
      losing sight) plus, when enabled, its teammates' radio reports.
    - enabled: pursuers read their inbox. The heuristic acts on reports, and the
      pursuer observation gains 6 numbers (28 to 34): for each of the 3 evader
      slots, whether it came from the radio and how old it is.
    """
    enabled: bool = False
    sensing: str = "full"                   # "full" or "radar"
    threat_delay: float = 0.2               # seconds from publish to readable
    threat_ttl: float = 1.0                 # seconds a report stays readable
    drop_prob: float = 0.0                  # chance each receiver loses a report
    flock_ttl: float = 0.3                  # evader flock messages (read the same step)


@dataclass
class PursuerRewardConfig:
    """Reward shaping for pursuer RL policy."""
    # Terminal
    capture_evader: float = 20.0            # Moderate capture reward
    all_evaders_escaped: float = -20.0
    evader_reached_goal: float = -25.0      # Harsh penalty for losing a station
    timeout: float = -3.0                   # Lighter timeout penalty (surviving is ok)
    
    # Shaping
    closing_distance: float = 0.3           # Reduced — don't chase blindly across map
    radar_detection_bonus: float = 0.3      # Reward spotting threats early
    return_to_station_bonus: float = 3.0    # Strong incentive to get back
    coordination_bonus: float = 0.5         # Reward for good team coordination
    patrol_zone_bonus: float = 0.05         # Lighter patrol zone reward
    
    # Penalties
    time_penalty: float = -0.005
    return_in_zone_penalty: float = 0.0     # Per-step penalty for choosing 'return' while already in the patrol zone (rl mode)
    leave_station_unguarded: float = -4.0   # Severe penalty for leaving station open
    too_far_from_station: float = -0.15     # Penalty for straying beyond patrol zone
    low_battery_penalty: float = -0.1


@dataclass
class EvaderRewardConfig:
    """Reward shaping for evader RL policy."""
    # Terminal
    reach_goal: float = 40.0                # Big reward — capturing stations is the mission
    captured: float = -12.0                 # Moderate penalty — learn to dodge but still take risks
    timeout: float = 3.0                    # Surviving is ok but attacking is better
    
    # Shaping  
    progress_to_goal: float = 2.0           # Strong pull toward stations
    evasion_success: float = 0.6            # Reward dodging pursuers at close range
    decoy_sacrifice: float = 10.0           # Big reward when sacrifice helps team
    station_pressure_bonus: float = 0.5     # Reward for being near/pressuring station
    
    # Penalties
    time_penalty: float = -0.02             # Punish wasting time — be aggressive
    flock_separation_penalty: float = -0.03 # Light — allow splitting for multi-prong attacks
    detected_penalty: float = -0.01         # Slight penalty — be aware of pursuers


@dataclass
class TrainingConfig:
    """Training hyperparameters for multi-agent setup."""
    # Timesteps
    total_timesteps: int = 5_000_000        # More training needed
    n_envs: int = 8
    
    # MAPPO (src/mappo.py): every agent of a team runs one shared LSTM policy on its own
    # observation; during training a centralized critic sees the whole game.
    n_steps: int = 400                      # game steps per game per update
    num_minibatches: int = 16
    n_epochs: int = 5
    chunk_len: int = 16                     # the LSTM is trained on chunks of this many steps
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 1.0
    max_grad_norm: float = 10.0
    learning_rate: float = 5e-4
    
    # Network
    policy_layers: Tuple[int, ...] = (128, 128)   # actor MLP, before the LSTM
    value_layers: Tuple[int, ...] = (256, 256)    # centralized critic
    lstm_hidden: int = 64                   # actor memory size
    use_lstm: bool = True                   # False = memoryless actor (MLP only)
    
    # Checkpointing (counted in game steps over all games)
    eval_freq: int = 50_000
    eval_episodes: int = 10
    save_freq: int = 200_000
    
    # Self-play (train_multi.py --mode alternating)
    alternating_steps: int = 100_000        # game steps before switching team

    # Per-agent reward = (1 - w) * own + w * team mean. 0 = individual, 1 = pure team reward.
    team_reward_weight: float = 0.5


@dataclass
class MultiAgentConfig:
    """Master configuration for multi-agent pursuit-evasion."""
    arena: ArenaConfig = field(default_factory=ArenaConfig)
    station: StationConfig = field(default_factory=StationConfig)
    pursuer: PursuerConfig = field(default_factory=PursuerConfig)
    evader: EvaderConfig = field(default_factory=EvaderConfig)
    flock: FlockConfig = field(default_factory=FlockConfig)
    comms: CommsConfig = field(default_factory=CommsConfig)
    pursuer_rewards: PursuerRewardConfig = field(default_factory=PursuerRewardConfig)
    evader_rewards: EvaderRewardConfig = field(default_factory=EvaderRewardConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    
    # Experiment tracking
    experiment_name: str = "multi_agent_pursuit"
    log_dir: str = "logs"
    model_dir: str = "models"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)
    
    def save(self, path: str):
        """Save configuration to file."""
        path = Path(path)
        data = self.to_dict()
        
        if path.suffix == ".json":
            with open(path, "w") as f:
                json.dump(data, f, indent=2)
        elif path.suffix in (".yaml", ".yml"):
            with open(path, "w") as f:
                yaml.dump(data, f, default_flow_style=False)
        else:
            raise ValueError(f"Unsupported format: {path.suffix}")
    
    @classmethod
    def load(cls, path: str) -> "MultiAgentConfig":
        """Load configuration from file."""
        path = Path(path)
        
        if path.suffix == ".json":
            with open(path) as f:
                data = json.load(f)
        elif path.suffix in (".yaml", ".yml"):
            with open(path) as f:
                data = yaml.safe_load(f)
        else:
            raise ValueError(f"Unsupported format: {path.suffix}")
        return cls.from_dict(data)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MultiAgentConfig":
        """Inverse of to_dict()."""
        return cls(
            arena=ArenaConfig(**data.get("arena", {})),
            station=StationConfig(**data.get("station", {})),
            pursuer=PursuerConfig(**data.get("pursuer", {})),
            evader=EvaderConfig(**data.get("evader", {})),
            flock=FlockConfig(**data.get("flock", {})),
            comms=CommsConfig(**data.get("comms", {})),
            pursuer_rewards=PursuerRewardConfig(**data.get("pursuer_rewards", {})),
            evader_rewards=EvaderRewardConfig(**data.get("evader_rewards", {})),
            training=TrainingConfig(**{k: v for k, v in data.get("training", {}).items()
                                       if k in TrainingConfig.__dataclass_fields__}),
            experiment_name=data.get("experiment_name", "multi_agent_pursuit"),
            log_dir=data.get("log_dir", "logs"),
            model_dir=data.get("model_dir", "models"),
        )


def get_default_multi_config() -> MultiAgentConfig:
    """Standard multi-agent configuration."""
    return MultiAgentConfig()


def get_quick_pursuer_training_config() -> MultiAgentConfig:
    """
    Shortest reasonable pursuer training run for the RL decision mode.

    ~1.5M game steps with 8 parallel games, MAPPO settings from TrainingConfig.
    """
    cfg = MultiAgentConfig()
    cfg.pursuer.decision_mode = "rl"

    # Scenario: with the default 600 deg/s evader turn rate no pursuer strategy ever captures
    # (0.00 captures/episode measured), so parking on the station is the rational optimum.
    # Matching the pursuer's 200 deg/s makes captures feasible (~2/episode for a threat-chaser).
    cfg.evader.turn_rate_deg = 200.0

    # Reward table tuned against the v1 collapse (98% 'return', parked stalemate, 0 captures):
    r = cfg.pursuer_rewards
    r.timeout = -40.0               # per pursuer; a 1500-step stalemate now costs more than a lost station (~-36)
    r.closing_distance = 1.0        # chase shaping ~0.1-0.5/step near station, was ~0.03 (below patrol bonus)
    r.patrol_zone_bonus = 0.01      # parking earned +75/episode at 0.05; now +15
    r.return_in_zone_penalty = -0.02  # 'return' while parked nets negative; 'guard' while parked nets +0.01

    t = cfg.training
    t.total_timesteps = 1_500_000
    t.n_envs = 8
    t.eval_freq = 100_000
    t.eval_episodes = 10
    t.save_freq = 250_000
    return cfg




def add_comms_args(parser) -> None:
    """Command-line switches for the simulated radio (shared by the simulators and train_multi.py)."""
    g = parser.add_argument_group("radio (src/comms.py)")
    g.add_argument("--comms", action="store_true",
                   help="Pursuers read radio reports (34-number pursuer observation)")
    g.add_argument("--sensing", choices=["full", "radar"], default=None,
                   help="full: pursuers see every evader; radar: own radar plus radio only")
    g.add_argument("--comms-delay", type=float, default=None, help="Radio delay in seconds (default 0.2)")
    g.add_argument("--comms-loss", type=float, default=None, help="Chance each report is lost (default 0)")


def apply_comms_args(config: "MultiAgentConfig", args) -> "MultiAgentConfig":
    if getattr(args, "comms", False):
        config.comms.enabled = True
    if getattr(args, "sensing", None) is not None:
        config.comms.sensing = args.sensing
    if getattr(args, "comms_delay", None) is not None:
        config.comms.threat_delay = args.comms_delay
    if getattr(args, "comms_loss", None) is not None:
        config.comms.drop_prob = args.comms_loss
    return config
