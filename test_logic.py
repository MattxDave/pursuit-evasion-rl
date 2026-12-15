#!/usr/bin/env python3
"""
Logic Validation & Diagnostic Tool
==================================
Comprehensive test suite to validate pursuer and evader logic.

Run this to check for bugs in:
- State machine transitions
- Radar detection and communication
- Flocking behavior
- Station capture mechanics
- Reward calculations
"""

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.multi_config import get_default_multi_config, get_quick_pursuer_training_config
from src.multi_agents import (
    Station, SmartPursuer, SmartEvader, FlockController,
    PursuerState, EvaderRole
)
from src.multi_environment import (
    MultiAgentPursuitEnv,
    PURSUER_MODE_GUARD, PURSUER_MODE_RETURN, PURSUER_MODE_CHASE_FIRST,
    PURSUER_NUM_MODES, PURSUER_NUM_NUDGE_BINS,
)
from src.geometry import unit_vector


class LogicValidator:
    """Validates game logic and reports issues."""
    
    def __init__(self):
        self.errors = []
        self.warnings = []
        self.passed = []
    
    def assert_true(self, condition: bool, test_name: str, message: str = ""):
        """Check condition and record result."""
        if condition:
            self.passed.append(f"✓ {test_name}")
        else:
            self.errors.append(f"✗ {test_name}: {message}")
    
    def print_report(self):
        """Print validation report."""
        print("\n" + "="*70)
        print("  LOGIC VALIDATION REPORT")
        print("="*70)
        
        if self.passed:
            print(f"\n✓ PASSED ({len(self.passed)} tests):")
            for p in self.passed:
                print(f"  {p}")
        
        if self.warnings:
            print(f"\n⚠ WARNINGS ({len(self.warnings)}):")
            for w in self.warnings:
                print(f"  {w}")
        
        if self.errors:
            print(f"\n✗ ERRORS ({len(self.errors)}):")
            for e in self.errors:
                print(f"  {e}")
        
        print("\n" + "="*70)
        if self.errors:
            print("  RESULT: FAILED - Fix errors before training!")
        elif self.warnings:
            print("  RESULT: PASSED WITH WARNINGS")
        else:
            print("  RESULT: ALL TESTS PASSED ✓")
        print("="*70 + "\n")
        
        return len(self.errors) == 0


def test_pursuer_state_machine():
    """Test pursuer state transitions."""
    print("\n[Testing Pursuer State Machine...]")
    v = LogicValidator()
    
    # Create a pursuer
    p = SmartPursuer(
        pursuer_id=0,
        position=np.array([0.0, 0.0]),
        max_speed=10.0,
        battery_capacity=100.0,
        return_threshold=20.0
    )
    p.assigned_station = 0
    
    # Test 1: Initial state
    v.assert_true(
        p.state == PursuerState.GUARDING,
        "Initial state is GUARDING",
        f"Got {p.state}"
    )
    
    # Test 2: Battery-based state transition
    p.battery = 15.0  # Below threshold
    p.state = PursuerState.INTERCEPTING
    
    # Create minimal environment for decide_action
    station = Station(station_id=0, position=np.array([0.0, 0.0]))
    evader = SmartEvader(
        evader_id=0,
        position=np.array([5.0, 0.0]),
        goal=np.array([10.0, 0.0]),
        max_speed=8.0
    )
    
    action, target = p.decide_action([station], [evader], [p], 0.0)
    v.assert_true(
        action == 'return' or p.battery >= p.return_threshold,
        "Low battery forces return action",
        f"Action: {action}, Battery: {p.battery}"
    )
    
    # Test 3: State reset
    p.reset(np.array([0.0, 0.0]), 0)
    v.assert_true(
        p.state == PursuerState.GUARDING,
        "Reset returns to GUARDING state",
        f"Got {p.state}"
    )
    v.assert_true(
        p.battery == p.battery_capacity,
        "Reset restores full battery",
        f"Got {p.battery}"
    )
    
    # Test 4: Partner assignment
    p2 = SmartPursuer(pursuer_id=1, position=np.array([2.0, 0.0]))
    p2.assigned_station = 0
    p.partner_id = 1
    p2.partner_id = 0
    
    v.assert_true(
        p.partner_id == p2.pursuer_id and p2.partner_id == p.pursuer_id,
        "Partner assignment is mutual",
        "Partner IDs don't match"
    )
    
    return v


def test_radar_system():
    """Test radar detection and communication."""
    print("\n[Testing Radar & Communication...]")
    v = LogicValidator()
    
    # Create pursuer with limited radar range
    p1 = SmartPursuer(
        pursuer_id=0,
        position=np.array([0.0, 0.0]),
        radar_range=10.0,
        comm_range=20.0
    )
    
    # Create evaders at various distances
    evader_in_range = SmartEvader(
        evader_id=0,
        position=np.array([5.0, 0.0]),
        goal=np.array([10.0, 0.0]),
        max_speed=8.0
    )
    evader_out_of_range = SmartEvader(
        evader_id=1,
        position=np.array([20.0, 0.0]),
        goal=np.array([30.0, 0.0]),
        max_speed=8.0
    )
    evader_captured = SmartEvader(
        evader_id=2,
        position=np.array([3.0, 0.0]),
        goal=np.array([10.0, 0.0]),
        max_speed=8.0
    )
    evader_captured.is_captured = True
    
    evaders = [evader_in_range, evader_out_of_range, evader_captured]
    
    # Test radar scan
    contacts = p1.scan_radar(evaders, 0.0)
    
    v.assert_true(
        len(contacts) == 1 and contacts[0].evader_id == 0,
        "Radar detects only in-range, non-captured evaders",
        f"Detected {len(contacts)} contacts"
    )
    
    # Test contact storage
    v.assert_true(
        0 in p1.radar_contacts and 1 not in p1.radar_contacts,
        "Radar contacts stored correctly",
        f"Contacts: {list(p1.radar_contacts.keys())}"
    )
    
    # Test threat broadcasting
    p2 = SmartPursuer(pursuer_id=1, position=np.array([5.0, 0.0]), comm_range=20.0)
    messages = p1.broadcast_threat(contacts[0], [p1, p2])
    
    v.assert_true(
        len(messages) == 1 and p2.received_messages,
        "Threat broadcast reaches nearby pursuers",
        f"Sent {len(messages)} messages, p2 has {len(p2.received_messages)} messages"
    )
    
    # Test stale contact removal
    old_time = 3.0  # 3 seconds later
    contacts = p1.scan_radar(evaders, old_time)
    v.assert_true(
        len(p1.radar_contacts) <= 1,
        "Stale contacts are removed",
        f"Still have {len(p1.radar_contacts)} contacts"
    )
    
    return v


def test_station_capture():
    """Test station capture mechanics."""
    print("\n[Testing Station Capture Mechanics...]")
    v = LogicValidator()
    
    station = Station(
        station_id=0,
        position=np.array([0.0, 0.0]),
        radius=5.0
    )
    
    # Test 1: Initial state
    v.assert_true(
        station.is_active and station.capture_progress == 0.0,
        "Station starts active with no capture progress",
        f"Active: {station.is_active}, Progress: {station.capture_progress}"
    )
    
    # Test 2: Evader entering capture zone
    evader_pos = np.array([2.0, 0.0])  # Inside 5m radius
    is_in_zone = station.is_in_capture_zone(evader_pos)
    
    v.assert_true(
        is_in_zone,
        "Evader within radius is in capture zone",
        f"Distance: {np.linalg.norm(evader_pos)}"
    )
    
    # Test 3: Capture progress accumulation
    station.update_capture(True, 0, dt=0.1, capture_time=2.0)  # 2 second capture time
    expected_progress = 0.1 / 2.0  # dt / capture_time
    
    v.assert_true(
        abs(station.capture_progress - expected_progress) < 0.01,
        "Capture progress accumulates correctly",
        f"Expected {expected_progress}, got {station.capture_progress}"
    )
    
    # Test 4: Full capture
    for _ in range(25):  # 2.5 seconds worth of updates
        station.update_capture(True, 0, dt=0.1, capture_time=2.0)
    
    v.assert_true(
        not station.is_active and station.capture_progress >= 1.0,
        "Station is captured after sufficient time",
        f"Active: {station.is_active}, Progress: {station.capture_progress}"
    )
    
    # Test 5: Progress decay when evader leaves
    station2 = Station(station_id=1, position=np.array([10.0, 0.0]))
    station2.capture_progress = 0.5
    station2.update_capture(False, None, dt=0.1, capture_time=2.0)
    
    v.assert_true(
        station2.capture_progress < 0.5,
        "Capture progress decays when evader leaves",
        f"Progress: {station2.capture_progress}"
    )
    
    return v


def test_evader_flocking():
    """Test evader flocking behavior."""
    print("\n[Testing Evader Flocking...]")
    v = LogicValidator()
    
    # Create flock
    evaders = [
        SmartEvader(0, position=np.array([0.0, 0.0]), goal=np.array([50.0, 0.0]), max_speed=8.0),
        SmartEvader(1, position=np.array([3.0, 2.0]), goal=np.array([50.0, 0.0]), max_speed=8.0),
        SmartEvader(2, position=np.array([3.0, -2.0]), goal=np.array([50.0, 0.0]), max_speed=8.0),
    ]
    
    flock = FlockController(evaders, formation_type="wedge", formation_spacing=4.0)
    
    # Test 1: Leader assignment
    v.assert_true(
        evaders[0].role == EvaderRole.LEADER,
        "First evader is assigned as LEADER",
        f"Got {evaders[0].role}"
    )
    
    # Test 2: Formation position calculation
    leader_pos = np.array([10.0, 10.0])
    leader_heading = np.array([1.0, 0.0])
    positions = flock.get_formation_positions(leader_pos, leader_heading)
    
    v.assert_true(
        len(positions) == len(evaders),
        "Formation has position for each evader",
        f"Got {len(positions)} positions for {len(evaders)} evaders"
    )
    
    # Test 3: Wedge formation geometry
    # Leader at front, others behind in V shape
    if len(positions) >= 3:
        v.assert_true(
            np.allclose(positions[0], leader_pos),
            "Leader position is first in formation",
            f"Leader at {positions[0]}, expected {leader_pos}"
        )
        
        # Check that followers are behind leader
        follower1_offset = positions[1] - leader_pos
        follower2_offset = positions[2] - leader_pos
        
        v.assert_true(
            follower1_offset[0] < 0 and follower2_offset[0] < 0,
            "Followers are positioned behind leader",
            f"Offsets: {follower1_offset}, {follower2_offset}"
        )
    
    # Test 4: Decoy assignment
    available = [e for e in evaders if e.role == EvaderRole.FOLLOWER]
    if available:
        decoy_id = flock.assign_decoy(np.array([1.0, 0.0]))
        v.assert_true(
            decoy_id is not None and evaders[decoy_id].role == EvaderRole.DECOY,
            "Decoy assignment changes role to DECOY",
            f"Decoy ID: {decoy_id}, Role: {evaders[decoy_id].role if decoy_id else 'N/A'}"
        )
    
    return v


def test_evader_movement():
    """Test evader movement and evasion."""
    print("\n[Testing Evader Movement...]")
    v = LogicValidator()
    
    evader = SmartEvader(
        evader_id=0,
        position=np.array([0.0, 0.0]),
        goal=np.array([50.0, 0.0]),
        max_speed=10.0
    )
    
    # Test 1: Initial heading toward goal
    initial_heading = evader.heading
    expected_heading = unit_vector(np.array([50.0, 0.0]) - np.array([0.0, 0.0]))
    
    v.assert_true(
        np.allclose(initial_heading, expected_heading),
        "Initial heading points toward goal",
        f"Heading: {initial_heading}, expected: {expected_heading}"
    )
    
    # Test 2: Step updates position
    initial_pos = evader.position.copy()
    action = np.array([1.0, 0.0, 0.0])  # Full throttle, no heading change
    
    evader.step(action, [evader], dt=0.1)
    
    v.assert_true(
        not np.allclose(evader.position, initial_pos),
        "Step updates evader position",
        f"Position unchanged: {evader.position}"
    )
    
    # Test 3: Speed calculation
    expected_speed = 10.0  # max_speed * throttle
    v.assert_true(
        abs(evader.actual_speed - expected_speed) < 0.1,
        "Speed matches throttle setting",
        f"Speed: {evader.actual_speed}, expected: {expected_speed}"
    )
    
    # Test 4: Evasion force
    evader2 = SmartEvader(
        evader_id=1,
        position=np.array([0.0, 0.0]),
        goal=np.array([50.0, 0.0]),
        max_speed=10.0
    )
    
    # Add detected pursuer
    evader2.detected_pursuers[0] = np.array([10.0, 0.0])  # Pursuer to the right
    evasion = evader2.compute_evasion_force()
    
    # Evasion should point away from pursuer (to the left, negative x)
    v.assert_true(
        evasion[0] < 0,
        "Evasion force points away from pursuer",
        f"Evasion: {evasion}"
    )
    
    return v


def test_pursuer_movement():
    """Test pursuer movement and interception."""
    print("\n[Testing Pursuer Movement...]")
    v = LogicValidator()
    
    pursuer = SmartPursuer(
        pursuer_id=0,
        position=np.array([0.0, 0.0]),
        max_speed=10.0,
        battery_capacity=100.0,
        battery_drain_rate=0.2
    )
    
    # Create target evader
    evader = SmartEvader(
        evader_id=0,
        position=np.array([20.0, 0.0]),
        goal=np.array([50.0, 0.0]),
        max_speed=8.0
    )
    evader.velocity = np.array([8.0, 0.0])  # Moving right
    
    # Test 1: Intercept heading calculation
    intercept_heading = pursuer.compute_intercept_heading(
        evader.position, evader.velocity, pursuer.max_speed
    )
    
    v.assert_true(
        intercept_heading[0] > 0,  # Should point generally toward evader
        "Intercept heading points toward target",
        f"Heading: {intercept_heading}"
    )
    
    # Test 2: Battery drain
    initial_battery = pursuer.battery
    action = np.array([1.0, 0.0])  # Full throttle
    
    pursuer.step(action, evader, None, dt=0.1)
    
    v.assert_true(
        pursuer.battery < initial_battery,
        "Battery drains during movement",
        f"Battery: {pursuer.battery}, initial: {initial_battery}"
    )
    
    # Test 3: Speed limiting by battery (factor 0.4 when depleted)
    pursuer_low_battery = SmartPursuer(
        pursuer_id=1,
        position=np.array([0.0, 0.0]),
        max_speed=10.0,
        battery=10.0,  # Very low (10%)
        battery_capacity=100.0,
    )
    
    pursuer_low_battery.step(action, evader, None, dt=0.1)
    expected_max_speed = 10.0 * max(0.4, 0.1)  # min 40% when depleted
    
    v.assert_true(
        pursuer_low_battery.actual_speed <= expected_max_speed + 0.1,
        "Low battery limits speed",
        f"Speed: {pursuer_low_battery.actual_speed}, max allowed: {expected_max_speed}"
    )
    
    return v


def test_environment_integration():
    """Test full environment integration."""
    print("\n[Testing Environment Integration...]")
    v = LogicValidator()
    
    config = get_default_multi_config()
    config.station.num_stations = 2
    config.evader.num_evaders = 3
    
    env = MultiAgentPursuitEnv(config=config)
    obs, info = env.reset(seed=42)
    
    # Test 1: Correct agent counts
    expected_pursuers = config.station.num_stations * config.station.pursuers_per_station
    v.assert_true(
        len(env.pursuers) == expected_pursuers and len(env.evaders) == config.evader.num_evaders,
        "Environment creates correct number of agents",
        f"Pursuers: {len(env.pursuers)} (exp {expected_pursuers}), "
        f"Evaders: {len(env.evaders)} (exp {config.evader.num_evaders})"
    )
    
    # Test 2: Observation shapes
    v.assert_true(
        obs['pursuers'].shape == (env.num_pursuers, 28) and
        obs['evaders'].shape == (env.num_evaders, 40),
        "Observation shapes match expected dimensions",
        f"Pursuer obs: {obs['pursuers'].shape}, Evader obs: {obs['evaders'].shape}"
    )
    
    # Test 3: Step execution (actions valid for whichever decision mode is configured)
    action = {
        'pursuers': env.action_space['pursuers'].sample(),
        'evaders': np.ones((env.num_evaders, 3)) * 0.5
    }
    
    obs, rewards, terminated, truncated, info = env.step(action)
    
    v.assert_true(
        'pursuers' in rewards and 'evaders' in rewards,
        "Step returns rewards for both teams",
        f"Rewards: {list(rewards.keys())}"
    )
    
    # Test 4: Episode can run
    steps = 0
    max_steps = 10
    done = False
    
    while not done and steps < max_steps:
        obs, rewards, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        steps += 1
    
    v.assert_true(
        steps > 0,
        "Environment can run multiple steps",
        f"Ran {steps} steps"
    )
    
    env.close()
    return v


def test_rl_decision_mode():
    """Test the RL-chosen pursuer mode path and the heuristic fallback."""
    print("\n[Testing RL Decision Mode...]")
    v = LogicValidator()
    
    config = get_default_multi_config()
    config.pursuer.decision_mode = "rl"
    env = MultiAgentPursuitEnv(config=config)
    obs, _ = env.reset(seed=7)
    n = env.num_pursuers
    
    # Test 1: Action space shape
    space = env.action_space['pursuers']
    v.assert_true(
        space.__class__.__name__ == "MultiDiscrete" and
        tuple(space.nvec.shape) == (n, 2) and
        (space.nvec == [PURSUER_NUM_MODES, PURSUER_NUM_NUDGE_BINS]).all(),
        "RL mode exposes MultiDiscrete [modes, nudge_bins] per pursuer",
        f"Got {space}"
    )
    
    # Test 2: chase_1 targets the nearest evader (same order as the observation)
    p0 = env.pursuers[0]
    expected_id = min(
        (e for e in env.evaders if not e.is_captured),
        key=lambda e: np.linalg.norm(e.position - p0.position)
    ).evader_id  # nearest at decision time, before anyone moves
    act = np.tile([PURSUER_MODE_CHASE_FIRST, 2], (n, 1))
    _, _, _, _, info = env.step({'pursuers': act, 'evaders': None})
    v.assert_true(
        p0.state == PursuerState.INTERCEPTING and info['pursuer_decision'] == 'rl',
        "chase_1 sets INTERCEPTING via the RL path",
        f"State {p0.state}, decision {info['pursuer_decision']}"
    )
    v.assert_true(
        p0.target_evader_id == expected_id,
        "chase_1 target is the nearest evader",
        f"Target {p0.target_evader_id}, expected {expected_id}"
    )
    
    # Test 3: return and guard
    _, _, _, _, info = env.step({'pursuers': np.tile([PURSUER_MODE_RETURN, 2], (n, 1)), 'evaders': None})
    v.assert_true(
        all(s == 'RETURNING' for s in info['pursuer_states']),
        "return mode sets RETURNING",
        f"States {info['pursuer_states']}"
    )
    _, _, _, _, info = env.step({'pursuers': np.tile([PURSUER_MODE_GUARD, 2], (n, 1)), 'evaders': None})
    v.assert_true(
        all(s == 'GUARDING' for s in info['pursuer_states']) and
        all(p.target_evader_id is None for p in env.pursuers),
        "guard mode sets GUARDING and clears target",
        f"States {info['pursuer_states']}"
    )
    
    # Test 4: empty chase slot falls back to guard
    for e in env.evaders[1:]:
        e.is_captured = True
    _, _, _, _, info = env.step({'pursuers': np.tile([PURSUER_MODE_CHASE_FIRST + 2, 2], (n, 1)), 'evaders': None})
    v.assert_true(
        all(s == 'GUARDING' for s in info['pursuer_states']),
        "chase_3 with only one evader falls back to GUARDING",
        f"States {info['pursuer_states']}"
    )
    for e in env.evaders[1:]:
        e.is_captured = False
    
    # Test 5: low battery overrides a chase decision
    for p in env.pursuers:
        p.battery = p.return_threshold - 1.0
    _, _, _, _, info = env.step({'pursuers': np.tile([PURSUER_MODE_CHASE_FIRST, 2], (n, 1)), 'evaders': None})
    # Pursuers already inside the station radius auto-switch to RECHARGING in step()
    v.assert_true(
        all(s in ('RETURNING', 'RECHARGING') for s in info['pursuer_states']),
        "Low battery forces RETURNING (or RECHARGING at station) despite chase action",
        f"States {info['pursuer_states']}"
    )
    
    # Test 6: no pursuer actions -> heuristic decide_action still runs
    _, _, _, _, info = env.step({'pursuers': None, 'evaders': None})
    v.assert_true(
        info['pursuer_decision'] == 'heuristic',
        "Missing pursuer actions fall back to decide_action()",
        f"Decision {info['pursuer_decision']}"
    )
    
    # Test 7: own-state one-hot and capture progress are in the observation
    obs = env._get_observations()['pursuers']
    onehot = obs[:, 23:27]
    v.assert_true(
        obs.shape[1] == 28 and np.allclose(onehot.sum(axis=1), 1.0),
        "Observation carries a valid own-state one-hot",
        f"Rows: {onehot.tolist()}"
    )
    env.close()
    
    # Test 8: heuristic mode keeps the legacy Box space and state machine
    config_h = get_default_multi_config()
    config_h.pursuer.decision_mode = "heuristic"
    env_h = MultiAgentPursuitEnv(config=config_h)
    env_h.reset(seed=7)
    _, _, _, _, info = env_h.step({'pursuers': np.ones((n, 2)) * 0.5, 'evaders': None})
    v.assert_true(
        env_h.action_space['pursuers'].__class__.__name__ == "Box" and
        info['pursuer_decision'] == 'heuristic',
        "Heuristic mode keeps Box actions and decide_action()",
        f"Space {env_h.action_space['pursuers'].__class__.__name__}, decision {info['pursuer_decision']}"
    )
    env_h.close()
    
    return v


def _arbitration_layout(decision_mode: str = "rl", arbitration: bool = True) -> MultiAgentPursuitEnv:
    """
    Fixed layout for claim-arbitration tests (2 stations, 4 pursuers, 3 evaders):
      station 0 at (0,0) guarded by pursuers 0,1; station 1 at (60,0) guarded by 2,3
      p0 (5,0)  p1 (10,0)  p2 (55,0)  p3 (65,0)
      evader A (15,0) is a threat to station 0; B and C are placed per test.
    """
    config = get_default_multi_config()
    config.pursuer.decision_mode = decision_mode
    config.pursuer.claim_arbitration = arbitration
    env = MultiAgentPursuitEnv(config=config)
    env.reset(seed=11)
    env.stations[0].position = np.array([0.0, 0.0], dtype=np.float32)
    env.stations[1].position = np.array([60.0, 0.0], dtype=np.float32)
    for p, pos in zip(env.pursuers, [(5.0, 0.0), (10.0, 0.0), (55.0, 0.0), (65.0, 0.0)]):
        p.position = np.array(pos, dtype=np.float32)
        p.velocity = np.zeros(2, dtype=np.float32)
        p.set_decision(PursuerState.GUARDING)
    for e in env.evaders:
        e.velocity = np.zeros(2, dtype=np.float32)
        e.is_captured = False
        e.chasing_pursuers.clear()
    env.evaders[0].position = np.array([15.0, 0.0], dtype=np.float32)
    return env


def _place(env, idx, pos):
    env.evaders[idx].position = np.array(pos, dtype=np.float32)


def test_claim_arbitration():
    """Test the post-decision claim arbitration rule."""
    print("\n[Testing Claim Arbitration...]")
    v = LogicValidator()
    A, B, C = 0, 1, 2
    FAR_1, FAR_2 = (0.0, -70.0), (30.0, -70.0)  # > 40 m from both stations: not threats
    
    # Case 1: overlap allowed when no other evader is threatening
    env = _arbitration_layout()
    _place(env, B, FAR_1); _place(env, C, FAR_2)
    env._commit_intercept(env.pursuers[0], A); env._commit_intercept(env.pursuers[1], A)
    n = env._arbitrate_pursuer_claims()
    v.assert_true(
        n == 0 and env.pursuers[0].target_evader_id == A and env.pursuers[1].target_evader_id == A,
        "Two pursuers may chase the same evader when nothing else threatens",
        f"redirects={n}, targets={[p.target_evader_id for p in env.pursuers[:2]]}"
    )
    v.assert_true(
        len(env._threatening_evaders()) == 1,
        "Only the evader near a station counts as threatening",
        f"threats={[e.evader_id for e in env._threatening_evaders()]}"
    )
    
    # Case 2: weaker claimant redirected to an unclaimed threat within range
    env = _arbitration_layout()
    _place(env, B, (5.0, 20.0)); _place(env, C, FAR_2)   # B: 20 m from station 0, ~21 m from p1
    env._commit_intercept(env.pursuers[0], A); env._commit_intercept(env.pursuers[1], A)
    n = env._arbitrate_pursuer_claims()
    p0, p1 = env.pursuers[0], env.pursuers[1]
    # p1 is 5 m from A, p0 is 10 m: p1 holds the stronger claim, p0 is redirected
    v.assert_true(
        n == 1 and p0.target_evader_id == B and p1.target_evader_id == A,
        "Farther claimant is redirected to the unclaimed threat, closer one keeps the target",
        f"redirects={n}, p0->{p0.target_evader_id}, p1->{p1.target_evader_id}"
    )
    v.assert_true(
        p0.pursuer_id not in env.evaders[A].chasing_pursuers and
        p0.pursuer_id in env.evaders[B].chasing_pursuers and
        p0.state == PursuerState.INTERCEPTING,
        "Redirect updates the evaders' chasing lists",
        f"A chased by {env.evaders[A].chasing_pursuers}, B chased by {env.evaders[B].chasing_pursuers}"
    )
    
    # Case 3: no redirection when overlap is the only option (other threat already claimed)
    env = _arbitration_layout()
    _place(env, B, (5.0, 20.0)); _place(env, C, FAR_2)
    env._commit_intercept(env.pursuers[0], A); env._commit_intercept(env.pursuers[1], A)
    env._commit_intercept(env.pursuers[2], B)
    n = env._arbitrate_pursuer_claims()
    v.assert_true(
        n == 0 and [p.target_evader_id for p in env.pursuers[:3]] == [A, A, B],
        "No redirection when every threat already has a claim",
        f"redirects={n}, targets={[p.target_evader_id for p in env.pursuers]}"
    )
    
    # Case 4: unclaimed threat beyond claim_redirect_range -> treated as no alternative
    env = _arbitration_layout()
    _place(env, B, (-25.0, 25.0)); _place(env, C, FAR_2)  # 35 m from station 0 (threat), >30 m from p0/p1
    env._commit_intercept(env.pursuers[0], A); env._commit_intercept(env.pursuers[1], A)
    n = env._arbitrate_pursuer_claims()
    v.assert_true(
        n == 0 and env.pursuers[0].target_evader_id == A and env.pursuers[1].target_evader_id == A,
        "Threat beyond the redirect range does not trigger a redirect",
        f"redirects={n}, targets={[p.target_evader_id for p in env.pursuers[:2]]}"
    )
    
    # Case 5: heuristic mode through step() — decide_action's numerical-superiority branch
    # makes all four pursuers pick A and B is an unclaimed threat in range, yet arbitration
    # must NOT run: it is gated to RL decisions so decide_action's hunt tactic is untouched.
    env = _arbitration_layout(decision_mode="heuristic")
    _place(env, B, (10.0, 25.0)); env.evaders[C].is_captured = True
    _, _, _, _, info = env.step({'pursuers': None, 'evaders': None})
    targets = [p.target_evader_id for p in env.pursuers]
    v.assert_true(
        info['pursuer_decision'] == 'heuristic' and info['pursuer_redirects'] == 0 and
        targets == [A, A, A, A],
        "Heuristic mode: arbitration does not run even with an in-range unclaimed threat",
        f"redirects={info['pursuer_redirects']}, targets={targets}"
    )
    
    # Case 5b: rl-configured env stepped without pursuer actions falls back to decide_action,
    # so arbitration must stay off there too.
    env = _arbitration_layout(decision_mode="rl")
    _place(env, B, (10.0, 25.0)); env.evaders[C].is_captured = True
    _, _, _, _, info = env.step({'pursuers': None, 'evaders': None})
    v.assert_true(
        info['pursuer_decision'] == 'heuristic' and info['pursuer_redirects'] == 0,
        "Arbitration stays off when decide_action() is the fallback in rl mode",
        f"decision={info['pursuer_decision']}, redirects={info['pursuer_redirects']}"
    )
    
    # Case 6: rl mode through step() — every pursuer chooses chase_1 (nearest = A)
    env = _arbitration_layout(decision_mode="rl")
    _place(env, B, (10.0, 25.0)); env.evaders[C].is_captured = True
    act = np.tile([PURSUER_MODE_CHASE_FIRST, 2], (env.num_pursuers, 1))
    _, _, _, _, info = env.step({'pursuers': act, 'evaders': None})
    targets = [p.target_evader_id for p in env.pursuers]
    v.assert_true(
        info['pursuer_decision'] == 'rl' and info['pursuer_redirects'] == 1 and
        targets == [B, A, A, A],
        "RL mode: in-range weaker claimant redirected after the policy decision",
        f"redirects={info['pursuer_redirects']}, targets={targets}"
    )
    
    # Case 7: flag off leaves overlap untouched
    env = _arbitration_layout(decision_mode="rl", arbitration=False)
    _place(env, B, (10.0, 25.0)); env.evaders[C].is_captured = True
    _, _, _, _, info = env.step({'pursuers': act, 'evaders': None})
    v.assert_true(
        info['pursuer_redirects'] == 0 and all(p.target_evader_id == A for p in env.pursuers),
        "claim_arbitration=False disables redirection",
        f"targets={[p.target_evader_id for p in env.pursuers]}"
    )
    env.close()
    
    return v


def test_reward_fixes():
    """Test timeout, station-loss sign, and the return-in-zone penalty."""
    print("\n[Testing Reward Fixes...]")
    v = LogicValidator()
    
    config = get_quick_pursuer_training_config()
    env = MultiAgentPursuitEnv(config=config)
    env.reset(seed=5)
    n = env.num_pursuers
    p_cfg = config.pursuer_rewards
    
    # Test 1: losing a station is a penalty, not a reward
    pr, _ = env._compute_rewards([], [0], True)
    v.assert_true(
        (pr < 0).all(),
        "Station loss penalizes every pursuer",
        f"Rewards {pr}"
    )
    
    # Test 2: timeout penalty applied on truncation only
    pr_t, er_t = env._compute_rewards([], [], False, True)
    pr_n, _ = env._compute_rewards([], [], False, False)
    v.assert_true(
        np.allclose(pr_t - pr_n, p_cfg.timeout) and
        np.allclose(er_t.sum() - env._compute_rewards([], [], False, False)[1].sum(),
                    config.evader_rewards.timeout * env.num_evaders),
        "Timeout penalty applied to pursuers (and evader timeout to evaders) on truncation",
        f"pursuer delta {pr_t - pr_n}, expected {p_cfg.timeout}"
    )
    
    # Test 3: timeout actually reaches step() output when max_steps is hit
    env.step_count = env.arena_cfg.max_steps - 1
    _, rewards, term, trunc, _ = env.step({'pursuers': np.tile([PURSUER_MODE_GUARD, 2], (n, 1)), 'evaders': None})
    v.assert_true(
        trunc and (not term) and (rewards['pursuers'] < p_cfg.timeout / 2).all(),
        "step() applies the timeout penalty at max_steps",
        f"trunc={trunc}, term={term}, rewards={rewards['pursuers']}"
    )
    
    # Test 4: 'return' while parked earns less than 'guard' while parked
    env.reset(seed=5)
    for p in env.pursuers:  # park everyone on their station, full battery
        p.position = env.stations[p.assigned_station].position.copy()
        p.battery = p.battery_capacity
    _, r_guard, _, _, _ = env.step({'pursuers': np.tile([PURSUER_MODE_GUARD, 2], (n, 1)), 'evaders': None})
    env.reset(seed=5)
    for p in env.pursuers:
        p.position = env.stations[p.assigned_station].position.copy()
        p.battery = p.battery_capacity
    _, r_return, _, _, _ = env.step({'pursuers': np.tile([PURSUER_MODE_RETURN, 2], (n, 1)), 'evaders': None})
    v.assert_true(
        (r_return['pursuers'] < r_guard['pursuers']).all() and p_cfg.return_in_zone_penalty < 0,
        "Choosing 'return' while inside the patrol zone earns less than 'guard'",
        f"guard {r_guard['pursuers']}, return {r_return['pursuers']}"
    )
    
    # Test 5: quick preset ordering — timeout costs more than a lost station per pursuer
    station_loss_per_pursuer = p_cfg.evader_reached_goal / n - 3.0 * 10  # terminal share + ~capture-progress penalties
    v.assert_true(
        p_cfg.timeout < station_loss_per_pursuer and p_cfg.closing_distance > 10 * p_cfg.patrol_zone_bonus,
        "Quick preset: timeout dearer than station loss, chase shaping >> patrol bonus",
        f"timeout {p_cfg.timeout}, station loss ~{station_loss_per_pursuer:.1f}, "
        f"closing {p_cfg.closing_distance}, patrol {p_cfg.patrol_zone_bonus}"
    )
    env.close()
    return v


def test_reward_trace_fixes():
    """Regressions for the guard patrol sign, one-shot radar bonus, and threat-aware chase shaping."""
    print("\n[Testing Guard Patrol / Radar One-Shot / Threat Chase...]")
    v = LogicValidator()
    config = get_quick_pursuer_training_config()
    p_cfg = config.pursuer_rewards
    
    # Test 1: scripted guard orbits the patrol ring instead of running away or collapsing
    env = MultiAgentPursuitEnv(config=config)
    env.reset(seed=1000)
    n = env.num_pursuers
    dists = np.zeros((n, 300))
    for k in range(300):
        env.step({'pursuers': np.tile([PURSUER_MODE_GUARD, 2], (n, 1)), 'evaders': None})
        for i, p in enumerate(env.pursuers):
            dists[i, k] = np.linalg.norm(p.position - env.stations[p.assigned_station].position)
    settled = dists[:, 100:].mean(axis=1)
    r = env.pursuer_cfg.guard_patrol_radius
    v.assert_true(
        ((settled > r - 2.0) & (settled < r + 2.5)).all() and dists.max() < 3 * r,
        "Guard mode orbits near the patrol radius for every pursuer",
        f"settled mean dists {settled.round(1)}, max {dists.max():.1f}, radius {r}"
    )
    
    # Test 2: radar detection bonus is paid once per evader per episode
    env.reset(seed=3)
    p0 = env.pursuers[0]
    st = env.stations[p0.assigned_station]
    p0.position = st.position.copy()
    for e in env.evaders:
        e.position = st.position + np.array([200.0, 0.0], dtype=np.float32)  # out of radar range
    env.evaders[0].position = st.position + np.array([10.0, 0.0], dtype=np.float32)  # one contact
    def radar_part():
        full, _ = env._compute_rewards([], [], False)
        saved = p_cfg.radar_detection_bonus; p_cfg.radar_detection_bonus = 0.0
        without, _ = env._compute_rewards([], [], False)
        p_cfg.radar_detection_bonus = saved
        return float((full - without)[0])
    act = np.tile([PURSUER_MODE_GUARD, 2], (n, 1))
    env.step({'pursuers': act, 'evaders': None}); first = radar_part()
    env.evaders[0].position = p0.position + np.array([10.0, 0.0], dtype=np.float32)  # keep in range
    env.step({'pursuers': act, 'evaders': None}); second = radar_part()
    v.assert_true(
        abs(first - p_cfg.radar_detection_bonus) < 1e-6 and abs(second) < 1e-6,
        "Radar bonus paid on first contact only, not every step",
        f"first step {first:.3f}, second step {second:.3f}, config {p_cfg.radar_detection_bonus}"
    )
    
    # Test 3: chasing a threat far from station is rewarded and exempt from too-far penalties;
    #         chasing a non-threat far from station is penalized and unrewarded.
    def chase_terms(evader_offset_from_station, pursuer_offset_from_station):
        env.reset(seed=3)
        p = env.pursuers[0]; s0 = env.stations[p.assigned_station]
        for e in env.evaders:
            e.position = s0.position + np.array([300.0, 300.0], dtype=np.float32)
        target = env.evaders[0]
        target.position = s0.position + np.array(evader_offset_from_station, dtype=np.float32)
        p.position = s0.position + np.array(pursuer_offset_from_station, dtype=np.float32)
        p.set_decision(PursuerState.INTERCEPTING, target.evader_id)
        full, _ = env._compute_rewards([], [], False)
        parts = {}
        for f in ("closing_distance", "too_far_from_station"):
            saved = getattr(p_cfg, f); setattr(p_cfg, f, 0.0)
            r_, _ = env._compute_rewards([], [], False); setattr(p_cfg, f, saved)
            parts[f] = float((full - r_)[0])
        return parts
    threat = chase_terms((30.0, 0.0), (25.0, 0.0))      # evader 30 m from station (< 40 = threat)
    non_threat = chase_terms((60.0, 0.0), (25.0, 0.0))  # evader 60 m from station (not a threat)
    v.assert_true(
        threat["closing_distance"] > 0 and abs(threat["too_far_from_station"]) < 1e-9,
        "Chasing a threat 25 m out: closing reward paid, no too-far penalty",
        f"{threat}"
    )
    v.assert_true(
        abs(non_threat["closing_distance"]) < 1e-9 and non_threat["too_far_from_station"] < 0,
        "Chasing a non-threat 25 m out: no closing reward, too-far penalty applies",
        f"{non_threat}"
    )
    env.close()
    return v


def test_visuals_smoke():
    """Render frames through the shared TacticalRenderer on the Agg backend; nothing may raise."""
    print("\n[Testing Visuals (headless render)...]")
    v = LogicValidator()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.tactical_viz import TacticalRenderer
    
    config = get_quick_pursuer_training_config()
    env = MultiAgentPursuitEnv(config=config)
    env.reset(seed=3)
    renderer = TacticalRenderer(env)
    fig, (ax_main, ax_log, ax_legend) = plt.subplots(1, 3, figsize=(12, 5))
    n = env.num_pursuers
    try:
        modes = [PURSUER_MODE_GUARD, PURSUER_MODE_CHASE_FIRST, PURSUER_MODE_RETURN]
        for k in range(45):
            act = np.tile([modes[(k // 15) % 3], 2], (n, 1))  # exercise every body shape + mode-change pulse
            _, _, term, trunc, info = env.step({'pursuers': act, 'evaders': None})
            renderer.observe(info)
            renderer.draw_arena(ax_main)
            renderer.draw_event_log(ax_log)
            renderer.draw_legend(ax_legend)
            fig.canvas.draw()
            if term or trunc:
                break
        rgba = np.asarray(fig.canvas.buffer_rgba())
        v.assert_true(
            rgba.ndim == 3 and rgba.shape[2] == 4 and rgba[..., :3].std() > 0,
            "Renderer draws 45 frames headlessly and produces a non-blank image",
            f"shape {rgba.shape}"
        )
        v.assert_true(
            len(renderer.log.events) >= 2 and any("→" in e[1] for e in renderer.log.events),
            "Mode changes are logged as events",
            f"events {[e[1] for e in renderer.log.events]}"
        )

        # Radio overlay under radar-only sensing: draws, logs radio lines, counts traffic
        cfg = get_quick_pursuer_training_config()
        cfg.comms.enabled = True
        cfg.comms.sensing = "radar"
        cenv = MultiAgentPursuitEnv(config=cfg)
        cenv.reset(seed=3)
        crend = TacticalRenderer(cenv, comms_overlay=True)
        lines_seen = 0
        for k in range(60):
            _, _, term, trunc, info = cenv.step({'pursuers': np.tile([PURSUER_MODE_CHASE_FIRST, 2], (n, 1)),
                                                 'evaders': None})
            crend.observe(info)
            crend.draw_arena(ax_main)
            lines_seen = max(lines_seen, sum(1 for l in ax_main.lines if l.get_linestyle() == '--'))
            crend.draw_legend(ax_legend)
            fig.canvas.draw()
            if term or trunc:
                break
        v.assert_true(lines_seen > 0 and cenv.bus.stats_for("pursuers/threats")["delivered"] > 0,
                      "Radio overlay draws in-flight messages as dashed lines",
                      f"dashed lines {lines_seen}")
        v.assert_true(any("->" in e[1] for e in crend.log.events),
                      "Radio reports that add information are logged",
                      f"events {[e[1] for e in crend.log.events]}")
    except Exception as exc:  # any drawing error is a test failure, not a crash
        v.errors.append(f"✗ Renderer raised: {type(exc).__name__}: {exc}")
    finally:
        plt.close(fig)
        env.close()
    return v


def test_edge_cases():
    """Test edge cases and potential bug scenarios."""
    print("\n[Testing Edge Cases...]")
    v = LogicValidator()
    
    # Edge case 1: Evader at exact same position as station
    station = Station(0, position=np.array([0.0, 0.0]))
    evader_pos = np.array([0.0, 0.0])
    
    v.assert_true(
        station.is_in_capture_zone(evader_pos),
        "Evader at exact station position is in capture zone",
        "Not detected as in zone"
    )
    
    # Edge case 2: Division by zero in evasion force
    evader = SmartEvader(0, position=np.array([0.0, 0.0]))
    evader.detected_pursuers[0] = np.array([0.0, 0.0])  # Same position
    
    try:
        evasion = evader.compute_evasion_force()
        v.passed.append("✓ Zero-distance pursuer handled gracefully")
    except Exception as e:
        v.errors.append(f"✗ Zero-distance pursuer causes error: {e}")
    
    # Edge case 3: Empty flock
    flock = FlockController([], formation_type="wedge")
    center = flock.get_flock_center()
    
    v.assert_true(
        np.allclose(center, np.zeros(2)),
        "Empty flock returns zero center",
        f"Got {center}"
    )
    
    # Edge case 4: Very large velocities
    evader2 = SmartEvader(1, position=np.array([0.0, 0.0]))
    evader2.velocity = np.array([1e6, 1e6])  # Extremely large
    
    try:
        speed = evader2.speed
        v.passed.append("✓ Large velocity handled")
    except Exception as e:
        v.errors.append(f"✗ Large velocity causes error: {e}")
    
    return v


def test_comms_broker():
    """SimPubSub: K. Mbale's demo scenarios on the game clock, plus delay, range, loss, copies."""
    print("\n[Testing Comms Broker...]")
    v = LogicValidator()
    from src.comms import SimPubSub

    # Demo 1 (client.py simple): fast reader every 0.05 s, slow reader every 0.4 s,
    # events 1 and 2 with ttl 0.25, event 3 at t=0.3 with ttl 2.0.
    bus = SimPubSub()
    fast, slow = bus.subscribe("EventBus", "fast"), bus.subscribe("EventBus", "slow")
    bus.publish("EventBus", "Event 1", now=0.0, ttl=0.25)
    bus.publish("EventBus", "Event 2", now=0.0, ttl=0.25)
    got_fast = [m.payload for m in fast.drain(0.05)]
    bus.publish("EventBus", "Event 3", now=0.30, ttl=2.0)
    got_fast += [m.payload for m in fast.drain(0.35)]
    got_slow = [m.payload for m in slow.drain(0.40)]
    v.assert_true(got_fast == ["Event 1", "Event 2", "Event 3"], "Fast reader gets events 1, 2 and 3", str(got_fast))
    v.assert_true(got_slow == ["Event 3"], "Slow reader only gets event 3 (1 and 2 expired)", str(got_slow))
    v.assert_true(bus.stats["expired"] == 2, "Two expiries counted", str(bus.stats))

    # Retained: late subscribers get the newest retained message until it expires
    bus = SimPubSub()
    bus.publish("stations/0/status", {"progress": 0.1}, now=0.0, ttl=0.5, retain=True)
    bus.publish("stations/0/status", {"progress": 0.3}, now=0.1, ttl=0.5, retain=True)
    late = bus.subscribe("stations/0/status", "late", now=0.3)
    msgs = late.drain(0.3)
    v.assert_true(len(msgs) == 1 and msgs[0].payload["progress"] == 0.3,
                  "Late subscriber gets the newest retained message")
    too_late = bus.subscribe("stations/0/status", "too_late", now=0.7)
    v.assert_true(too_late.drain(0.7) == [] and bus.retained("stations/0/status", 0.7) is None,
                  "Retained message expires (0.1 + 0.5 s)")

    # Delay + ttl on the game clock, with float steps of 0.1 (threat report timeline)
    bus = SimPubSub()
    rx = bus.subscribe("pursuers/threats", 1)
    t = 0.0
    for _ in range(10):
        t += 0.1                      # 0.9999999999999999, not 1.0
    bus.publish("pursuers/threats", {"evader_id": 2}, now=t, sender=0, delay=0.2, ttl=1.0)
    t += 0.1
    v.assert_true(rx.drain(t) == [] and len(rx) == 1, "Report unreadable at 1.1 s (still in flight)")
    t += 0.1
    v.assert_true(len(rx.drain(t)) == 1, "Report readable at 1.2 s on the accumulated float clock")
    probe = SimPubSub(); rp = probe.subscribe("x", 1)
    probe.publish("x", 1, now=1.0, delay=0.2, ttl=1.0)
    v.assert_true(len(rp.drain(1.2000000000000002)) == 1, "Report readable at 1.2 s")
    probe.publish("x", 2, now=1.0, delay=0.2, ttl=1.0)
    v.assert_true(len(rp.drain(2.1)) == 1, "Report still readable at 2.1 s")
    probe.publish("x", 3, now=1.0, delay=0.2, ttl=1.0)
    v.assert_true(rp.drain(2.2) == [] and len(rp) == 0, "Report gone at 2.2 s")
    msg = probe.subscribe("y", 1)
    probe.publish("y", 4, now=1.0, delay=0.2, ttl=1.0)
    m = msg.peek()[0]
    v.assert_true(np.isclose(m.age_fraction(1.2), 0.0) and np.isclose(m.age_fraction(1.7), 0.5),
                  "Age goes from 0 at delivery to 0.5 halfway to expiry")

    # Sender does not hear itself; range is checked against the reader's position
    bus = SimPubSub()
    a, b, c = (bus.subscribe("t", i) for i in range(3))
    n = bus.publish("t", "hi", now=0.0, sender=0, sender_pos=[0, 0], comm_range=10.0)
    v.assert_true(n == 2 and len(a) == 0, "Sender's own inbox is skipped")
    v.assert_true(len(b.drain(0.0, receiver_pos=np.array([5.0, 0.0]))) == 1, "Receiver in range gets it")
    v.assert_true(c.drain(0.0, receiver_pos=np.array([15.0, 0.0])) == [] and bus.stats["out_of_range"] == 1,
                  "Receiver out of range gets nothing")

    # Loss is repeatable with a seeded rng
    def lost_pattern(seed):
        bus = SimPubSub()
        ibs = [bus.subscribe("t", i) for i in range(5)]
        rng = np.random.default_rng(seed)
        for k in range(20):
            bus.publish("t", k, now=0.0, drop_prob=0.3, rng=rng)
        return [len(ib) for ib in ibs], bus.stats["lost"]
    v.assert_true(lost_pattern(7) == lost_pattern(7), "Same seed loses the same messages")
    lost = lost_pattern(7)[1]
    v.assert_true(10 <= lost <= 50, "Loss rate is near 30%", f"lost {lost} of 100")
    try:
        SimPubSub().publish("t", 1, now=0.0, drop_prob=0.5)
        v.assert_true(False, "Loss without an rng is refused")
    except ValueError:
        v.assert_true(True, "Loss without an rng is refused")

    # Payloads are copied: a reader changing its copy changes nobody else's
    bus = SimPubSub()
    r1, r2 = bus.subscribe("t", 1), bus.subscribe("t", 2)
    payload = {"pos": np.array([1.0, 2.0])}
    bus.publish("t", payload, now=0.0)
    payload["pos"][0] = 99.0
    m1 = r1.drain(0.0)[0]
    m1.payload["pos"][1] = -5.0
    m2 = r2.drain(0.0)[0]
    v.assert_true(np.allclose(m2.payload["pos"], [1.0, 2.0]), "Payloads are copied per receiver")

    # Events and reset
    ev = [e.kind for e in bus.pop_events()]
    v.assert_true(ev == ["sent", "delivered", "delivered"] and bus.pop_events() == [],
                  "Events are recorded once and popped", str(ev))
    bus.reset()
    v.assert_true(bus.subscribers("t") == [] and bus.stats["sent"] == 0, "Reset clears everything")
    return v


def _comms_env(enabled=True, sensing="radar", drop=0.0, decision="rl", n_stations=2):
    cfg = get_default_multi_config()
    cfg.comms.enabled = enabled
    cfg.comms.sensing = sensing
    cfg.comms.drop_prob = drop
    cfg.pursuer.decision_mode = decision
    cfg.station.num_stations = n_stations
    return MultiAgentPursuitEnv(cfg, train_pursuers=(decision == "rl"), train_evaders=False)


def test_comms_in_env():
    """Radio wired into the game: delays, observation block, radar-only sensing."""
    print("\n[Testing Comms In Environment...]")
    v = LogicValidator()
    from src.comms import KnownEvader
    from src.multi_environment import TOPIC_EVADER_FLOCK, TOPIC_PURSUER_THREATS

    # Default config: comms off, full sensing, 28 inputs, but messages already use the broker
    env = _comms_env(enabled=False, sensing="full", decision="heuristic")
    obs, _ = env.reset(seed=3)
    v.assert_true(obs["pursuers"].shape[1] == 28, "Comms off keeps the 28-number pursuer observation")
    v.assert_true(all(p.radio is not None for p in env.pursuers) and all(e.radio is not None for e in env.evaders),
                  "Every agent gets a radio link at reset")
    for _ in range(200):
        obs, r, term, trunc, info = env.step({})
        if term or trunc:
            break
    v.assert_true(info["comms_stats"]["sent"] > 0, "Threat and flock messages go through the broker",
                  str(info["comms_stats"]))

    # Comms on: 34 inputs; empty block when nothing is known
    env = _comms_env(enabled=True, sensing="radar")
    obs, _ = env.reset(seed=3)
    v.assert_true(obs["pursuers"].shape == (4, 34) and env.observation_space["pursuers"].shape == (4, 34),
                  "Comms on gives 34 inputs per pursuer")
    p0 = env.pursuers[0]
    p0.radar_contacts.clear()
    o = env._get_pursuer_observation(p0)
    v.assert_true(np.allclose(o[6:18], 0) and np.allclose(o[28:], 0),
                  "Radar-only pursuer that sees nothing has empty evader slots and radio block")

    # Radar-only: slots hold only evaders within radar range
    env = _comms_env(enabled=False, sensing="radar")
    env.reset(seed=3)
    p = env.pursuers[0]
    for e in env.evaders:
        e.position = p.position + np.array([70.0, 0.0], dtype=np.float32)
    env.evaders[1].position = p.position + np.array([10.0, 0.0], dtype=np.float32)
    p.radar_contacts.clear()
    p.scan_radar(env.evaders, env.current_time)
    known = env._nearest_evaders(p)
    v.assert_true([k.evader_id for k in known] == [1] and isinstance(known[0], KnownEvader),
                  "Radar-only pursuer knows only the evader on its radar", str([k.evader_id for k in known]))

    # A radio report becomes readable exactly 2 steps (0.2 s) later, then fills a slot flagged as radio
    env = _comms_env(enabled=True, sensing="radar")
    env.reset(seed=3)
    sender, receiver = env.pursuers[0], env.pursuers[1]
    receiver.position = sender.position + np.array([20.0, 0.0], dtype=np.float32)
    from src.multi_agents import RadarContact
    target = env.evaders[2]
    contact = RadarContact(evader_id=2, position=target.position.copy(), velocity=target.velocity.copy(),
                           distance=1.0, time_detected=env.current_time)
    sender.broadcast_threat(contact, env.pursuers, now=env.current_time)
    reads = []
    for k in range(3):
        env.current_time += env.arena_cfg.dt
        receiver.read_radio(env.current_time)
        reads.append(2 in receiver.radio_reports)
    v.assert_true(reads == [False, True, True], "Report is read 0.2 s after it was sent", str(reads))
    receiver.radar_contacts.pop(2, None)
    slots = env._nearest_evaders(receiver)
    rk = next((k for k in slots if k.evader_id == 2), None)
    v.assert_true(rk is not None and rk.from_radio and 0.0 < rk.age < 0.2,
                  "Radio report fills a slot, marked as radio, with a small age",
                  "" if rk is None else f"age {rk.age:.2f}")
    ages = []
    for k in range(9):
        env.current_time += env.arena_cfg.dt
        receiver.read_radio(env.current_time)
        rk = next((k for k in env._nearest_evaders(receiver) if k.evader_id == 2 and k.from_radio), None)
        ages.append(None if rk is None else round(rk.age, 2))
    v.assert_true(all(a is not None for a in ages[:7]) and ages[:7] == sorted(ages[:7]) and ages[-1] is None,
                  "Report age rises towards 1, then the report is forgotten", str(ages))

    # Same seed, same game, with 20% message loss and radar-only sensing
    def fingerprint(seed):
        env = _comms_env(enabled=True, sensing="radar", drop=0.2)
        obs, _ = env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        acc = 0.0
        for _ in range(300):
            obs, r, term, trunc, info = env.step({"pursuers": rng.integers(0, 5, size=(4, 2))})
            acc += float(obs["pursuers"].sum()) + float(r["pursuers"].sum())
            if term or trunc:
                break
        return acc, info["comms_stats"]
    a, b = fingerprint(5), fingerprint(5)
    v.assert_true(a == b and a[1]["lost"] > 0, "Same seed replays the same game and the same lost messages",
                  str(a[1]))

    # Viewer events only when asked for
    env = _comms_env(enabled=True, sensing="radar")
    env.reset(seed=1)
    _, _, _, _, info = env.step({"pursuers": np.zeros((4, 2), dtype=np.int64)})
    v.assert_true("comms" not in info, "No event list in training")
    env.bus.record_events = True
    kinds = set()
    for _ in range(40):
        _, _, term, trunc, info = env.step({"pursuers": np.zeros((4, 2), dtype=np.int64)})
        kinds |= {e.kind for e in info["comms"]}
        if term or trunc:
            break
    v.assert_true({"sent", "delivered"} <= kinds, "Viewer gets sent and delivered events", str(kinds))

    # Heuristic pursuers run under radar-only sensing with and without radio
    for enabled in (False, True):
        env = _comms_env(enabled=enabled, sensing="radar", decision="heuristic")
        env.reset(seed=2)
        ok = True
        try:
            for _ in range(300):
                _, _, term, trunc, _ = env.step({})
                if term or trunc:
                    break
        except Exception as ex:  # noqa: BLE001
            ok = False
            print(ex)
        v.assert_true(ok, f"Heuristic runs with radar-only sensing, comms {'on' if enabled else 'off'}")

    # MAPPO's team view picks up the 34-number observation
    from src.team_env import TeamEnv
    cfg = get_default_multi_config()
    cfg.comms.enabled = True
    cfg.comms.sensing = "radar"
    o = TeamEnv(cfg, team="pursuers").reset(seed=0)
    v.assert_true(o["obs"].shape == (4, 34), "Each pursuer's actor sees 34 inputs with comms on",
                  str(o["obs"].shape))
    return v


def test_mappo():
    """MAPPO with memory: shared LSTM actor, centralized critic (src/team_env.py, src/mappo.py)."""
    print("\n[Testing MAPPO...]")
    v = LogicValidator()
    import tempfile
    import torch
    from src.team_env import TeamEnv, make_games, blend_team_rewards, global_state_dim
    from src.mappo import (
        MAPPOTrainer, MappoSettings, TeamController, load_policy, evaluate,
    )

    # Reward blend: w=0 individual, w=1 team mean, 0.5 halfway
    own = np.array([4.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v.assert_true(np.allclose(blend_team_rewards(own, 0.0), own), "Blend w=0 keeps individual rewards")
    v.assert_true(np.allclose(blend_team_rewards(own, 1.0), 1.0), "Blend w=1 gives every agent the team mean")
    v.assert_true(np.allclose(blend_team_rewards(own, 0.5), [2.5, 0.5, 0.5, 0.5]), "Blend w=0.5 is halfway")
    v.assert_true(np.isclose(blend_team_rewards(own, 0.5).sum(), own.sum()),
                  "Blending keeps the team total unchanged")

    # TeamEnv: actor obs are the raw per-pursuer obs, rewards match the raw environment (w=0)
    cfg = get_quick_pursuer_training_config()
    team_env = TeamEnv(config=cfg, team="pursuers", team_reward_weight=0.0)
    raw_env = MultiAgentPursuitEnv(config=cfg, train_pursuers=True, train_evaders=False)
    t_obs = team_env.reset(seed=7)
    r_obs, _ = raw_env.reset(seed=7)
    n = raw_env.num_pursuers
    v.assert_true(t_obs["obs"].shape == (n, 28), "Pursuer actor obs is (agents, 28)", str(t_obs["obs"].shape))
    v.assert_true(np.allclose(t_obs["obs"], r_obs["pursuers"]), "Actor obs rows are the raw per-pursuer obs")
    gdim = global_state_dim(raw_env)
    v.assert_true(t_obs["state"].shape == (n, 28 + gdim), "Critic state is own obs + global state",
                  str(t_obs["state"].shape))
    v.assert_true(np.allclose(t_obs["state"][:, :28], t_obs["obs"]), "Critic state starts with the agent's own obs")
    # The critic knows where every evader is, even under radar-only sensing
    rcfg = get_quick_pursuer_training_config()
    rcfg.comms.sensing = "radar"
    rcfg.pursuer.radar_range = 1.0
    blind = TeamEnv(config=rcfg, team="pursuers")
    b_obs = blind.reset(seed=3)
    ev0 = 28 + 3 + 6 * n  # first evader block in the critic state
    v.assert_true(np.all(b_obs["obs"][:, 6:18] == 0.0) and np.any(b_obs["state"][:, ev0:ev0 + 2] != 0.0),
                  "With 1 m radar the actor sees no evaders but the critic does")
    rng = np.random.default_rng(0)
    match = True
    for _ in range(30):
        acts = rng.integers(0, [PURSUER_NUM_MODES, PURSUER_NUM_NUDGE_BINS], size=(n, 2))
        _, t_rew, _, _, t_info = team_env.step(acts)
        _, r_rew, _, _, _ = raw_env.step({'pursuers': acts, 'evaders': None})
        match &= bool(np.allclose(t_rew, r_rew['pursuers'], atol=1e-5))
        match &= bool(np.isclose(t_info['team_reward'], r_rew['pursuers'].sum(), atol=1e-4))
    v.assert_true(match, "TeamEnv per-agent rewards match the raw environment step for step")

    # Captured evaders: inactive, zero observation, zero reward afterwards
    ev_env = TeamEnv(config=cfg, team="evaders")
    ev_env.reset(seed=5)
    ev_env.multi_env.evaders[0].is_captured = True
    e_obs, e_rew, _, _, _ = ev_env.step(np.tile([1.0, 0.0, 0.0], (ev_env.n_agents, 1)))
    v.assert_true(e_obs["obs"].shape == (ev_env.n_agents, 40), "Evader actor obs is (agents, 40)")
    v.assert_true(np.all(e_obs["obs"][0] == 0.0) and e_rew[0] == 0.0 and not e_obs["active"][0],
                  "A captured evader is inactive, sees zeros and earns nothing")
    v.assert_true(np.any(e_obs["obs"][1] != 0.0) and e_obs["active"][1], "Free evaders stay active")

    # Parallel games: seeding, and every game ends and restarts on its own
    def first_obs(seed):
        g = make_games(cfg, "pursuers", n_games=2, seed=seed, use_subprocess=False)
        o = g.reset()["obs"]
        g.close()
        return o
    o_a, o_b, o_c = first_obs(11), first_obs(11), first_obs(12)
    v.assert_true(np.allclose(o_a, o_b), "Same seed gives identical starting games")
    v.assert_true(not np.allclose(o_a, o_c), "A different seed gives different games")
    v.assert_true(not np.allclose(o_a[0], o_a[1]), "Each game in a run gets its own seed")
    short = get_quick_pursuer_training_config()
    short.arena.max_steps = 6
    g = make_games(short, "pursuers", n_games=2, seed=3, use_subprocess=False)
    g.reset()
    ended = None
    for step in range(6):
        _, rew, done, infos = g.step(rng.integers(0, 2, size=(2, n, 2)))
        if done.any():
            ended = (done, infos)
            break
    v.assert_true(ended is not None and ended[0].all() and all("episode" in i for i in ended[1]),
                  "Games end at the time limit and report their episode")
    g.close()

    # A short training run: the update runs, the model saves, loads and plays
    torch.manual_seed(0)
    s = MappoSettings(n_steps=32, chunk_len=8, n_epochs=2, num_minibatches=2,
                      policy_layers=(32,), value_layers=(32,), lstm_hidden=16)
    g = make_games(cfg, "pursuers", n_games=2, seed=1, use_subprocess=False)
    trainer = MAPPOTrainer("pursuers", g.spec, s, seed=1, log=lambda m: None)
    before = [p.detach().clone() for p in trainer.policy.parameters()]
    trainer.learn(g, 64)
    g.close()
    v.assert_true(trainer.game_steps == 64 and trainer.updates == 1, "MAPPO collects 2 games x 32 steps per update",
                  f"steps {trainer.game_steps}, updates {trainer.updates}")
    changed = any(not torch.equal(a, b) for a, b in zip(before, trainer.policy.parameters()))
    v.assert_true(changed, "MAPPO update changes the actor and critic weights")
    from src.mappo import model_config
    with tempfile.TemporaryDirectory() as tmp:
        scen = get_quick_pursuer_training_config()
        scen.evader.num_evaders = 5
        scen.comms.sensing = "radar"
        path = trainer.policy.save(Path(tmp) / "pursuer_model", extra={"config": scen.to_dict()})
        policy = load_policy(path)
        back = model_config(path)
        no_cfg = model_config(trainer.policy.save(Path(tmp) / "plain" / "pursuer_model"))
    v.assert_true(back is not None and back.evader.num_evaders == 5 and back.comms.sensing == "radar",
                  "A saved model carries the scenario it was trained on")
    v.assert_true(no_cfg is None, "A model without a stored scenario gives None (simulators use the preset)")
    v.assert_true(path.suffix == ".pt" and policy.settings.lstm_hidden == 16, "Model saves and loads as .pt")
    ctrl = TeamController(policy)
    team_obs = r_obs["pursuers"]
    a1 = ctrl.act(team_obs)
    v.assert_true(a1.shape == (n, 2) and a1.dtype.kind == "i", "Controller gives one [mode, nudge] row per pursuer")
    # Memory: the same observation can give a different hidden state after a history
    h_first = ctrl._hc[0].clone()
    ctrl.act(team_obs)
    v.assert_true(not torch.allclose(h_first, ctrl._hc[0]), "Each pursuer's LSTM memory carries over between steps")
    ctrl.reset()
    ctrl.act(team_obs)
    v.assert_true(torch.allclose(h_first, ctrl._hc[0]), "reset() clears the memory for a new game")
    six = np.concatenate([team_obs, team_obs[:2]])
    v.assert_true(ctrl.act(six).shape == (6, 2), "The same network runs a team of 6 pursuers")
    try:
        load_policy(Path("old_model.zip"))
        old_rejected = False
    except ValueError:
        old_rejected = True
    v.assert_true(old_rejected, ".zip files are refused with a clear message")
    ecfg = get_quick_pursuer_training_config()
    ecfg.arena.max_steps = 20
    r = evaluate(policy, ecfg, "pursuers", [1])
    v.assert_true(r["length"] == 20 and np.isfinite(r["team_reward"]), "evaluate() plays a full game")

    # Memoryless variant still trains (for comparisons)
    s2 = MappoSettings(n_steps=16, n_epochs=1, num_minibatches=1, policy_layers=(16,),
                       value_layers=(16,), use_lstm=False)
    g = make_games(cfg, "evaders", n_games=1, seed=2, use_subprocess=False)
    t2 = MAPPOTrainer("evaders", g.spec, s2, seed=2, log=lambda m: None)
    t2.learn(g, 16)
    g.close()
    v.assert_true(t2.updates == 1, "MAPPO trains evaders (Box actions) without memory")
    return v


def run_all_tests():
    """Run all validation tests."""
    print("="*70)
    print("  MULTI-AGENT PURSUIT LOGIC VALIDATION")
    print("="*70)
    
    all_validators = []
    
    all_validators.append(test_pursuer_state_machine())
    all_validators.append(test_radar_system())
    all_validators.append(test_station_capture())
    all_validators.append(test_evader_flocking())
    all_validators.append(test_evader_movement())
    all_validators.append(test_pursuer_movement())
    all_validators.append(test_environment_integration())
    all_validators.append(test_rl_decision_mode())
    all_validators.append(test_claim_arbitration())
    all_validators.append(test_reward_fixes())
    all_validators.append(test_reward_trace_fixes())
    all_validators.append(test_visuals_smoke())
    all_validators.append(test_edge_cases())
    all_validators.append(test_mappo())
    all_validators.append(test_comms_broker())
    all_validators.append(test_comms_in_env())
    
    # Combine results
    combined = LogicValidator()
    for v in all_validators:
        combined.passed.extend(v.passed)
        combined.warnings.extend(v.warnings)
        combined.errors.extend(v.errors)
    
    success = combined.print_report()
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(run_all_tests())
