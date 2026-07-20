import os
import sys

import numpy as np
import pytest


sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src"))
)

from baseline import HeuristicAgent
from env import RobotCollectorEnv


def map_signature(env):
    return (
        tuple(map(tuple, env.target_positions)),
        env.obstacles.tobytes(),
    )


def run_heuristic_episode(env, seed):
    agent = HeuristicAgent(env)
    env.reset(seed=seed)
    terminated = False
    truncated = False
    recharge_count = 0
    while not (terminated or truncated):
        _, _, terminated, truncated, info = env.step(agent.get_action())
        recharge_count += int(info["recharged"])
    return info, recharge_count


@pytest.mark.parametrize(
    ("scenario", "targets_random", "obstacles_random"),
    [
        ("fixed", False, False),
        ("random_targets", True, False),
        ("random_all", True, True),
    ],
)
def test_official_scenario_flags(
    scenario, targets_random, obstacles_random
):
    env = RobotCollectorEnv(scenario=scenario)
    assert env.randomize_targets is targets_random
    assert env.randomize_obstacles is obstacles_random


def test_invalid_scenario_is_rejected():
    with pytest.raises(ValueError, match="scenario must be one of"):
        RobotCollectorEnv(scenario="unknown")


@pytest.mark.parametrize("scenario", ["random_targets", "random_all"])
def test_same_seed_reproduces_the_same_map(scenario):
    env = RobotCollectorEnv(scenario=scenario)
    env.reset(seed=2026)
    first = map_signature(env)
    env.reset(seed=2026)
    second = map_signature(env)
    assert first == second


def test_random_targets_change_targets_but_keep_obstacles():
    env = RobotCollectorEnv(scenario="random_targets")
    signatures = []
    obstacle_signatures = []
    for seed in range(10):
        env.reset(seed=seed)
        targets, obstacles = map_signature(env)
        signatures.append(targets)
        obstacle_signatures.append(obstacles)

    assert len(set(signatures)) > 1
    assert len(set(obstacle_signatures)) == 1


def test_random_all_changes_targets_and_obstacles():
    env = RobotCollectorEnv(scenario="random_all")
    target_signatures = []
    obstacle_signatures = []
    for seed in range(10):
        env.reset(seed=seed)
        targets, obstacles = map_signature(env)
        target_signatures.append(targets)
        obstacle_signatures.append(obstacles)

    assert len(set(target_signatures)) > 1
    assert len(set(obstacle_signatures)) > 1


@pytest.mark.parametrize("scenario", ["random_targets", "random_all"])
def test_generated_maps_are_valid_reachable_and_energy_feasible(scenario):
    env = RobotCollectorEnv(scenario=scenario)
    for seed in range(100):
        obs, _ = env.reset(seed=seed)
        targets = [tuple(position) for position in env.target_positions]

        assert env.observation_space.contains(obs)
        assert int(env.obstacles.sum()) == env.num_obstacles
        assert len(targets) == len(set(targets)) == env.num_targets
        assert tuple(env.charger_pos) not in targets

        for target in env.target_positions:
            assert env.obstacles[tuple(target)] == 0
            distance = env._shortest_path_distance(
                env.charger_pos, target
            )
            assert distance is not None
            assert 2 * distance + 1 <= env.max_battery - 1

        assert env._minimum_mission_cost(
            env.target_positions, env.obstacles
        ) >= env.max_battery


@pytest.mark.parametrize(
    "scenario", ["fixed", "random_targets", "random_all"]
)
def test_baseline_succeeds_and_recharges_in_all_scenarios(scenario):
    env = RobotCollectorEnv(scenario=scenario)
    for seed in range(20):
        info, recharge_count = run_heuristic_episode(env, seed)
        assert info["is_success"] is True
        assert info["battery_depleted"] is False
        assert recharge_count >= 1


def test_recharge_with_last_energy_unit_is_allowed():
    env = RobotCollectorEnv(num_targets=1, num_obstacles=0)
    env.reset()
    env.battery = 1

    _, _, terminated, truncated, info = env.step(5)

    assert env.battery == env.max_battery
    assert info["recharged"] is True
    assert info["battery_depleted"] is False
    assert not terminated
    assert not truncated
