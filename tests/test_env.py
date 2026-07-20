import os
import sys

import numpy as np
import pytest
import gymnasium as gym
from gymnasium.utils.env_checker import check_env


sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src"))
)

from baseline import HeuristicAgent, NearestTargetAgent
from env import ENV_ID, RobotCollectorEnv


INFO_KEYS = {
    "is_success",
    "active_targets",
    "objects_collected",
    "collision",
    "battery_depleted",
    "recharged",
    "scenario",
}


def test_gymnasium_compliance():
    env = gym.make(
        ENV_ID,
        grid_size=8,
        max_battery=40,
        num_targets=3,
        num_obstacles=6,
        require_recharge=False,
    )
    check_env(env.unwrapped)
    env.close()


def test_configurable_spaces_and_reset_info():
    env = RobotCollectorEnv(num_targets=2, num_obstacles=4, max_steps=25)
    obs, info = env.reset(seed=42)

    assert env.action_space.n == 7
    assert obs.shape == (75,)
    assert env.observation_space.contains(obs)
    assert int(env.obstacles.sum()) == 4
    assert info.keys() == INFO_KEYS
    assert info["active_targets"] == 2
    assert info["objects_collected"] == 0

    assert np.allclose(
        obs[3:5], env.charger_pos / (env.grid_size - 1)
    )
    obstacle_start = 5 + 3 * env.num_targets
    assert np.array_equal(
        obs[obstacle_start:], env.obstacles.astype(np.float32).ravel()
    )


def test_rgb_array_render_has_expected_shape():
    env = RobotCollectorEnv(render_mode="rgb_array")
    env.reset(seed=42)

    frame = env.render()

    assert frame.shape == (700, 640, 3)
    assert frame.dtype == np.uint8
    env.close()


def test_potential_shaping_uses_discount_factor():
    env = RobotCollectorEnv(
        num_targets=1,
        num_obstacles=0,
        reward_gamma=0.9,
    )
    env.reset()
    potentials = iter([10.0, 5.0])
    env._get_potential = lambda *args: next(potentials)

    _, reward, terminated, truncated, _ = env.step(6)

    assert reward == pytest.approx(-0.7 + 0.9 * 5.0 - 10.0)
    assert not terminated
    assert not truncated


def test_invalid_reward_gamma_is_rejected():
    with pytest.raises(ValueError, match="reward_gamma"):
        RobotCollectorEnv(reward_gamma=1.1)


def test_manual_collect_updates_state_and_info():
    env = RobotCollectorEnv(num_targets=1, num_obstacles=0)
    env.reset()
    env.robot_pos = env.target_positions[0].copy()

    _, reward, terminated, truncated, info = env.step(4)

    assert reward > 0
    assert not env.targets_active[0]
    assert not terminated
    assert not truncated
    assert info["active_targets"] == 0
    assert info["objects_collected"] == 1


def test_manual_recharge_updates_battery_and_info():
    env = RobotCollectorEnv(num_targets=1, num_obstacles=0)
    env.reset()
    env.battery = 10

    _, _, terminated, truncated, info = env.step(5)

    assert env.battery == env.max_battery
    assert info["recharged"] is True
    assert not terminated
    assert not truncated


def test_recharge_at_full_battery_is_invalid_and_costs_energy():
    env = RobotCollectorEnv(
        num_targets=1, num_obstacles=0, reward_gamma=1.0
    )
    env.reset()

    _, reward, terminated, truncated, info = env.step(5)

    assert env.battery == env.max_battery - 1
    assert info["recharged"] is False
    assert reward < -5.0
    assert not terminated
    assert not truncated


def test_collision_is_reported():
    env = RobotCollectorEnv(num_targets=1, num_obstacles=0)
    env.reset()
    start = env.robot_pos.copy()

    _, reward, _, _, info = env.step(0)

    assert np.array_equal(env.robot_pos, start)
    assert reward < -0.2
    assert info["collision"] is True


def test_battery_depletion_is_reported():
    env = RobotCollectorEnv(max_battery=1, num_targets=1, num_obstacles=0)
    env.reset()

    _, _, terminated, truncated, info = env.step(6)

    assert terminated
    assert not truncated
    assert info["battery_depleted"] is True
    assert info["is_success"] is False


def test_time_limit_truncates_episode():
    env = RobotCollectorEnv(
        max_battery=10,
        num_targets=1,
        num_obstacles=0,
        max_steps=2,
    )
    env.reset()

    env.step(6)
    _, _, terminated, truncated, _ = env.step(6)

    assert not terminated
    assert truncated


def test_invalid_action_raises_value_error():
    env = RobotCollectorEnv()
    env.reset()

    with pytest.raises(ValueError, match="invalid action"):
        env.step(7)


def test_nearest_target_baseline_selects_closest_path_without_energy_check():
    env = RobotCollectorEnv(
        num_targets=2,
        num_obstacles=0,
        require_recharge=False,
    )
    env.reset()
    env.robot_pos = np.array([4, 4], dtype=np.int32)
    env.target_positions = [
        np.array([4, 5], dtype=np.int32),
        np.array([7, 7], dtype=np.int32),
    ]
    env.targets_active = [True, True]

    action = NearestTargetAgent(env).get_action()

    assert action == 3


def test_heuristic_agent_completes_fixed_scenario():
    env = RobotCollectorEnv(
        grid_size=8,
        max_battery=24,
        num_targets=3,
        num_obstacles=8,
        max_steps=60,
    )
    agent = HeuristicAgent(env)
    env.reset(seed=42)

    terminated = False
    truncated = False
    recharge_count = 0
    while not (terminated or truncated):
        action = agent.get_action()
        _, _, terminated, truncated, info = env.step(action)
        recharge_count += int(info["recharged"])

    assert terminated
    assert not truncated
    assert info["is_success"] is True
    assert info["objects_collected"] == 3
    assert recharge_count >= 1
