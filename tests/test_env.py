import sys
import os

# Add src to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

import gymnasium as gym
from env import RobotCollectorEnv
from baseline import HeuristicAgent

def test_gym_compliance():
    print("Testing Gymnasium compliance...")
    env = RobotCollectorEnv(grid_size=8, max_battery=40, num_targets=3, num_obstacles=6)
    
    obs, info = env.reset()
    assert obs.shape == env.observation_space.shape, f"Obs shape mismatch: {obs.shape} != {env.observation_space.shape}"
    
    print("Running random steps...")
    for _ in range(20):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            env.reset()
            
    print("Gymnasium environment checks passed successfully!")

def test_heuristic_agent():
    print("Testing Heuristic agent...")
    env = RobotCollectorEnv(grid_size=8, max_battery=40, num_targets=3, num_obstacles=6)
    agent = HeuristicAgent(env)
    
    obs, info = env.reset(seed=42)
    done = False
    total_reward = 0
    steps = 0
    
    print("Running one episode with Heuristic agent...")
    while not done and steps < 100:
        action = agent.get_action()
        obs, reward, term, trunc, info = env.step(action)
        total_reward += reward
        done = term or trunc
        steps += 1
        print(f"Step {steps} | Action {action} | Battery {env.battery} | Reward {reward} | Active Targets {info['active_targets']}")
        
    print(f"Heuristic agent completed episode in {steps} steps with total reward {total_reward:.1f}")

if __name__ == "__main__":
    test_gym_compliance()
    test_heuristic_agent()
