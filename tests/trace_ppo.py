import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from stable_baselines3 import PPO
from env import RobotCollectorEnv

env = RobotCollectorEnv(grid_size=8, max_battery=40, num_targets=3, num_obstacles=6)
model = PPO.load("models/ppo_seed_42")

obs, info = env.reset(seed=100)
done = False
steps = 0
print(f"Initial Robot Pos: {env.robot_pos} | Targets: {[t[:2] for t in env.targets if t[2]]}")

while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, term, trunc, info = env.step(action)
    done = term or trunc
    steps += 1
    action_name = ["UP", "DOWN", "LEFT", "RIGHT", "COLLECT", "RECHARGE", "WAIT"][action]
    print(f"Step {steps} | Action {action_name} | Robot Pos {env.robot_pos} | Battery {env.battery} | Reward {reward:.2f} | Active Targets {info['active_targets']}")
