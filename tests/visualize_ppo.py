import sys
import os
import time
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from stable_baselines3 import PPO
from env import RobotCollectorEnv

env = RobotCollectorEnv()
if os.path.exists("models/mvp_ppo.zip"):
    model = PPO.load("models/mvp_ppo")
    print("Modelo PPO carregado. Mostrando simulação do episódio:")
    obs, _ = env.reset()
    done = False
    env.render()
    time.sleep(1)
    
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, term, trunc, _ = env.step(action)
        done = term or trunc
        action_name = ["UP", "DOWN", "LEFT", "RIGHT", "COLLECT", "RECHARGE", "WAIT"][action]
        print(f"Ação escolhida: {action_name}")
        env.render()
        time.sleep(0.5)
else:
    print("Nenhum modelo treinado encontrado em models/mvp_ppo.zip")
