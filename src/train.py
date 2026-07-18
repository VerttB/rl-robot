import os
import time
import torch

# Força PyTorch a rodar em thread única na CPU
# Isso evita o overhead massivo de escalonamento de threads e acelera o treino em até 10x para redes pequenas.
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

from stable_baselines3 import PPO, DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from env import RobotCollectorEnv

def train_agents():
    # Sementes experimentais obrigatórias
    seeds = [42, 100, 2026, 777, 999]
    total_timesteps = 75000  # 75k passos por semente
    
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    
    # ------------------
    # Treinamento PPO
    # ------------------
    print("=== Iniciando Treinamento do PPO (Single-Thread) ===")
    for seed in seeds:
        print(f"Treinando PPO - Semente {seed}...")
        set_random_seed(seed)
        
        raw_env = RobotCollectorEnv()
        log_file = f"results/ppo_seed_{seed}"
        env = Monitor(raw_env, log_file)
        
        model = PPO(
            "MlpPolicy", 
            env, 
            verbose=0, 
            learning_rate=1e-3,
            policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])),
            n_steps=1024,
            batch_size=64,
            gamma=0.99,
            ent_coef=0.01,
            seed=seed
        )
        
        start_time = time.time()
        model.learn(total_timesteps=total_timesteps)
        duration = time.time() - start_time
        
        model.save(f"models/ppo_seed_{seed}")
        print(f"PPO Semente {seed} salvo! Tempo: {duration:.1f}s")
        
    # ------------------
    # Treinamento DQN
    # ------------------
    print("\n=== Iniciando Treinamento do DQN (Single-Thread) ===")
    for seed in seeds:
        print(f"Treinando DQN - Semente {seed}...")
        set_random_seed(seed)
        
        raw_env = RobotCollectorEnv()
        log_file = f"results/dqn_seed_{seed}"
        env = Monitor(raw_env, log_file)
        
        model = DQN(
            "MlpPolicy",
            env,
            verbose=0,
            learning_rate=1e-3,
            policy_kwargs=dict(net_arch=[64, 64]),
            buffer_size=30000,
            learning_starts=1000,
            batch_size=64,
            gamma=0.99,
            exploration_fraction=0.2,
            exploration_final_eps=0.02,
            target_update_interval=500,
            train_freq=4,  # Frequência equilibrada para maior estabilidade sob obstáculos
            seed=seed
        )
        
        start_time = time.time()
        model.learn(total_timesteps=total_timesteps)
        duration = time.time() - start_time
        
        model.save(f"models/dqn_seed_{seed}")
        print(f"DQN Semente {seed} salvo! Tempo: {duration:.1f}s")
        
    print("\nTreinamento de todos os modelos concluído com sucesso!")

if __name__ == "__main__":
    train_agents()
