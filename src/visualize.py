import os
import time
import numpy as np
from stable_baselines3 import PPO, DQN
from env import RobotCollectorEnv
from baseline import HeuristicAgent

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def run_visualization(agent_type, seed=2026):
    env = RobotCollectorEnv()
    obs, _ = env.reset(seed=seed)
    done = False
    
    agent = None
    if agent_type == "ppo":
        model_path = f"models/ppo_seed_{seed}"
        if os.path.exists(model_path + ".zip"):
            agent = PPO.load(model_path)
            print(f"Carregando PPO da Semente {seed}...")
        else:
            print(f"Modelo PPO para semente {seed} não encontrado!")
            return
    elif agent_type == "dqn":
        model_path = f"models/dqn_seed_{seed}"
        if os.path.exists(model_path + ".zip"):
            agent = DQN.load(model_path)
            print(f"Carregando DQN da Semente {seed}...")
        else:
            print(f"Modelo DQN para semente {seed} não encontrado!")
            return
    elif agent_type == "heuristic":
        agent = HeuristicAgent(env)
        print("Usando Agente Heurístico...")
    else:
        print("Usando Agente Aleatório...")

    time.sleep(1.5)
    total_reward = 0
    
    while not done:
        clear_screen()
        print(f"=== Visualização: Robô Coletor ({agent_type.upper()}) ===")
        print("Legenda: R = Robô | C = Carregador | T = Alvo | # = Obstáculo | . = Espaço Vazio\n")
        
        env.render()
        
        # Obter ação do agente correspondente
        if agent_type in ["ppo", "dqn"] and agent is not None:
            action, _ = agent.predict(obs, deterministic=True)
        elif agent_type == "heuristic" and agent is not None:
            action = agent.get_action()
        else:
            action = env.action_space.sample()
            
        action_name = ["UP", "DOWN", "LEFT", "RIGHT", "COLLECT", "RECHARGE", "WAIT"][action]
        print(f"Ação decidida pelo agente: {action_name}")
        
        obs, reward, term, trunc, _ = env.step(action)
        total_reward += reward
        done = term or trunc
        
        print(f"Recompensa recebida: {reward:.2f} | Recompensa Total: {total_reward:.2f}")
        time.sleep(0.6)
        
    clear_screen()
    print(f"=== Fim do Episódio ({agent_type.upper()}) ===")
    env.render()
    
    is_success = term and not any(env.targets_active) and env.battery > 0
    if is_success:
        print(f"🎉 SUCESSO! O robô coletou todos os alvos e sobreviveu!")
    elif env.battery <= 0:
        print(f"💀 FRACASSO! A bateria descarregou totalmente!")
    else:
        print(f"⌛ FIM DE TEMPO! O limite máximo de passos foi atingido.")
        
    print(f"Recompensa acumulada final: {total_reward:.2f}")
    input("\nPressione Enter para continuar...")

if __name__ == "__main__":
    while True:
        clear_screen()
        print("="*50)
        print(" SELETOR DE VISUALIZAÇÃO DO ROBÔ COLETOR ")
        print("="*50)
        print("Escolha qual agente deseja assistir:")
        print("1. Agente Heurístico (BFS + Regra de Bateria)")
        print("2. Agente PPO (Semente 2026 - Alta taxa de sucesso)")
        print("3. Agente PPO (Semente 42 - Comportamento com Falha)")
        print("4. Agente DQN (Semente 2026)")
        print("5. Agente Aleatório (Random)")
        print("6. Sair")
        print("="*50)
        
        choice = input("Opção (1-6): ").strip()
        if choice == "1":
            run_visualization("heuristic")
        elif choice == "2":
            run_visualization("ppo", seed=2026)
        elif choice == "3":
            run_visualization("ppo", seed=42)
        elif choice == "4":
            run_visualization("dqn", seed=2026)
        elif choice == "5":
            run_visualization("random")
        elif choice == "6":
            print("Encerrando visualização. Até mais!")
            break
        else:
            print("Opção inválida! Pressione Enter para tentar novamente...")
            time.sleep(1.5)
