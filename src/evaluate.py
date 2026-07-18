import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from stable_baselines3 import PPO, DQN
from env import RobotCollectorEnv
from baseline import HeuristicAgent

def evaluate_agent(agent_name, env, model_path=None, heuristic_agent=None, num_episodes=50):
    rewards = []
    lengths = []
    successes = 0

    model = None
    if model_path:
        if "ppo" in model_path:
            model = PPO.load(model_path)
        else:
            model = DQN.load(model_path)

    for _ in range(num_episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0
        steps = 0
        
        while not done:
            if model:
                action, _ = model.predict(obs, deterministic=True)
            elif heuristic_agent:
                # Baseline Heurística
                action = heuristic_agent.get_action()
            else:
                # Baseline Aleatória
                action = env.action_space.sample()
                
            obs, reward, term, trunc, _ = env.step(action)
            total_reward += reward
            steps += 1
            done = term or trunc
            
        rewards.append(total_reward)
        lengths.append(steps)
        if term and not any(env.targets_active) and env.battery > 0:
            successes += 1

    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    success_rate = (successes / num_episodes) * 100
    mean_length = np.mean(lengths)
    
    return {
        "agent": agent_name,
        "mean_reward": mean_reward,
        "std_reward": std_reward,
        "success_rate": success_rate,
        "mean_length": mean_length
    }

def plot_learning_curves():
    seeds = [42, 100, 2026, 777, 999]
    algos = ["ppo", "dqn"]
    
    plt.figure(figsize=(10, 6))
    
    # Grid de passos para interpolação
    common_timesteps = np.linspace(0, 100000, 100)
    
    colors = {"ppo": "blue", "dqn": "orange"}
    labels = {"ppo": "PPO (Média)", "dqn": "DQN (Média)"}
    
    for algo in algos:
        all_curves = []
        valid_seeds = 0
        
        for seed in seeds:
            file_path = f"results/{algo}_seed_{seed}.monitor.csv"
            if not os.path.exists(file_path):
                print(f"Log do monitor não encontrado: {file_path}")
                continue
                
            # Ler o log pulando a linha do cabeçalho de comentário da SB3
            df = pd.read_csv(file_path, skiprows=1)
            if len(df) == 0:
                continue
                
            df['timesteps'] = df['l'].cumsum()
            
            # Suavização por média móvel
            df['smoothed_r'] = df['r'].rolling(window=min(20, len(df)), min_periods=1).mean()
            
            # Interpolar para o grid comum de timesteps
            xp = df['timesteps'].values
            yp = df['smoothed_r'].values
            
            # Garante ordenação para a interpolação
            sort_idx = np.argsort(xp)
            xp, yp = xp[sort_idx], yp[sort_idx]
            
            interp_y = np.interp(common_timesteps, xp, yp, left=0.0)
            all_curves.append(interp_y)
            valid_seeds += 1
            
        if valid_seeds > 0:
            all_curves = np.array(all_curves)
            mean_curve = np.mean(all_curves, axis=0)
            std_curve = np.std(all_curves, axis=0)
            
            plt.plot(common_timesteps, mean_curve, color=colors[algo], label=labels[algo], linewidth=2)
            plt.fill_between(common_timesteps, mean_curve - std_curve, mean_curve + std_curve, 
                             color=colors[algo], alpha=0.15)
            
    plt.title("Curvas de Aprendizado (Média das 5 Sementes)", fontsize=14, fontweight='bold')
    plt.xlabel("Passos de Treinamento (Timesteps)", fontsize=12)
    plt.ylabel("Recompensa Média Suavizada por Episódio", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(fontsize=11)
    
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/learning_curves.png", dpi=300, bbox_inches='tight')
    print("Gráfico salvo em results/learning_curves.png")
    plt.close()

def save_episode_logs(env, seeds, num_success=3, num_fail=3):
    success_logs = []
    fail_logs = []
    
    for seed in seeds:
        model_path = f"models/ppo_seed_{seed}"
        if not os.path.exists(model_path + ".zip"):
            continue
        model = PPO.load(model_path)
        
        # Executa múltiplos episódios
        for ep in range(50):
            if len(success_logs) >= num_success and len(fail_logs) >= num_fail:
                break
                
            obs, _ = env.reset()
            done = False
            log_steps = []
            total_reward = 0
            
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                rx, ry = env.robot_pos
                bat = env.battery
                action_name = ["UP", "DOWN", "LEFT", "RIGHT", "COLLECT", "RECHARGE", "WAIT"][action]
                
                obs, reward, term, trunc, _ = env.step(action)
                total_reward += reward
                done = term or trunc
                
                log_steps.append(
                    f"Pos: ({rx},{ry}) | Bat: {bat} | Ação: {action_name} | Recompensa do Step: {reward:.2f}"
                )
                
            is_success = term and not any(env.targets_active) and env.battery > 0
            
            log_text = f"PPO Semente {seed} - Episódio {ep} ({'SUCESSO' if is_success else 'FALHA'}) - Recompensa Total: {total_reward:.2f}\n"
            log_text += "\n".join(log_steps) + "\n\n"
            
            if is_success and len(success_logs) < num_success:
                success_logs.append(log_text)
            elif not is_success and len(fail_logs) < num_fail:
                fail_logs.append(log_text)
                
    with open("results/episode_logs.txt", "w", encoding="utf-8") as f:
        f.write("=== LOGS DE EPISÓDIOS BEM-SUCEDIDOS ===\n\n")
        f.write("".join(success_logs))
        f.write("\n=== LOGS DE EPISÓDIOS COM FALHA ===\n\n")
        f.write("".join(fail_logs))
        
    print("Logs de episódios salvos em results/episode_logs.txt")

if __name__ == "__main__":
    env = RobotCollectorEnv()
    seeds = [42, 100, 2026, 777, 999]
    
    print("--- Iniciando Avaliação Geral de Desempenho ---")
    results = []
    
    # 1. Avaliar Baseline Aleatória
    print("Avaliando Baseline Aleatória...")
    res_rand = evaluate_agent("Random Baseline", env, num_episodes=50)
    results.append(res_rand)
    
    # 2. Avaliar Baseline Heurística
    print("Avaliando Baseline Heurística...")
    heuristic = HeuristicAgent(env)
    res_heur = evaluate_agent("Heuristic Baseline", env, heuristic_agent=heuristic, num_episodes=50)
    results.append(res_heur)
    
    # 3. Avaliar PPO (Média das sementes)
    ppo_results = []
    print("Avaliando PPO (5 Sementes)...")
    for seed in seeds:
        model_path = f"models/ppo_seed_{seed}"
        if os.path.exists(model_path + ".zip"):
            res = evaluate_agent(f"PPO (Seed {seed})", env, model_path=model_path, num_episodes=20)
            ppo_results.append(res)
            
    if ppo_results:
        rewards = [r["mean_reward"] for r in ppo_results]
        lengths = [r["mean_length"] for r in ppo_results]
        success_rates = [r["success_rate"] for r in ppo_results]
        results.append({
            "agent": "PPO (Médio - 5 Seeds)",
            "mean_reward": np.mean(rewards),
            "std_reward": np.std(rewards),
            "success_rate": np.mean(success_rates),
            "mean_length": np.mean(lengths)
        })
        
    # 4. Avaliar DQN (Média das sementes)
    dqn_results = []
    print("Avaliando DQN (5 Sementes)...")
    for seed in seeds:
        model_path = f"models/dqn_seed_{seed}"
        if os.path.exists(model_path + ".zip"):
            res = evaluate_agent(f"DQN (Seed {seed})", env, model_path=model_path, num_episodes=20)
            dqn_results.append(res)
            
    if dqn_results:
        rewards = [r["mean_reward"] for r in dqn_results]
        lengths = [r["mean_length"] for r in dqn_results]
        success_rates = [r["success_rate"] for r in dqn_results]
        results.append({
            "agent": "DQN (Médio - 5 Seeds)",
            "mean_reward": np.mean(rewards),
            "std_reward": np.std(rewards),
            "success_rate": np.mean(success_rates),
            "mean_length": np.mean(lengths)
        })
        
    # Exibir Tabela de Resultados
    df_results = pd.DataFrame(results)
    print("\n" + "="*60)
    print("TABELA COMPARATIVA DE RESULTADOS")
    print("="*60)
    print(df_results.to_string(index=False))
    print("="*60)
    
    # Salvar tabela como CSV
    df_results.to_csv("results/comparative_results.csv", index=False)
    
    # Geração dos Gráficos
    print("\nGerando gráficos de aprendizado...")
    plot_learning_curves()
    
    # Salvar logs detalhados vasculhando todas as sementes do PPO
    print("\nGerando logs detalhados de episódios...")
    save_episode_logs(env, seeds)
