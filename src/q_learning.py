import os
import random
import time
import numpy as np
from env import RobotCollectorEnv

class QLearningAgent:
    def __init__(self, actions=7, alpha=0.1, gamma=0.99, epsilon=0.1):
        self.q_table = {}
        self.actions = actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

    def get_state_key(self, env):
        # Discretiza o estado
        # A bateria baixa (battery < 12) é mantida
        # Inclui 3 flags de alvos ativos
        return (
            int(env.robot_pos[0]),
            int(env.robot_pos[1]),
            bool(env.battery < 12),
            bool(env.targets_active[0]),
            bool(env.targets_active[1]),
            bool(env.targets_active[2])
        )

    def get_q_values(self, state):
        if state not in self.q_table:
            self.q_table[state] = np.zeros(self.actions)
        return self.q_table[state]

    def choose_action(self, state, train=True):
        if train and random.random() < self.epsilon:
            return random.randint(0, self.actions - 1)
        q_vals = self.get_q_values(state)
        # Break ties randomly
        max_val = np.max(q_vals)
        actions_with_max_q = np.where(q_vals == max_val)[0]
        return random.choice(actions_with_max_q)

    def update(self, state, action, reward, next_state, done):
        old_q = self.get_q_values(state)[action]
        next_max = 0.0 if done else np.max(self.get_q_values(next_state))
        new_q = old_q + self.alpha * (reward + self.gamma * next_max - old_q)
        self.q_table[state][action] = new_q

def train_q_learning(episodes=20000):
    print("--- Treinando Agente Q-Learning Tabular ---")
    env = RobotCollectorEnv()
    agent = QLearningAgent(actions=7, epsilon=0.3)
    
    # Epsilon decay
    decay = 0.9995
    
    start_time = time.time()
    for ep in range(episodes):
        obs, _ = env.reset()
        state = agent.get_state_key(env)
        done = False
        
        while not done:
            action = agent.choose_action(state)
            _, reward, term, trunc, _ = env.step(action)
            next_state = agent.get_state_key(env)
            done = term or trunc
            
            agent.update(state, action, reward, next_state, done)
            state = next_state
            
        agent.epsilon = max(0.01, agent.epsilon * decay)
        
    print(f"Treinamento Q-learning concluído em {time.time() - start_time:.2f}s!")
    return agent

def visualize_q_agent(agent):
    env = RobotCollectorEnv()
    obs, _ = env.reset()
    done = False
    env.render()
    time.sleep(1)
    
    while not done:
        state = agent.get_state_key(env)
        action = agent.choose_action(state, train=False)
        _, reward, term, trunc, _ = env.step(action)
        done = term or trunc
        action_name = ["UP", "DOWN", "LEFT", "RIGHT", "COLLECT", "RECHARGE", "WAIT"][action]
        print(f"Ação escolhida pelo Q-Agent: {action_name} | Recompensa: {reward:.2f}")
        env.render()
        time.sleep(0.5)

if __name__ == "__main__":
    agent = train_q_learning()
    visualize_q_agent(agent)
