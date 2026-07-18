import gymnasium as gym
from gymnasium import spaces
import numpy as np

class RobotCollectorEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, grid_size=8, max_battery=40):
        super().__init__()
        self.grid_size = grid_size
        self.max_battery = max_battery

        # 7 actions: 0: Up, 1: Down, 2: Left, 3: Right, 4: Collect, 5: Recharge, 6: Wait
        self.action_space = spaces.Discrete(7)

        # Observation space (16 dimensions):
        # [robot_x, robot_y, battery, 
        #  t1_x, t1_y, t1_active, 
        #  t2_x, t2_y, t2_active, 
        #  t3_x, t3_y, t3_active,
        #  obs_up, obs_down, obs_left, obs_right]
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(16,), dtype=np.float32
        )

        # Estação de recarga no meio superior
        self.charger_pos = np.array([0, 3], dtype=np.int32)
        
        # 3 Alvos dinâmicos espalhados estrategicamente
        self.target_positions = [
            np.array([7, 0], dtype=np.int32),  # Canto inferior esquerdo
            np.array([7, 7], dtype=np.int32),  # Canto inferior direito
            np.array([0, 7], dtype=np.int32)   # Canto superior direito
        ]
        
        # Grid de obstáculos fixos que bloqueiam o caminho direto
        self.obstacles = np.zeros((self.grid_size, self.grid_size), dtype=np.int8)
        # Barreira horizontal superior
        self.obstacles[2, 2] = 1
        self.obstacles[2, 3] = 1
        self.obstacles[2, 4] = 1
        self.obstacles[2, 5] = 1
        
        # Barreira horizontal inferior
        self.obstacles[5, 1] = 1
        self.obstacles[5, 2] = 1
        self.obstacles[5, 4] = 1
        self.obstacles[5, 5] = 1

    def _get_obs(self):
        # Base observation
        base_obs = [
            self.robot_pos[0] / (self.grid_size - 1),
            self.robot_pos[1] / (self.grid_size - 1),
            self.battery / self.max_battery,
            
            self.target_positions[0][0] / (self.grid_size - 1),
            self.target_positions[0][1] / (self.grid_size - 1),
            float(self.targets_active[0]),
            
            self.target_positions[1][0] / (self.grid_size - 1),
            self.target_positions[1][1] / (self.grid_size - 1),
            float(self.targets_active[1]),
            
            self.target_positions[2][0] / (self.grid_size - 1),
            self.target_positions[2][1] / (self.grid_size - 1),
            float(self.targets_active[2])
        ]
        
        # Adjacent obstacles: Up (-1, 0), Down (1, 0), Left (0, -1), Right (0, 1)
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nx, ny = self.robot_pos[0] + dx, self.robot_pos[1] + dy
            # If out of bounds or obstacle, it is blocked (1.0)
            if not (0 <= nx < self.grid_size and 0 <= ny < self.grid_size):
                base_obs.append(1.0)
            elif self.obstacles[nx, ny] == 1:
                base_obs.append(1.0)
            else:
                base_obs.append(0.0)
                
        return np.array(base_obs, dtype=np.float32)

    def _get_potential(self, pos, battery, targets_active):
        active_indices = [idx for idx, active in enumerate(targets_active) if active]
        
        # 1. Potencial para atração dos alvos ativos ou de volta ao carregador se todos forem coletados
        if active_indices:
            # Distância Manhattan ao alvo ativo mais próximo
            dists = [abs(pos[0] - self.target_positions[idx][0]) + abs(pos[1] - self.target_positions[idx][1]) for idx in active_indices]
            target_pot = - min(dists) * 3.0
        else:
            # Se coletou tudo, atrai o robô de volta para a estação de recarga para concluir o episódio
            dist_to_charger = abs(pos[0] - self.charger_pos[0]) + abs(pos[1] - self.charger_pos[1])
            target_pot = - dist_to_charger * 4.0

        # 2. Potencial para atração da recarga (só ativa se bateria < 15 e ainda restam alvos)
        if battery < 15 and active_indices:
            dist_to_charger = abs(pos[0] - self.charger_pos[0]) + abs(pos[1] - self.charger_pos[1])
            urgency = (15 - battery) / 15.0
            charger_pot = - dist_to_charger * 4.0 * urgency
        else:
            charger_pot = 0.0

        return target_pot + charger_pot

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps_taken = 0
        self.battery = self.max_battery
        # Começa no carregador (meio superior)
        self.robot_pos = np.copy(self.charger_pos)
        self.targets_active = [True, True, True]
        return self._get_obs(), {}

    def step(self, action):
        prev_potential = self._get_potential(self.robot_pos, self.battery, self.targets_active)
        
        self.steps_taken += 1
        self.battery -= 1
        reward = -0.2 # Custo padrão do passo
        terminated = False
        truncated = False

        # Morte por bateria zerada
        if self.battery <= 0:
            new_potential = self._get_potential(self.robot_pos, 0, self.targets_active)
            reward = -100.0 + (new_potential - prev_potential)
            return self._get_obs(), reward, True, False, {}

        # Movimento
        move = np.array([0, 0])
        if action == 0: move = np.array([-1, 0]) # Up
        elif action == 1: move = np.array([1, 0]) # Down
        elif action == 2: move = np.array([0, -1]) # Left
        elif action == 3: move = np.array([0, 1]) # Right

        if action in [0, 1, 2, 3]:
            new_pos = self.robot_pos + move
            if 0 <= new_pos[0] < self.grid_size and 0 <= new_pos[1] < self.grid_size:
                if self.obstacles[new_pos[0], new_pos[1]] == 1:
                    reward -= 2.0 # Colisão obstáculo
                else:
                    self.robot_pos = new_pos
            else:
                reward -= 2.0 # Colisão parede
                
        elif action == 4: # COLLECT (Ação manual)
            collected = False
            for idx in range(len(self.target_positions)):
                if self.targets_active[idx] and np.array_equal(self.robot_pos, self.target_positions[idx]):
                    self.targets_active[idx] = False
                    reward += 100.0
                    collected = True
            if not collected:
                reward -= 5.0 # Penalidade por coleta inválida
                
        elif action == 5: # RECHARGE (Ação manual)
            if np.array_equal(self.robot_pos, self.charger_pos):
                self.battery = self.max_battery
            else:
                reward -= 5.0 # Penalidade por recarga fora da estação
                
        elif action == 6: # Wait
            reward -= 0.5

        # SUCESSO: Coletou todos os alvos E retornou ao carregador
        all_collected = not any(self.targets_active)
        at_charger = np.array_equal(self.robot_pos, self.charger_pos)
        if all_collected and at_charger:
            reward += 50.0
            terminated = True

        # Truncamento por limite de passos
        if self.steps_taken >= 60:
            truncated = True

        # Aplica a diferença de potencial
        new_potential = self._get_potential(self.robot_pos, self.battery, self.targets_active)
        reward += (new_potential - prev_potential)

        return self._get_obs(), reward, terminated, truncated, {}

    def render(self):
        grid = np.full((self.grid_size, self.grid_size), ".", dtype=object)
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                if self.obstacles[r, c] == 1:
                    grid[r, c] = "#"
        
        grid[self.charger_pos[0], self.charger_pos[1]] = "C"
        for idx, pos in enumerate(self.target_positions):
            if self.targets_active[idx]:
                grid[pos[0], pos[1]] = "T"
        grid[self.robot_pos[0], self.robot_pos[1]] = "R"
        
        output = f"Passo: {self.steps_taken} | Bateria: {self.battery}/{self.max_battery}\n"
        for row in grid:
            output += " ".join(row) + "\n"
        print(output)
        return output
