import numpy as np
from collections import deque

class HeuristicAgent:
    def __init__(self, env):
        self.env = env

    def find_path(self, start, goal, obstacles):
        # BFS pathfinder to navigate around obstacles
        grid_size = self.env.grid_size
        queue = deque([[start]])
        visited = {tuple(start)}

        while queue:
            path = queue.popleft()
            curr = path[-1]

            if curr[0] == goal[0] and curr[1] == goal[1]:
                return path

            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nx, ny = curr[0] + dx, curr[1] + dy
                if 0 <= nx < grid_size and 0 <= ny < grid_size:
                    if obstacles[nx, ny] == 0 and (nx, ny) not in visited:
                        visited.add((nx, ny))
                        queue.append(path + [np.array([nx, ny], dtype=np.int32)])
        
        # Fallback if blocked
        return None

    def get_action(self):
        rx, ry = self.env.robot_pos
        battery = self.env.battery
        charger = self.env.charger_pos
        obstacles = self.env.obstacles

        # Reconstruct targets list
        targets = [
            (pos[0], pos[1], active)
            for pos, active in zip(self.env.target_positions, self.env.targets_active)
        ]
        active_targets = [t for t in targets if t[2]]

        # 1. Action: Collect if standing on an active target
        for idx, pos in enumerate(self.env.target_positions):
            if self.env.targets_active[idx] and rx == pos[0] and ry == pos[1]:
                return 4  # COLLECT action

        # 2. Action: Recharge if standing on charger and battery is low
        if rx == charger[0] and ry == charger[1] and battery < self.env.max_battery:
            return 5  # RECHARGE action

        # Calculate path to charger
        path_to_charger = self.find_path((rx, ry), charger, obstacles)
        dist_to_charger = len(path_to_charger) - 1 if path_to_charger else (abs(rx - charger[0]) + abs(ry - charger[1]))

        # Define safety battery threshold (distance + buffer for Recharge action step)
        safety_threshold = dist_to_charger + 2

        # 3. Navigation: If no active targets left, head back to charger
        if not active_targets:
            if rx == charger[0] and ry == charger[1]:
                return 6  # Wait (at base, episode should end)
            
            if path_to_charger and len(path_to_charger) > 1:
                return self._get_move_action((rx, ry), path_to_charger[1])
            return self._get_manhattan_move((rx, ry), charger)

        # 4. Navigation: If battery is low, head to charger to recharge
        if battery <= safety_threshold:
            if rx == charger[0] and ry == charger[1]:
                return 6  # Wait/Idle (should have recharged already, fallback)
            
            if path_to_charger and len(path_to_charger) > 1:
                return self._get_move_action((rx, ry), path_to_charger[1])
            return self._get_manhattan_move((rx, ry), charger)

        # 5. Navigation: Find the closest active target
        closest_target = None
        min_dist = float('inf')
        best_path = None

        for t in active_targets:
            path = self.find_path((rx, ry), (t[0], t[1]), obstacles)
            if path:
                dist = len(path) - 1
                if dist < min_dist:
                    min_dist = dist
                    closest_target = t
                    best_path = path
            else:
                dist = abs(rx - t[0]) + abs(ry - t[1])
                if dist < min_dist:
                    min_dist = dist
                    closest_target = t

        if closest_target is None:
            # Fallback if no target path is found
            if rx == charger[0] and ry == charger[1]:
                return 6
            if path_to_charger and len(path_to_charger) > 1:
                return self._get_move_action((rx, ry), path_to_charger[1])
            return 6

        # Move along the path to the closest target
        if best_path and len(best_path) > 1:
            next_step = best_path[1]
            return self._get_move_action((rx, ry), next_step)
        else:
            return self._get_manhattan_move((rx, ry), (closest_target[0], closest_target[1]))

    def _get_move_action(self, curr, next_step):
        dx = next_step[0] - curr[0]
        dy = next_step[1] - curr[1]
        if dx == -1: return 0  # Up
        if dx == 1:  return 1  # Down
        if dy == -1: return 2  # Left
        if dy == 1:  return 3  # Right
        return 6  # Wait/Idle fallback

    def _get_manhattan_move(self, curr, goal):
        dx = goal[0] - curr[0]
        dy = goal[1] - curr[1]
        if abs(dx) >= abs(dy):
            return 0 if dx < 0 else 1  # Up or Down
        else:
            return 2 if dy < 0 else 3  # Left or Right

if __name__ == "__main__":
    import time
    from env import RobotCollectorEnv
    
    print("--- Testando Agente Heuristico ---")
    env = RobotCollectorEnv()
    agent = HeuristicAgent(env)
    
    obs, _ = env.reset()
    done = False
    env.render()
    time.sleep(1)
    
    total_reward = 0
    while not done:
        action = agent.get_action()
        obs, reward, term, trunc, _ = env.step(action)
        total_reward += reward
        done = term or trunc
        
        action_name = ["UP", "DOWN", "LEFT", "RIGHT", "COLLECT", "RECHARGE", "WAIT"][action]
        print(f"Acao: {action_name} | Recompensa: {reward:.2f} | Bateria: {env.battery}/{env.max_battery}")
        env.render()
        time.sleep(0.5)
        
    print(f"Fim da simulacao! Recompensa total: {total_reward:.2f}")
