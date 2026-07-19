from collections import deque
from itertools import permutations

import gymnasium as gym
from gymnasium import spaces
import numpy as np


ENV_VERSION = "2.2"


class RobotCollectorEnv(gym.Env):
    metadata = {
        "render_modes": ["human", "rgb_array", "ansi"],
        "render_fps": 4,
    }

    SCENARIOS = {
        "fixed": (False, False),
        "random_targets": (True, False),
        "random_all": (True, True),
    }

    def __init__(
        self,
        grid_size=8,
        max_battery=24,
        num_targets=3,
        num_obstacles=8,
        scenario="fixed",
        randomize_targets=None,
        randomize_obstacles=None,
        max_steps=120,
        generation_attempts=200,
        require_recharge=True,
        reward_gamma=0.99,
        render_mode=None,
    ):
        super().__init__()
        if grid_size < 6:
            raise ValueError("grid_size must be at least 6")
        if max_battery <= 0:
            raise ValueError("max_battery must be positive")
        if not 1 <= num_targets <= 3:
            raise ValueError("num_targets must be between 1 and 3")
        max_obstacles = grid_size * grid_size - num_targets - 1
        if not 0 <= num_obstacles <= max_obstacles:
            raise ValueError(
                f"num_obstacles must be between 0 and {max_obstacles}"
            )
        if scenario not in self.SCENARIOS:
            valid = ", ".join(self.SCENARIOS)
            raise ValueError(f"scenario must be one of: {valid}")
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if generation_attempts <= 0:
            raise ValueError("generation_attempts must be positive")
        if not 0.0 <= reward_gamma <= 1.0:
            raise ValueError("reward_gamma must be between 0 and 1")
        if render_mode not in {None, *self.metadata["render_modes"]}:
            raise ValueError(
                f"unsupported render_mode {render_mode!r}; expected one of "
                f"{self.metadata['render_modes']}"
            )

        scenario_targets, scenario_obstacles = self.SCENARIOS[scenario]
        self.grid_size = grid_size
        self.max_battery = max_battery
        self.num_targets = num_targets
        self.num_obstacles = num_obstacles
        self.scenario = scenario
        self.randomize_targets = (
            scenario_targets
            if randomize_targets is None
            else bool(randomize_targets)
        )
        self.randomize_obstacles = (
            scenario_obstacles
            if randomize_obstacles is None
            else bool(randomize_obstacles)
        )
        self.max_steps = max_steps
        self.generation_attempts = generation_attempts
        self.require_recharge = bool(require_recharge)
        self.reward_gamma = float(reward_gamma)
        self.render_mode = render_mode
        self.window = None
        self.clock = None
        self.window_size = 640
        self._distance_cache = {}

        # 0: Up, 1: Down, 2: Left, 3: Right,
        # 4: Collect, 5: Recharge, 6: Wait.
        self.action_space = spaces.Discrete(7)

        # [robot_x, robot_y, battery, charger_x, charger_y,
        #  target_x, target_y, target_active (for each target),
        #  complete flattened obstacle map]
        # All agents receive the same global map that planning baselines use.
        observation_size = 5 + 3 * self.num_targets + self.grid_size**2
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(observation_size,),
            dtype=np.float32,
        )

        self.charger_pos = np.array(
            [0, self.grid_size // 2 - 1], dtype=np.int32
        )
        self.steps_taken = 0
        self.battery = self.max_battery
        self.robot_pos = np.copy(self.charger_pos)
        self.targets_active = [True] * self.num_targets
        self.obstacles = np.zeros(
            (self.grid_size, self.grid_size), dtype=np.int8
        )
        self.target_positions = []
        self._build_map()

    def _fixed_target_candidates(self):
        return [
            np.array([self.grid_size - 1, 0], dtype=np.int32),
            np.array(
                [self.grid_size - 1, self.grid_size - 1], dtype=np.int32
            ),
            np.array([0, self.grid_size - 1], dtype=np.int32),
        ]

    def _fixed_obstacle_candidates(self):
        # The original 8x8 layout is scaled to remain valid on larger grids.
        upper = max(1, self.grid_size // 3)
        lower = min(self.grid_size - 2, (2 * self.grid_size) // 3)
        middle_cols = list(range(1, self.grid_size - 1))
        candidates = [(upper, col) for col in middle_cols]
        candidates += [(lower, col) for col in middle_cols]
        forbidden = {tuple(self.charger_pos)} | {
            tuple(pos) for pos in self._fixed_target_candidates()
        }
        return [cell for cell in candidates if cell not in forbidden]

    def _build_fixed_obstacles(self):
        obstacles = np.zeros(
            (self.grid_size, self.grid_size), dtype=np.int8
        )
        for row, col in self._fixed_obstacle_candidates()[
            : self.num_obstacles
        ]:
            obstacles[row, col] = 1
        return obstacles

    def _build_random_obstacles(self):
        obstacles = np.zeros(
            (self.grid_size, self.grid_size), dtype=np.int8
        )
        available = [
            (row, col)
            for row in range(self.grid_size)
            for col in range(self.grid_size)
            if (row, col) != tuple(self.charger_pos)
        ]
        selected = self.np_random.choice(
            len(available), size=self.num_obstacles, replace=False
        )
        for index in np.atleast_1d(selected):
            obstacles[available[int(index)]] = 1
        return obstacles

    def _shortest_path_distance(self, start, goal, obstacles=None):
        use_cache = obstacles is None
        obstacles = self.obstacles if use_cache else obstacles
        start = tuple(int(value) for value in start)
        goal = tuple(int(value) for value in goal)
        cache_key = (start, goal)
        if use_cache and cache_key in self._distance_cache:
            return self._distance_cache[cache_key]
        if start == goal:
            return 0

        queue = deque([(start, 0)])
        visited = {start}
        while queue:
            (row, col), distance = queue.popleft()
            for d_row, d_col in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                next_cell = (row + d_row, col + d_col)
                next_row, next_col = next_cell
                if not (
                    0 <= next_row < self.grid_size
                    and 0 <= next_col < self.grid_size
                ):
                    continue
                if obstacles[next_cell] == 1 or next_cell in visited:
                    continue
                if next_cell == goal:
                    result = distance + 1
                    if use_cache:
                        self._distance_cache[cache_key] = result
                        self._distance_cache[(goal, start)] = result
                    return result
                visited.add(next_cell)
                queue.append((next_cell, distance + 1))
        if use_cache:
            self._distance_cache[cache_key] = None
            self._distance_cache[(goal, start)] = None
        return None

    def _feasible_target_cells(self, obstacles):
        cells = []
        # A sortie needs outbound moves, COLLECT, return moves and at least one
        # unit left so RECHARGE can be selected safely at the station.
        maximum_sortie_cost = self.max_battery - 1
        for row in range(self.grid_size):
            for col in range(self.grid_size):
                cell = (row, col)
                if cell == tuple(self.charger_pos) or obstacles[cell] == 1:
                    continue
                distance = self._shortest_path_distance(
                    self.charger_pos, cell, obstacles
                )
                if distance is None:
                    continue
                if 2 * distance + 1 <= maximum_sortie_cost:
                    cells.append(cell)
        return cells

    def _sample_targets(self, feasible_cells):
        selected = self.np_random.choice(
            len(feasible_cells), size=self.num_targets, replace=False
        )
        return [
            np.array(feasible_cells[int(index)], dtype=np.int32)
            for index in np.atleast_1d(selected)
        ]

    def _minimum_mission_cost(self, targets, obstacles):
        if not targets:
            return 0
        best_cost = None
        for order in permutations(targets):
            cost = self.num_targets  # One COLLECT action per target.
            current = self.charger_pos
            valid = True
            for target in order:
                distance = self._shortest_path_distance(
                    current, target, obstacles
                )
                if distance is None:
                    valid = False
                    break
                cost += distance
                current = target
            if not valid:
                continue
            return_distance = self._shortest_path_distance(
                current, self.charger_pos, obstacles
            )
            if return_distance is None:
                continue
            cost += return_distance
            best_cost = cost if best_cost is None else min(best_cost, cost)
        return best_cost

    def _mission_requires_recharge(self, targets, obstacles):
        if not self.require_recharge or self.num_targets < 2:
            return True
        mission_cost = self._minimum_mission_cost(targets, obstacles)
        return mission_cost is not None and mission_cost >= self.max_battery

    def _fixed_targets_are_valid(self, obstacles):
        targets = self._fixed_target_candidates()[: self.num_targets]
        occupied = {tuple(position) for position in targets}
        if len(occupied) != len(targets):
            return False
        return all(
            obstacles[tuple(position)] == 0
            and self._shortest_path_distance(
                self.charger_pos, position, obstacles
            )
            is not None
            for position in targets
        )

    def _build_map(self):
        for _ in range(self.generation_attempts):
            obstacles = (
                self._build_random_obstacles()
                if self.randomize_obstacles
                else self._build_fixed_obstacles()
            )
            self.obstacles = obstacles

            if self.randomize_targets:
                feasible = self._feasible_target_cells(obstacles)
                if len(feasible) < self.num_targets:
                    continue
                targets = self._sample_targets(feasible)
            else:
                if not self._fixed_targets_are_valid(obstacles):
                    continue
                targets = self._fixed_target_candidates()[: self.num_targets]

            if not self._mission_requires_recharge(targets, obstacles):
                continue

            self.target_positions = [position.copy() for position in targets]
            self._distance_cache = {}
            return

        raise RuntimeError(
            "could not generate a reachable, battery-feasible map; "
            "reduce num_obstacles or increase max_battery"
        )

    def _get_obs(self):
        obs = [
            self.robot_pos[0] / (self.grid_size - 1),
            self.robot_pos[1] / (self.grid_size - 1),
            self.battery / self.max_battery,
            self.charger_pos[0] / (self.grid_size - 1),
            self.charger_pos[1] / (self.grid_size - 1),
        ]
        for position, active in zip(
            self.target_positions, self.targets_active
        ):
            obs.extend(
                [
                    position[0] / (self.grid_size - 1),
                    position[1] / (self.grid_size - 1),
                    float(active),
                ]
            )
        obs.extend(self.obstacles.astype(np.float32).ravel().tolist())
        return np.array(obs, dtype=np.float32)

    def _get_info(
        self,
        *,
        is_success=False,
        collision=False,
        battery_depleted=False,
        recharged=False,
    ):
        active_targets = int(sum(self.targets_active))
        return {
            "is_success": bool(is_success),
            "active_targets": active_targets,
            "objects_collected": self.num_targets - active_targets,
            "collision": bool(collision),
            "battery_depleted": bool(battery_depleted),
            "recharged": bool(recharged),
            "scenario": self.scenario,
        }

    def _get_potential(self, position, battery, targets_active):
        active_indices = [
            index for index, active in enumerate(targets_active) if active
        ]
        charger_distance = self._shortest_path_distance(
            position, self.charger_pos
        )
        if active_indices:
            # When the remaining energy approaches the return cost, the
            # station becomes the only shaped objective. This gives learning
            # agents the same safety signal used by the energy-aware baseline.
            must_return = (
                charger_distance is not None
                and battery <= charger_distance + 4
            )
            if must_return:
                return -float(charger_distance) * 5.0
            distances = [
                self._shortest_path_distance(
                    position, self.target_positions[index]
                )
                for index in active_indices
            ]
            reachable = [distance for distance in distances if distance is not None]
            target_potential = -min(reachable) * 3.0 if reachable else -100.0
        else:
            distance = self._shortest_path_distance(
                position, self.charger_pos
            )
            target_potential = -float(distance or 0) * 4.0

        return target_potential

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.randomize_targets or self.randomize_obstacles:
            self._build_map()
        self.steps_taken = 0
        self.battery = self.max_battery
        self.robot_pos = np.copy(self.charger_pos)
        self.targets_active = [True] * self.num_targets
        return self._get_obs(), self._get_info()

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(
                f"invalid action {action!r}; expected an integer from 0 to 6"
            )

        previous_potential = self._get_potential(
            self.robot_pos, self.battery, self.targets_active
        )
        self.steps_taken += 1
        reward = -0.2
        collision = False
        recharged = False
        energy_cost = 1

        moves = {
            0: np.array([-1, 0]),
            1: np.array([1, 0]),
            2: np.array([0, -1]),
            3: np.array([0, 1]),
        }
        if action in moves:
            new_position = self.robot_pos + moves[action]
            inside_grid = (
                0 <= new_position[0] < self.grid_size
                and 0 <= new_position[1] < self.grid_size
            )
            if (
                not inside_grid
                or self.obstacles[tuple(new_position)] == 1
            ):
                reward -= 2.0
                collision = True
            else:
                self.robot_pos = new_position
        elif action == 4:
            collected = False
            for index, position in enumerate(self.target_positions):
                if self.targets_active[index] and np.array_equal(
                    self.robot_pos, position
                ):
                    self.targets_active[index] = False
                    reward += 100.0
                    collected = True
            if not collected:
                reward -= 5.0
        elif action == 5:
            if (
                np.array_equal(self.robot_pos, self.charger_pos)
                and self.battery < self.max_battery
            ):
                self.battery = self.max_battery
                energy_cost = 0
                recharged = True
            else:
                reward -= 5.0
        elif action == 6:
            reward -= 0.5

        self.battery -= energy_cost

        all_collected = not any(self.targets_active)
        at_charger = np.array_equal(self.robot_pos, self.charger_pos)
        battery_depleted = self.battery <= 0
        # Mission success deliberately includes returning safely to the base.
        # This extension keeps battery planning relevant after the last pickup.
        terminated = battery_depleted or (all_collected and at_charger)
        is_success = terminated and not battery_depleted and all_collected
        if is_success:
            reward += 50.0
        elif battery_depleted:
            reward -= 300.0

        truncated = (
            self.steps_taken >= self.max_steps and not terminated
        )

        new_potential = 0.0 if terminated else self._get_potential(
            self.robot_pos, max(self.battery, 0), self.targets_active
        )
        reward += self.reward_gamma * new_potential - previous_potential

        info = self._get_info(
            is_success=is_success,
            collision=collision,
            battery_depleted=battery_depleted,
            recharged=recharged,
        )
        return self._get_obs(), reward, terminated, truncated, info

    def _ansi_frame(self):
        grid = np.full(
            (self.grid_size, self.grid_size), ".", dtype=object
        )
        for row in range(self.grid_size):
            for col in range(self.grid_size):
                if self.obstacles[row, col] == 1:
                    grid[row, col] = "#"
        grid[tuple(self.charger_pos)] = "C"
        for active, position in zip(
            self.targets_active, self.target_positions
        ):
            if active:
                grid[tuple(position)] = "T"
        grid[tuple(self.robot_pos)] = "R"

        output = (
            f"Cenário: {self.scenario} | Passo: {self.steps_taken} | "
            f"Bateria: {self.battery}/{self.max_battery}\n"
        )
        for row in grid:
            output += " ".join(row) + "\n"
        return output

    def _pygame_frame(self):
        import pygame

        canvas = pygame.Surface((self.window_size, self.window_size + 60))
        canvas.fill((245, 247, 250))
        cell_size = self.window_size / self.grid_size

        for row in range(self.grid_size):
            for col in range(self.grid_size):
                rect = pygame.Rect(
                    col * cell_size,
                    row * cell_size,
                    cell_size,
                    cell_size,
                )
                color = (
                    (48, 54, 67)
                    if self.obstacles[row, col] == 1
                    else (235, 238, 244)
                )
                pygame.draw.rect(canvas, color, rect)
                pygame.draw.rect(canvas, (180, 186, 198), rect, width=1)

        def center(position):
            return (
                int((position[1] + 0.5) * cell_size),
                int((position[0] + 0.5) * cell_size),
            )

        radius = max(8, int(cell_size * 0.28))
        pygame.draw.circle(
            canvas, (50, 170, 95), center(self.charger_pos), radius
        )
        for active, position in zip(
            self.targets_active, self.target_positions
        ):
            if active:
                pygame.draw.circle(
                    canvas, (240, 174, 45), center(position), radius
                )
        pygame.draw.circle(
            canvas, (52, 105, 210), center(self.robot_pos), radius
        )

        pygame.font.init()
        font = pygame.font.SysFont("arial", 22)
        label = font.render(
            f"Cenario: {self.scenario}   Passo: {self.steps_taken}   "
            f"Bateria: {self.battery}/{self.max_battery}",
            True,
            (35, 39, 47),
        )
        canvas.blit(label, (12, self.window_size + 16))
        return canvas

    def render(self):
        if self.render_mode in {None, "ansi"}:
            output = self._ansi_frame()
            if self.render_mode is None:
                print(output)
            return output

        import pygame

        canvas = self._pygame_frame()
        if self.render_mode == "rgb_array":
            return np.transpose(
                pygame.surfarray.array3d(canvas), axes=(1, 0, 2)
            )

        if self.window is None:
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode(
                (self.window_size, self.window_size + 60)
            )
            pygame.display.set_caption("Robo Coletor - Grupo 5")
        if self.clock is None:
            self.clock = pygame.time.Clock()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return None
        self.window.blit(canvas, canvas.get_rect())
        pygame.display.update()
        self.clock.tick(self.metadata["render_fps"])
        return None

    def close(self):
        if self.window is not None:
            import pygame

            pygame.display.quit()
            pygame.quit()
            self.window = None
            self.clock = None


ENV_ID = "RobotCollector-v0"
if ENV_ID not in gym.envs.registry:
    gym.register(id=ENV_ID, entry_point=RobotCollectorEnv)
