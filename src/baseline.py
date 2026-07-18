from collections import deque

import numpy as np


class HeuristicAgent:
    """Nearest feasible target baseline with explicit energy planning."""

    def __init__(self, env, safety_margin=1):
        self.env = env
        self.safety_margin = safety_margin

    def find_path(self, start, goal, obstacles=None):
        obstacles = self.env.obstacles if obstacles is None else obstacles
        start = tuple(int(value) for value in start)
        goal = tuple(int(value) for value in goal)
        queue = deque([[start]])
        visited = {start}

        while queue:
            path = queue.popleft()
            row, col = path[-1]
            if (row, col) == goal:
                return [np.array(cell, dtype=np.int32) for cell in path]

            for d_row, d_col in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                next_cell = (row + d_row, col + d_col)
                next_row, next_col = next_cell
                if not (
                    0 <= next_row < self.env.grid_size
                    and 0 <= next_col < self.env.grid_size
                ):
                    continue
                if obstacles[next_cell] == 1 or next_cell in visited:
                    continue
                visited.add(next_cell)
                queue.append(path + [next_cell])
        return None

    @staticmethod
    def _path_distance(path):
        return len(path) - 1 if path else None

    def _move_along(self, path):
        if not path or len(path) < 2:
            return 6
        current = path[0]
        next_position = path[1]
        delta = next_position - current
        if delta[0] == -1:
            return 0
        if delta[0] == 1:
            return 1
        if delta[1] == -1:
            return 2
        if delta[1] == 1:
            return 3
        return 6

    def _safe_target_options(self):
        options = []
        for index, (position, active) in enumerate(
            zip(self.env.target_positions, self.env.targets_active)
        ):
            if not active:
                continue
            path_to_target = self.find_path(self.env.robot_pos, position)
            path_target_to_charger = self.find_path(
                position, self.env.charger_pos
            )
            distance_to_target = self._path_distance(path_to_target)
            distance_to_charger = self._path_distance(
                path_target_to_charger
            )
            if distance_to_target is None or distance_to_charger is None:
                continue

            required_energy = (
                distance_to_target
                + 1  # COLLECT
                + distance_to_charger
                + self.safety_margin
            )
            if required_energy <= self.env.battery:
                options.append(
                    (
                        distance_to_target,
                        required_energy,
                        index,
                        path_to_target,
                    )
                )
        return sorted(options, key=lambda item: (item[0], item[1], item[2]))

    def get_action(self):
        at_charger = np.array_equal(
            self.env.robot_pos, self.env.charger_pos
        )

        for index, position in enumerate(self.env.target_positions):
            if self.env.targets_active[index] and np.array_equal(
                self.env.robot_pos, position
            ):
                return 4

        if not any(self.env.targets_active):
            path = self.find_path(
                self.env.robot_pos, self.env.charger_pos
            )
            return self._move_along(path)

        if at_charger and self.env.battery < self.env.max_battery:
            return 5

        safe_options = self._safe_target_options()
        if safe_options:
            return self._move_along(safe_options[0][3])

        path_to_charger = self.find_path(
            self.env.robot_pos, self.env.charger_pos
        )
        if at_charger:
            # A full battery with no safe target indicates an invalid scenario.
            return 6
        return self._move_along(path_to_charger)


class NearestTargetAgent(HeuristicAgent):
    """Simple greedy baseline: always pursue the nearest active target.

    Unlike ``HeuristicAgent``, this baseline does not check whether the
    remaining battery is sufficient for a safe return.  It provides the
    direct comparison requested in the assignment and exposes the value of
    explicit energy planning.
    """

    def get_action(self):
        at_charger = np.array_equal(
            self.env.robot_pos, self.env.charger_pos
        )
        for index, position in enumerate(self.env.target_positions):
            if self.env.targets_active[index] and np.array_equal(
                self.env.robot_pos, position
            ):
                return 4

        active_paths = []
        for index, (position, active) in enumerate(
            zip(self.env.target_positions, self.env.targets_active)
        ):
            if not active:
                continue
            path = self.find_path(self.env.robot_pos, position)
            distance = self._path_distance(path)
            if distance is not None:
                active_paths.append((distance, index, path))

        if active_paths:
            if at_charger and self.env.battery < self.env.max_battery:
                return 5
            active_paths.sort(key=lambda item: (item[0], item[1]))
            return self._move_along(active_paths[0][2])

        path_to_charger = self.find_path(
            self.env.robot_pos, self.env.charger_pos
        )
        return self._move_along(path_to_charger)


if __name__ == "__main__":
    from env import RobotCollectorEnv

    env = RobotCollectorEnv(scenario="random_all")
    agent = HeuristicAgent(env)
    _, _ = env.reset(seed=42)
    terminated = False
    truncated = False
    total_reward = 0.0
    recharge_count = 0

    while not (terminated or truncated):
        action = agent.get_action()
        _, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        recharge_count += int(info["recharged"])

    env.render()
    print(
        f"Sucesso: {info['is_success']} | "
        f"Recargas: {recharge_count} | "
        f"Recompensa: {total_reward:.2f}"
    )
