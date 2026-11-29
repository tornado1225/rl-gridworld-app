from __future__ import annotations

import random
from typing import Optional


class GridWorld:
    ACTIONS = {
        0: (-1, 0),   # 上
        1: (1, 0),    # 下
        2: (0, -1),   # 左
        3: (0, 1),    # 右
    }

    ACTION_NAMES = {
        0: "上",
        1: "下",
        2: "左",
        3: "右",
    }

    def __init__(
        self,
        size: int = 6,
        obstacle_count: int = 5,
        step_penalty: float = -0.05,
        obstacle_penalty: float = -1.0,
        goal_reward: float = 10.0,
        max_steps: Optional[int] = None,
        seed: int = 42,
    ):
        if size < 3:
            raise ValueError("グリッドサイズは3以上にしてください。")

        max_obstacles = size * size - 2
        if not 0 <= obstacle_count <= max_obstacles:
            raise ValueError(
                f"障害物数は0以上{max_obstacles}以下にしてください。"
            )

        self.size = size
        self.start = (0, 0)
        self.goal = (size - 1, size - 1)

        self.step_penalty = step_penalty
        self.obstacle_penalty = obstacle_penalty
        self.goal_reward = goal_reward
        self.max_steps = max_steps or size * size * 4

        self.random = random.Random(seed)
        self.obstacles = self._generate_obstacles(obstacle_count)

        self.agent_position = self.start
        self.steps = 0

    def _generate_obstacles(self, count: int) -> set[tuple[int, int]]:
        candidates = [
            (row, col)
            for row in range(self.size)
            for col in range(self.size)
            if (row, col) not in {self.start, self.goal}
        ]

        for _ in range(500):
            obstacles = set(self.random.sample(candidates, count))

            if self._path_exists(obstacles):
                return obstacles

        raise RuntimeError(
            "スタートからゴールまで到達可能な障害物配置を生成できませんでした。"
        )

    def _path_exists(self, obstacles: set[tuple[int, int]]) -> bool:
        queue = [self.start]
        visited = {self.start}

        while queue:
            position = queue.pop(0)

            if position == self.goal:
                return True

            for delta_row, delta_col in self.ACTIONS.values():
                next_position = (
                    position[0] + delta_row,
                    position[1] + delta_col,
                )

                if not self._inside(next_position):
                    continue

                if next_position in obstacles:
                    continue

                if next_position in visited:
                    continue

                visited.add(next_position)
                queue.append(next_position)

        return False

    def _inside(self, position: tuple[int, int]) -> bool:
        row, col = position

        return (
            0 <= row < self.size
            and 0 <= col < self.size
        )

    def reset(self) -> int:
        self.agent_position = self.start
        self.steps = 0

        return self.state_to_index(self.agent_position)

    def state_to_index(self, position: tuple[int, int]) -> int:
        row, col = position
        return row * self.size + col

    def index_to_state(self, state: int) -> tuple[int, int]:
        return divmod(state, self.size)

    @property
    def state_count(self) -> int:
        return self.size * self.size

    @property
    def action_count(self) -> int:
        return len(self.ACTIONS)

    def step(
        self,
        action: int,
    ) -> tuple[int, float, bool, dict]:
        if action not in self.ACTIONS:
            raise ValueError(f"不正な行動です: {action}")

        self.steps += 1

        delta_row, delta_col = self.ACTIONS[action]

        next_position = (
            self.agent_position[0] + delta_row,
            self.agent_position[1] + delta_col,
        )

        reward = self.step_penalty
        hit_obstacle = False
        hit_wall = False

        if not self._inside(next_position):
            next_position = self.agent_position
            reward = self.obstacle_penalty
            hit_wall = True

        elif next_position in self.obstacles:
            next_position = self.agent_position
            reward = self.obstacle_penalty
            hit_obstacle = True

        self.agent_position = next_position

        reached_goal = self.agent_position == self.goal

        if reached_goal:
            reward = self.goal_reward

        truncated = self.steps >= self.max_steps
        done = reached_goal or truncated

        info = {
            "position": self.agent_position,
            "reached_goal": reached_goal,
            "truncated": truncated,
            "hit_obstacle": hit_obstacle,
            "hit_wall": hit_wall,
        }

        return (
            self.state_to_index(self.agent_position),
            reward,
            done,
            info,
        )
