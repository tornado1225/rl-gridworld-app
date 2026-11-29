from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from env import GridWorld


@dataclass
class TrainingResult:
    q_table: np.ndarray
    rewards: list[float]
    success_history: list[int]
    epsilon_history: list[float]


class QLearningAgent:
    def __init__(
        self,
        state_count: int,
        action_count: int,
        learning_rate: float = 0.1,
        discount_factor: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        seed: int = 42,
    ):
        self.state_count = state_count
        self.action_count = action_count

        self.learning_rate = learning_rate
        self.discount_factor = discount_factor

        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.rng = np.random.default_rng(seed)

        self.q_table = np.zeros(
            (state_count, action_count),
            dtype=np.float64,
        )

    def select_action(self, state: int, training: bool = True) -> int:
        if training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.action_count))

        q_values = self.q_table[state]
        max_value = np.max(q_values)

        best_actions = np.flatnonzero(
            np.isclose(q_values, max_value)
        )

        return int(self.rng.choice(best_actions))

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool,
    ) -> None:
        current_q = self.q_table[state, action]

        if done:
            target = reward
        else:
            next_max_q = np.max(self.q_table[next_state])

            target = (
                reward
                + self.discount_factor * next_max_q
            )

        self.q_table[state, action] = (
            current_q
            + self.learning_rate * (target - current_q)
        )

    def decay_epsilon(self) -> None:
        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay,
        )

    def train(
        self,
        env: GridWorld,
        episodes: int,
    ) -> TrainingResult:
        rewards = []
        success_history = []
        epsilon_history = []

        for _ in range(episodes):
            state = env.reset()
            total_reward = 0.0
            reached_goal = False

            while True:
                action = self.select_action(
                    state,
                    training=True,
                )

                next_state, reward, done, info = env.step(action)

                self.update(
                    state=state,
                    action=action,
                    reward=reward,
                    next_state=next_state,
                    done=done,
                )

                state = next_state
                total_reward += reward

                if info["reached_goal"]:
                    reached_goal = True

                if done:
                    break

            rewards.append(total_reward)
            success_history.append(int(reached_goal))
            epsilon_history.append(self.epsilon)

            self.decay_epsilon()

        return TrainingResult(
            q_table=self.q_table.copy(),
            rewards=rewards,
            success_history=success_history,
            epsilon_history=epsilon_history,
        )

    def get_greedy_path(
        self,
        env: GridWorld,
    ) -> tuple[list[tuple[int, int]], float, bool]:
        state = env.reset()

        path = [env.agent_position]
        total_reward = 0.0
        visited_count = {}

        for _ in range(env.max_steps):
            visited_count[state] = visited_count.get(state, 0) + 1

            if visited_count[state] > 4:
                break

            action = self.select_action(
                state,
                training=False,
            )

            next_state, reward, done, info = env.step(action)

            total_reward += reward
            state = next_state
            path.append(env.agent_position)

            if done:
                return (
                    path,
                    total_reward,
                    info["reached_goal"],
                )

        return path, total_reward, False
