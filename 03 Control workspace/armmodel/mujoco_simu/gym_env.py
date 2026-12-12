"""Gymnasium adapter for object-centred reinforcement learning."""

from __future__ import annotations

from collections.abc import Callable

import gymnasium as gym
import numpy as np

from .simulation import Simulation, SomaSimulation


class ObjectGoalEnv(gym.Env):
    """Continuous actuator-target control toward a specified object position.

    Actions are normalized to [-1, 1] then mapped to ``control_low/high``.
    The reward is negative Euclidean position error in metres plus a success
    bonus. Override ``reward_fn`` for other manipulation tasks.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        simulation: Simulation,
        *,
        object_index: int,
        goal_position: np.ndarray,
        control_low: np.ndarray,
        control_high: np.ndarray,
        max_episode_steps: int = 250,
        success_tolerance: float = 0.01,
        reward_fn: Callable[[dict, np.ndarray], float] | None = None,
    ) -> None:
        super().__init__()
        self.simulation = simulation
        self.object_index = object_index
        if not 0 <= object_index < len(simulation.object_bodies):
            raise IndexError(object_index)
        self.goal_position = simulation._vector(goal_position, 3, "goal_position")
        self.low = simulation._vector(control_low, simulation.model.nu, "control_low")
        self.high = simulation._vector(control_high, simulation.model.nu, "control_high")
        if np.any(self.low >= self.high):
            raise ValueError("control_low must be smaller than control_high")
        if max_episode_steps < 1 or success_tolerance <= 0:
            raise ValueError("max_episode_steps and success_tolerance must be positive")
        self.max_episode_steps = max_episode_steps
        self.success_tolerance = success_tolerance
        self.reward_fn = reward_fn
        self.elapsed_steps = 0
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(simulation.model.nu,), dtype=np.float32)
        initial = self._flatten(simulation.observe())
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=initial.shape, dtype=np.float32)

    def _flatten(self, observation: dict) -> np.ndarray:
        return np.concatenate((observation["qpos"], observation["qvel"],
                               observation["object_pose"].ravel(),
                               observation["object_velocity"].ravel(),
                               observation["contact_line_pose"].ravel(),
                               observation["contact_line_length"].ravel(),
                               observation["contact_line_velocity"].ravel(),
                               observation["contact_line_length_rate"].ravel(),
                               self.goal_position)).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.elapsed_steps = 0
        observation = self.simulation.reset()
        return self._flatten(observation), {"raw_observation": observation}

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError(f"action must have shape {self.action_space.shape} and finite values")
        action = np.clip(action, -1.0, 1.0)
        control = self.low + 0.5 * (action + 1.0) * (self.high - self.low)
        observation = self.simulation.step(control)
        self.elapsed_steps += 1
        error = float(np.linalg.norm(observation["object_pose"][self.object_index, :3] - self.goal_position))
        success = error <= self.success_tolerance
        reward = (float(self.reward_fn(observation, self.goal_position)) if self.reward_fn
                  else -error + float(success))
        info = {"distance": error, "success": success, "raw_observation": observation}
        return self._flatten(observation), reward, success, self.elapsed_steps >= self.max_episode_steps, info


def make_soma_goal_env(*, piece_index: int = 0, goal_position: np.ndarray,
                       edge: float = 0.02, max_episode_steps: int = 250) -> ObjectGoalEnv:
    """Convenience factory for the bundled JetArm and seven-piece scene."""
    simulation = SomaSimulation(edge=edge)
    low = np.array([-0.6, -0.6, -np.pi, *([-2.09] * 5), np.deg2rad(-5.0)])
    high = np.array([0.6, 0.6, np.pi, *([2.09] * 5), 1.57])
    return ObjectGoalEnv(simulation, object_index=piece_index, goal_position=goal_position,
                         control_low=low, control_high=high,
                         max_episode_steps=max_episode_steps)
