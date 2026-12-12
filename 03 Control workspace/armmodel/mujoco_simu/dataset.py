"""Trajectory collection for object dynamics learning.

The default model input contains motion only. MuJoCo contact forces are stored
in a separate optional label table and never added to ``training_windows``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .simulation import Simulation


OBSERVATION_KEYS = (
    "qpos", "qvel", "ctrl", "object_pose", "object_velocity",
    "tracked_pose", "relative_pose", "relative_contact_line_pose", "contact_line_endpoints",
    "contact_line_pose", "contact_line_length", "contact_line_velocity",
    "contact_line_length_rate",
)


@dataclass
class Trajectory:
    """T+1 observations, T controls, optional sparse contact labels."""

    observations: dict[str, np.ndarray]
    actions: np.ndarray
    contact_step: np.ndarray
    contact_geom: np.ndarray
    contact_position: np.ndarray
    contact_force: np.ndarray

    def save_npz(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{f"obs_{key}": value for key, value in self.observations.items()},
                            actions=self.actions, contact_step=self.contact_step,
                            contact_geom=self.contact_geom, contact_position=self.contact_position,
                            contact_force=self.contact_force)


def collect_trajectory(
    simulation: Simulation,
    policy: Callable[[dict], np.ndarray],
    steps: int,
    *,
    contact_labels: bool = False,
) -> Trajectory:
    """Run a policy from the current simulator state without opening a viewer."""
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    observations = [simulation.observe()]
    actions = []
    labels = []
    for step in range(steps):
        action = np.asarray(policy(observations[-1]), dtype=float).copy()
        observations.append(simulation.step(action))
        actions.append(action)
        if contact_labels:
            for contact in simulation.contacts():
                labels.append((step, contact.geom1, contact.geom2,
                               contact.position.copy(), contact.force.copy()))
    return Trajectory(
        {key: np.stack([obs[key] for obs in observations]) for key in ("time", *OBSERVATION_KEYS)},
        np.stack(actions),
        np.array([row[0] for row in labels], dtype=np.int64),
        np.array([[row[1], row[2]] for row in labels], dtype="U128").reshape(-1, 2),
        np.array([row[3] for row in labels], dtype=float).reshape(-1, 3),
        np.array([row[4] for row in labels], dtype=float).reshape(-1, 6),
    )


def training_windows(trajectory: Trajectory, *, object_index: int, history: int, horizon: int) -> dict[str, np.ndarray]:
    """Return fixed windows for a learned dynamics model.

    Object state is [position(3), quaternion wxyz(4), linear velocity(3),
    angular velocity(3)]. Each arm state is [line centre(3), quaternion(4),
    length(1), linear/angular velocity(6), length rate(1)].
    """
    if history < 1 or horizon < 1:
        raise ValueError("history and horizon must be positive")
    obs = trajectory.observations
    if not 0 <= object_index < obs["object_pose"].shape[1]:
        raise IndexError(object_index)
    object_state = np.concatenate((obs["object_pose"][:, object_index],
                                   obs["object_velocity"][:, object_index]), axis=-1)
    arm_state = np.concatenate((obs["contact_line_pose"],
                                obs["contact_line_length"][..., None],
                                obs["contact_line_velocity"],
                                obs["contact_line_length_rate"][..., None]), axis=-1)
    count = len(object_state) - history - horizon + 1
    if count < 1:
        raise ValueError("trajectory is too short for the requested window")
    return {
        "object_history": np.stack([object_state[i:i + history] for i in range(count)]),
        "contact_history": np.stack([arm_state[i:i + history] for i in range(count)]),
        "future_object": np.stack([object_state[i + history:i + history + horizon]
                                   for i in range(count)]),
    }
