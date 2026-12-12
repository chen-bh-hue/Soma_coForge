"""Headless MuJoCo simulation with object-centred observations.

All public positions use metres, angles use radians, and controls use the
native MuJoCo actuator units. Arrays returned by this module are copies.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import mujoco
import numpy as np


DEFAULT_SCENE = Path(__file__).resolve().parent / "model" / "jetarm_6dof" / "grasp_scene.xml"


def _quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def _rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return _quat_multiply(_quat_multiply(q, np.r_[0.0, v]), np.array([q[0], -q[1], -q[2], -q[3]]))[1:]


@dataclass(frozen=True)
class Contact:
    geom1: str
    geom2: str
    body1: str
    body2: str
    position: np.ndarray
    normal: np.ndarray
    force: np.ndarray  # normal/tangent forces, followed by torques, in contact frame
    distance: float


@dataclass(frozen=True)
class State:
    time: float
    qpos: np.ndarray
    qvel: np.ndarray
    act: np.ndarray
    ctrl: np.ndarray
    qacc_warmstart: np.ndarray
    mocap_pos: np.ndarray
    mocap_quat: np.ndarray
    userdata: np.ndarray
    eq_active: np.ndarray


class Simulation:
    """A reusable simulation for any MJCF scene, including multi-arm scenes.

    ``object_bodies`` and ``tracked_bodies`` are MuJoCo body names. Observations
    give each tracked body pose relative to each object, which lets controllers
    consume the same layout as the number of arms changes with the scene.
    """

    def __init__(
        self,
        scene: str | Path | mujoco.MjModel,
        *,
        object_bodies: Iterable[str] = (),
        tracked_bodies: Iterable[str] = (),
        fingertip_sites: Iterable[tuple[str, str]] = (),
        control_dt: float = 0.02,
    ) -> None:
        self.scene = Path(scene).resolve() if isinstance(scene, (str, Path)) else None
        self.model = (mujoco.MjModel.from_xml_path(str(self.scene))
                      if self.scene is not None else scene)
        self.data = mujoco.MjData(self.model)
        self.object_bodies = tuple(object_bodies)
        self.tracked_bodies = tuple(tracked_bodies)
        self.fingertip_sites = tuple(fingertip_sites)
        self._object_ids = tuple(self._body_id(name) for name in self.object_bodies)
        self._tracked_ids = tuple(self._body_id(name) for name in self.tracked_bodies)
        self._fingertip_ids = tuple(tuple(self._site_id(name) for name in pair)
                                    for pair in self.fingertip_sites)
        ratio = control_dt / float(self.model.opt.timestep)
        self.substeps = int(round(ratio))
        if self.substeps < 1 or not np.isclose(ratio, self.substeps, rtol=0, atol=1e-8):
            raise ValueError("control_dt must be a positive integer multiple of the MuJoCo timestep")
        self.control_dt = self.substeps * float(self.model.opt.timestep)
        self.reset()

    @classmethod
    def from_xml_string(cls, xml: str, *, assets: dict[str, bytes] | None = None,
                        **kwargs) -> "Simulation":
        """Create a scene in memory; ``assets`` supplies referenced meshes."""
        return cls(mujoco.MjModel.from_xml_string(xml, assets=assets), **kwargs)

    def _body_id(self, name: str) -> int:
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id < 0:
            raise ValueError(f"body not found in scene: {name}")
        return int(body_id)

    def _site_id(self, name: str) -> int:
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
        if site_id < 0:
            raise ValueError(f"site not found in scene: {name}")
        return int(site_id)

    @property
    def actuator_names(self) -> tuple[str, ...]:
        return tuple(mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f"actuator_{i}"
                     for i in range(self.model.nu))

    def reset(self, *, qpos: np.ndarray | None = None, qvel: np.ndarray | None = None) -> dict:
        mujoco.mj_resetData(self.model, self.data)
        if qpos is not None:
            self.data.qpos[:] = self._vector(qpos, self.model.nq, "qpos")
        if qvel is not None:
            self.data.qvel[:] = self._vector(qvel, self.model.nv, "qvel")
        mujoco.mj_forward(self.model, self.data)
        return self.observe()

    @staticmethod
    def _vector(value: np.ndarray, size: int, name: str) -> np.ndarray:
        array = np.asarray(value, dtype=np.float64)
        if array.shape != (size,) or not np.isfinite(array).all():
            raise ValueError(f"{name} must have shape ({size},) and finite values")
        return array

    def step(self, control: np.ndarray, *, substeps: int | None = None) -> dict:
        self.data.ctrl[:] = self._vector(control, self.model.nu, "control")
        count = self.substeps if substeps is None else substeps
        if not isinstance(count, int) or count < 1:
            raise ValueError("substeps must be a positive integer")
        for _ in range(count):
            mujoco.mj_step(self.model, self.data)
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise FloatingPointError("MuJoCo state became non-finite")
        return self.observe()

    def body_pose(self, name: str) -> np.ndarray:
        body_id = self._body_id(name)
        return np.r_[self.data.xpos[body_id], self.data.xquat[body_id]].copy()

    def body_velocity(self, name: str) -> np.ndarray:
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY,
                                 self._body_id(name), velocity, 0)
        return np.r_[velocity[3:], velocity[:3]]  # linear xyz, angular xyz, world frame

    def relative_pose(self, object_body: str, other_body: str) -> np.ndarray:
        return self._relative_to_object(self.body_pose(object_body), self.body_pose(other_body))

    @staticmethod
    def _relative_to_object(object_pose: np.ndarray, other_pose: np.ndarray) -> np.ndarray:
        inverse = object_pose[3:] * np.array([1.0, -1.0, -1.0, -1.0])
        return np.r_[_rotate(inverse, other_pose[:3] - object_pose[:3]),
                     _quat_multiply(inverse, other_pose[3:])]

    def _site_velocity(self, site_id: int) -> np.ndarray:
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, site_id)
        return np.r_[jacp @ self.data.qvel, jacr @ self.data.qvel]

    def _contact_lines(self) -> dict[str, np.ndarray]:
        endpoints, poses, lengths, velocities, rates = [], [], [], [], []
        for left_id, right_id in self._fingertip_ids:
            left, right = self.data.site_xpos[left_id].copy(), self.data.site_xpos[right_id].copy()
            left_v, right_v = self._site_velocity(left_id), self._site_velocity(right_id)
            displacement = right - left
            length = float(np.linalg.norm(displacement))
            if length < 1e-9:
                raise ValueError("fingertip sites coincide; contact line is undefined")
            direction = displacement / length
            reference = self.data.site_xmat[left_id].reshape(3, 3)[:, 0]
            second = reference - np.dot(reference, direction) * direction
            if np.linalg.norm(second) < 1e-7:
                reference = np.eye(3)[np.argmin(np.abs(direction))]
                second = reference - np.dot(reference, direction) * direction
            second /= np.linalg.norm(second)
            frame = np.column_stack((direction, second, np.cross(direction, second)))
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, frame.ravel())
            endpoints.append(np.stack((left, right)))
            poses.append(np.r_[0.5 * (left + right), quat])
            lengths.append(length)
            relative_velocity = right_v[:3] - left_v[:3]
            # Direction rate fixes two angular components; the reference site
            # supplies rotation about the contact line itself.
            angular = np.cross(direction, relative_velocity) / length
            angular += np.dot(left_v[3:], direction) * direction
            velocities.append(np.r_[0.5 * (left_v[:3] + right_v[:3]), angular])
            rates.append(float(np.dot(direction, relative_velocity)))
        count = len(self._fingertip_ids)
        return {
            "contact_line_endpoints": np.asarray(endpoints, dtype=float).reshape(count, 2, 3),
            "contact_line_pose": np.asarray(poses, dtype=float).reshape(count, 7),
            "contact_line_length": np.asarray(lengths, dtype=float),
            "contact_line_velocity": np.asarray(velocities, dtype=float).reshape(count, 6),
            "contact_line_length_rate": np.asarray(rates, dtype=float),
        }

    def contacts(self) -> list[Contact]:
        result = []
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            force = np.zeros(6)
            mujoco.mj_contactForce(self.model, self.data, i, force)
            body1 = int(self.model.geom_bodyid[contact.geom1])
            body2 = int(self.model.geom_bodyid[contact.geom2])
            result.append(Contact(
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1) or str(contact.geom1),
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2) or str(contact.geom2),
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body1) or "world",
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body2) or "world",
                contact.pos.copy(), contact.frame[:3].copy(), force, float(contact.dist),
            ))
        return result

    def observe(self) -> dict:
        objects = np.stack([self.body_pose(name) for name in self.object_bodies]) if self.object_bodies else np.empty((0, 7))
        velocities = np.stack([self.body_velocity(name) for name in self.object_bodies]) if self.object_bodies else np.empty((0, 6))
        tracked = np.stack([self.body_pose(name) for name in self.tracked_bodies]) if self.tracked_bodies else np.empty((0, 7))
        relative = np.array([[self.relative_pose(obj, body) for body in self.tracked_bodies]
                             for obj in self.object_bodies], dtype=float).reshape(len(self.object_bodies), len(self.tracked_bodies), 7)
        lines = self._contact_lines()
        relative_lines = np.array([[self._relative_to_object(obj, line)
                                    for line in lines["contact_line_pose"]]
                                   for obj in objects], dtype=float).reshape(
                                       len(self.object_bodies), len(self.fingertip_sites), 7)
        return {
            "time": float(self.data.time), "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(), "ctrl": self.data.ctrl.copy(),
            "object_pose": objects, "object_velocity": velocities,
            "tracked_pose": tracked, "relative_pose": relative,
            "relative_contact_line_pose": relative_lines,
            **lines,
        }

    def set_free_body_pose(self, body: str, pose: np.ndarray, velocity: np.ndarray | None = None) -> None:
        body_id = self._body_id(body)
        if self.model.body_jntnum[body_id] != 1:
            raise ValueError(f"{body} must have exactly one free joint")
        joint_id = int(self.model.body_jntadr[body_id])
        if self.model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"{body} must have a free joint")
        pose = self._vector(pose, 7, "pose")
        if not np.isclose(np.linalg.norm(pose[3:]), 1.0, atol=1e-6):
            raise ValueError("pose quaternion must be unit length")
        address = int(self.model.jnt_qposadr[joint_id])
        self.data.qpos[address:address + 7] = pose
        if velocity is not None:
            dof = int(self.model.jnt_dofadr[joint_id])
            self.data.qvel[dof:dof + 6] = self._vector(velocity, 6, "velocity")
        mujoco.mj_forward(self.model, self.data)

    def snapshot(self) -> State:
        d = self.data
        return State(float(d.time), *(getattr(d, name).copy() for name in (
            "qpos", "qvel", "act", "ctrl", "qacc_warmstart", "mocap_pos",
            "mocap_quat", "userdata", "eq_active")))

    def restore(self, state: State) -> dict:
        self.data.time = state.time
        for name in ("qpos", "qvel", "act", "ctrl", "qacc_warmstart", "mocap_pos",
                     "mocap_quat", "userdata", "eq_active"):
            getattr(self.data, name)[:] = getattr(state, name)
        mujoco.mj_forward(self.model, self.data)
        return self.observe()

    def rollout(self, controls: Iterable[np.ndarray]) -> list[dict]:
        """Predict from the current state and restore it, for MPC candidates."""
        saved = self.snapshot()
        try:
            return [self.step(control) for control in controls]
        finally:
            self.restore(saved)


class SomaSimulation(Simulation):
    """The existing seven-piece, one-JetArm example as a programmatic scene."""

    def __init__(self, *, edge: float = 0.02, control_dt: float = 0.02) -> None:
        from . import grasp

        self.edge = self._edge(edge)
        super().__init__(DEFAULT_SCENE, object_bodies=(f"soma{i}" for i in range(1, 8)),
                         tracked_bodies=("l_out_link", "r_out_link"),
                         fingertip_sites=(("left_fingertip", "right_fingertip"),),
                         control_dt=control_dt)
        grasp.configure_collision(self.model)
        self.index = grasp.load_index(self.model)
        self.reset()

    @staticmethod
    def _edge(edge: float) -> float:
        if not np.isfinite(edge) or edge <= 0:
            raise ValueError("edge must be a positive finite length in metres")
        return float(edge)

    def reset(self, *, edge: float | None = None) -> dict:
        from . import grasp

        if edge is not None:
            self.edge = self._edge(edge)
        if not hasattr(self, "index"):
            return super().reset()
        grasp.park(self.model, self.data, self.index, self.edge)
        return self.observe()

    def plan_grasp(self, piece_index: int) -> dict | None:
        from . import grasp

        if not 0 <= piece_index < len(self.index.pieces):
            raise IndexError(piece_index)
        return grasp.plan_grasp(self.model, self.data, self.index, piece_index, self.edge)

    def object_points(self, piece_index: int) -> np.ndarray:
        """Cube corner point cloud in the object's local frame, in metres."""
        from . import grasp

        if not 0 <= piece_index < len(grasp.PIECES):
            raise IndexError(piece_index)
        corners = np.array([[x, y, z] for x in (-0.5, 0.5)
                            for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
        points = [self.edge * (np.asarray(voxel) + corners)
                  for voxel in grasp.PIECES[piece_index]["voxels"]]
        return np.unique(np.concatenate(points), axis=0)
