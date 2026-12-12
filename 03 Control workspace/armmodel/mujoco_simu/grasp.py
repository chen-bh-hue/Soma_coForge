"""索玛积木的摆放、夹取规划和物理执行。

积木按方块单元边长缩放。可选 1.5、2、3、4 cm。每块积木是一组方块刚体，
夹爪只夹一个两侧露空的方块，避免凸包把凹槽填上。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import brentq, least_squares

from . import _inverse_kinematics as ik
from . import _kinematics as kin

SCENE = Path(__file__).resolve().parent / "model" / "jetarm_6dof" / "grasp_scene.xml"

SIZES_CM = (1.5, 2.0, 3.0, 4.0)
DENSITY = 650.0
Y_FRONT = 0.17
GAP = 0.07
GROUND_Z = (kin.WHEEL_AXIS_Z - 0.5 * kin.WHEEL_RADIUS) / 1000.0
# 底盘的 x、y 几乎不参与姿态代价，否则远处的积木会把逆解留在车体原点。
_GRASP_WEIGHTS = np.array([0.001, 0.001, 0.02, 0.02, 0.02, 0.02, 0.02, 0.03, 0.06])

# 网格坐标 (i, j, k)。夹爪沿水平的一根轴对捏，这一轴上相邻的格子必须是空的。
PIECES = (
    {"name": "索玛 1", "rgba": (0.80, 0.22, 0.18, 1.0), "voxels": ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1))},
    {"name": "索玛 2", "rgba": (0.90, 0.48, 0.12, 1.0), "voxels": ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1))},
    {"name": "索玛 3", "rgba": (0.92, 0.78, 0.18, 1.0), "voxels": ((-1, 0, 0), (-1, 0, 1), (-1, 1, 0))},
    {"name": "索玛 4", "rgba": (0.25, 0.62, 0.32, 1.0), "voxels": ((-2, 0, 0), (-1, 0, 0), (-1, 0, 1), (-1, 1, 0))},
    {"name": "索玛 5", "rgba": (0.18, 0.62, 0.72, 1.0), "voxels": ((0, 0, 0), (1, 0, 0), (1, 0, 1), (2, 0, 0))},
    {"name": "索玛 6", "rgba": (0.22, 0.38, 0.78, 1.0), "voxels": ((0, 0, 1), (1, 0, 0), (1, 0, 1), (2, 0, 0))},
    {"name": "索玛 7", "rgba": (0.55, 0.28, 0.72, 1.0), "voxels": ((0, 0, 0), (0, 0, 1), (1, 0, 0), (2, 0, 0))},
)

ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5")
GRIP_JOINTS = (
    ("r_joint", 1.0),
    ("l_joint", -1.0),
    ("l_in_joint", -1.0),
    ("l_out_joint", 1.0),
    ("r_in_joint", -1.0),
    ("r_out_joint", 1.0),
)
FINGER_BODIES = ("l_out_link", "r_out_link")
ACTUATOR_NAMES = ("ax", "ay", "ayaw", "a1", "a2", "a3", "a4", "a5", "ag")


def gripper_rad(q6_deg: float) -> float:
    """Map the real servo angle to the URDF linkage's positive opening branch.

    The real servo is about +10 degrees in the pictured open pose, while the
    URDF r_joint is about +80 degrees there. Its CAD zero is offset by 90 deg.
    """
    if not -5.0 <= q6_deg <= 90.0:
        raise ValueError("gripper servo angle must be between -5 and 90 degrees")
    return float(np.deg2rad(90.0 - q6_deg))


def _jid(model: mujoco.MjModel, name: str) -> int:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if joint_id < 0:
        raise RuntimeError(f"模型里没有关节 {name}")
    return int(joint_id)


def _bid(model: mujoco.MjModel, name: str) -> int:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if body_id < 0:
        raise RuntimeError(f"模型里没有刚体 {name}")
    return int(body_id)


def _gid(model: mujoco.MjModel, name: str) -> int:
    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    if geom_id < 0:
        raise RuntimeError(f"模型里没有几何 {name}")
    return int(geom_id)


@dataclass
class Index:
    addresses: dict[str, int]
    actuators: dict[str, int]
    pieces: list[dict]
    finger_geoms: dict[str, list[int]]


def load_index(model: mujoco.MjModel) -> Index:
    names = ("x", "y", "yaw", *ARM_JOINTS, *(name for name, _ in GRIP_JOINTS))
    addresses = {name: int(model.jnt_qposadr[_jid(model, name)]) for name in names}
    actuators = {
        name: int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name))
        for name in ACTUATOR_NAMES
    }
    pieces = []
    for number, piece in enumerate(PIECES, start=1):
        voxels = [tuple(voxel) for voxel in piece["voxels"]]
        geoms = []
        bodies = []
        for voxel_index in range(len(voxels)):
            bodies.append(_bid(model, f"soma{number}_b{voxel_index}"))
            geoms.append(_gid(model, f"soma{number}_g{voxel_index}"))
        pieces.append(
            {
                "name": piece["name"],
                "rgba": np.array(piece["rgba"], dtype=float),
                "voxels": voxels,
                "body": _bid(model, f"soma{number}"),
                "joint": int(model.jnt_qposadr[_jid(model, f"soma{number}_free")]),
                "bodies": bodies,
                "geoms": geoms,
            }
        )
    finger_geoms = {}
    for body_name in ("l_out_link", "r_out_link"):
        body_id = _bid(model, body_name)
        finger_geoms[body_name] = [
            geom
            for geom in range(model.ngeom)
            if int(model.geom_bodyid[geom]) == body_id and int(model.geom_group[geom]) == 3
        ]
    return Index(addresses, actuators, pieces, finger_geoms)


def configure_collision(model: mujoco.MjModel) -> None:
    """手指只碰积木，积木碰地面和其他积木，手臂其余部分不参与碰撞。"""
    finger_bodies = { _bid(model, name) for name in FINGER_BODIES }
    for geom in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""
        body = int(model.geom_bodyid[geom])
        if body in finger_bodies and int(model.geom_group[geom]) == 3:
            model.geom_contype[geom] = 2
            model.geom_conaffinity[geom] = 1
            model.geom_condim[geom] = 6
            model.geom_friction[geom] = [2.0, 0.12, 0.02]
            model.geom_margin[geom] = 0.0004
            model.geom_solref[geom] = [0.01, 1.0]
            model.geom_solimp[geom] = [0.92, 0.98, 0.001, 0.5, 2.0]
        elif name.startswith("soma"):
            model.geom_contype[geom] = 1
            model.geom_conaffinity[geom] = 3
            model.geom_condim[geom] = 6
            model.geom_friction[geom] = [1.8, 0.08, 0.01]
            model.geom_margin[geom] = 0.0003
            model.geom_solref[geom] = [0.01, 1.0]
            model.geom_solimp[geom] = [0.92, 0.98, 0.001, 0.5, 2.0]
        elif name == "floor":
            model.geom_friction[geom] = [1.2, 0.01, 0.001]
        else:
            model.geom_contype[geom] = 0
            model.geom_conaffinity[geom] = 0
    for joint in range(model.njnt):
        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint) or ""
        if not joint_name.startswith("soma"):
            continue
        dof = int(model.jnt_dofadr[joint])
        model.dof_armature[dof : dof + 6] = 5e-6


def grasp_sites(voxels: list[tuple[int, int, int]]) -> list[tuple[int, tuple[int, int, int]]]:
    """返回 (夹持轴, 格子)。轴 0 是 x，轴 1 是 y。

    夹持轴两侧必须是空的。优先夹没有方块垫在下面、靠近质心的格子，
    这样抬起时积木不会绕指尖转出去。
    """
    occupied = set(voxels)
    centroid = np.mean(np.array(voxels, dtype=float), axis=0)
    ranked = []
    for axis in (0, 1):
        for voxel in voxels:
            i, j, k = voxel
            if axis == 0 and ((i - 1, j, k) in occupied or (i + 1, j, k) in occupied):
                continue
            if axis == 1 and ((i, j - 1, k) in occupied or (i, j + 1, k) in occupied):
                continue
            if axis == 0:
                sides = int((i, j - 1, k) in occupied) + int((i, j + 1, k) in occupied)
            else:
                sides = int((i - 1, j, k) in occupied) + int((i + 1, j, k) in occupied)
            stacked = int((i, j, k - 1) in occupied) + int((i, j, k + 1) in occupied)
            offset = float(np.hypot(i - centroid[0], j - centroid[1]))
            ranked.append((stacked, sides, offset, axis, voxel))
    ranked.sort(key=lambda item: (item[0], item[1], item[2]))
    return [(axis, voxel) for _, _, _, axis, voxel in ranked]


def layout(edge: float) -> list[np.ndarray]:
    """每块积木父刚体的世界坐标，使最靠近车体的一面停在同一条线上，并排不重叠。"""
    widths = []
    for piece in PIECES:
        xs = [voxel[0] for voxel in piece["voxels"]]
        widths.append((max(xs) - min(xs) + 1) * edge)
    cursor = -0.5 * (sum(widths) + GAP * (len(PIECES) - 1))
    origins = []
    for piece, width in zip(PIECES, widths):
        xs = [voxel[0] for voxel in piece["voxels"]]
        ys = [voxel[1] for voxel in piece["voxels"]]
        origin = np.array(
            [
                cursor - min(xs) * edge + 0.5 * edge,
                Y_FRONT - min(ys) * edge + 0.5 * edge,
                GROUND_Z + 0.5 * edge,
            ]
        )
        origins.append(origin)
        cursor += width + GAP
    return origins


def place_pieces(model: mujoco.MjModel, data: mujoco.MjData, index: Index, edge: float) -> None:
    """按边长改方块尺寸、质量和摆放位置。自由关节回到该位置。"""
    origins = layout(edge)
    mass = DENSITY * edge ** 3
    inertia = mass * edge * edge / 6.0
    for piece, origin in zip(index.pieces, origins):
        for body, geom, voxel in zip(piece["bodies"], piece["geoms"], piece["voxels"]):
            model.body_pos[body] = np.array(voxel, dtype=float) * edge
            model.body_mass[body] = mass
            model.body_inertia[body] = [inertia, inertia, inertia]
            model.geom_size[geom] = [0.5 * edge, 0.5 * edge, 0.5 * edge]
            model.geom_pos[geom] = 0.0
        address = piece["joint"]
        data.qpos[address : address + 3] = origin
        data.qpos[address + 3 : address + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[:] = 0.0


def highlight(model: mujoco.MjModel, index: Index, selected: int) -> None:
    for number, piece in enumerate(index.pieces):
        color = piece["rgba"].copy()
        if number == selected:
            color[:3] = np.clip(color[:3] * 1.15 + 0.15, 0.0, 1.0)
        else:
            color[:3] *= 0.72
        for geom in piece["geoms"]:
            model.geom_rgba[geom] = color


def write_qpos(data: mujoco.MjData, index: Index, state: np.ndarray, grip: float) -> None:
    base, arm = kin.split_state(state)
    data.qpos[index.addresses["x"]] = base[0] / 1000.0
    data.qpos[index.addresses["y"]] = base[1] / 1000.0
    data.qpos[index.addresses["yaw"]] = np.deg2rad(base[2])
    for joint_index, name in enumerate(ARM_JOINTS):
        data.qpos[index.addresses[name]] = np.deg2rad(arm[joint_index])
    for name, sign in GRIP_JOINTS:
        data.qpos[index.addresses[name]] = sign * grip


def write_ctrl(data: mujoco.MjData, index: Index, state: np.ndarray, grip: float) -> None:
    base, arm = kin.split_state(state)
    data.ctrl[index.actuators["ax"]] = base[0] / 1000.0
    data.ctrl[index.actuators["ay"]] = base[1] / 1000.0
    data.ctrl[index.actuators["ayaw"]] = np.deg2rad(base[2])
    for joint_index, name in enumerate(("a1", "a2", "a3", "a4", "a5")):
        data.ctrl[index.actuators[name]] = np.deg2rad(arm[joint_index])
    data.ctrl[index.actuators["ag"]] = grip


def read_state(data: mujoco.MjData, index: Index) -> np.ndarray:
    state = np.zeros(9)
    state[0] = data.qpos[index.addresses["x"]] * 1000.0
    state[1] = data.qpos[index.addresses["y"]] * 1000.0
    state[2] = np.rad2deg(data.qpos[index.addresses["yaw"]])
    for joint_index, name in enumerate(ARM_JOINTS):
        state[3 + joint_index] = np.rad2deg(data.qpos[index.addresses[name]])
    state[8] = 90.0 - np.rad2deg(data.qpos[index.addresses["r_joint"]])
    return state


def park(model: mujoco.MjModel, data: mujoco.MjData, index: Index, edge: float) -> None:
    """机械臂回零、夹爪张开，积木回到桌面摆放。"""
    mujoco.mj_resetData(model, data)
    place_pieces(model, data, index, edge)
    opening = gripper_rad(0.0)
    write_qpos(data, index, np.zeros(9), opening)
    write_ctrl(data, index, np.zeros(9), opening)
    mujoco.mj_forward(model, data)


def _tip_midpoint(data: mujoco.MjData, model: mujoco.MjModel) -> np.ndarray:
    left = data.site_xpos[model.site("left_fingertip").id]
    right = data.site_xpos[model.site("right_fingertip").id]
    return 0.5 * (left + right)


def _finger_clearance(model: mujoco.MjModel, data: mujoco.MjData, index: Index, cube_geoms) -> tuple[float, float]:
    """左右指尖到这组方块的最近距离，单位米。正值是间隙，负值是嵌入。"""
    fromto = np.zeros(6)
    geoms = (cube_geoms,) if isinstance(cube_geoms, (int, np.integer)) else cube_geoms
    distances = []
    for body_name in ("l_out_link", "r_out_link"):
        nearest = 1.0
        for finger in index.finger_geoms[body_name]:
            for geom in geoms:
                distance = float(mujoco.mj_geomDistance(model, data, finger, int(geom), 0.08, fromto))
                nearest = min(nearest, distance)
        distances.append(nearest)
    return distances[0], distances[1]


def _tip_points(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    return np.array([data.site_xpos[model.site(name).id]
                     for name in ("left_fingertip", "right_fingertip")])


def _q6_for_width(model: mujoco.MjModel, data: mujoco.MjData,
                  index: Index, width_mm: float) -> float:
    state = np.zeros(9)

    def gap(q6: float) -> float:
        state[8] = q6
        write_qpos(data, index, state, gripper_rad(q6))
        mujoco.mj_forward(model, data)
        return float(np.linalg.norm(np.diff(_tip_points(model, data), axis=0)) * 1000.0)

    low, high = gap(90.0), gap(0.0)
    if not low <= width_mm <= high:
        raise ValueError(f"contact-line width {width_mm} mm is outside the URDF gripper range")
    return float(brentq(lambda q6: gap(q6) - width_mm, 0.0, 90.0))


def _solve_pose(model: mujoco.MjModel, data: mujoco.MjData, index: Index,
                segment: np.ndarray, seed: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit the actual MuJoCo fingertip sites to a requested contact line."""
    left, right = kin.contacts_from_segment(segment, 1.0)
    target = np.array([left, right]) / 1000.0
    target_mid = target.mean(axis=0)
    target_delta = target[1] - target[0]
    q6 = _q6_for_width(model, data, index, float(segment[5]))
    start = seed.copy()
    if np.max(np.abs(start[3:8])) < 1e-3:
        result = ik.inverse_contacts(left, right, state0=start, state_ref=start,
                                     weights=_GRASP_WEIGHTS, tol_mm=1.5,
                                     max_nfev=160)
        start = np.asarray(result["state"], dtype=float)
    start[8] = q6
    reference = np.deg2rad(start[2:8])
    lower = np.r_[-np.pi, [model.jnt_range[model.joint(name).id, 0]
                             for name in ARM_JOINTS]]
    upper = np.r_[np.pi, [model.jnt_range[model.joint(name).id, 1]
                           for name in ARM_JOINTS]]

    def evaluate(angles: np.ndarray) -> np.ndarray:
        state = start.copy()
        state[2:8] = np.rad2deg(angles)
        write_qpos(data, index, state, gripper_rad(q6))
        mujoco.mj_forward(model, data)
        return _tip_points(model, data)

    def residual(angles: np.ndarray) -> np.ndarray:
        tips = evaluate(angles)
        return np.r_[1000.0 * (tips[1] - tips[0] - target_delta),
                     1000.0 * (tips.mean(axis=0)[2] - target_mid[2]),
                     0.25 * (angles - reference)]

    result = least_squares(residual, np.clip(reference, lower + 1e-6, upper - 1e-6),
                           bounds=(lower, upper), max_nfev=100)
    state = start.copy()
    state[2:8] = np.rad2deg(result.x)
    tips = evaluate(result.x)
    state[:2] += 1000.0 * (target_mid[:2] - tips.mean(axis=0)[:2])
    write_qpos(data, index, state, gripper_rad(q6))
    mujoco.mj_forward(model, data)
    error = float(np.max(np.linalg.norm((_tip_points(model, data) - target) * 1000.0,
                                        axis=1)))
    return state, error


def _align(model, data, index, segment, target_m, seed) -> tuple[np.ndarray, np.ndarray, float]:
    state, error = _solve_pose(model, data, index, segment, seed)
    write_qpos(data, index, state, gripper_rad(float(state[8])))
    mujoco.mj_forward(model, data)
    miss = float(np.linalg.norm(_tip_midpoint(data, model) - target_m))
    return state, segment, max(error, miss * 1000.0)


def plan_grasp(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    index: Index,
    piece_index: int,
    edge: float,
) -> dict | None:
    """求接近、下降、夹紧和抬起四段目标。失败时返回 None。"""
    saved_qpos = data.qpos.copy()
    saved_qvel = data.qvel.copy()
    piece = index.pieces[piece_index]
    origin = data.qpos[piece["joint"] : piece["joint"] + 3].copy()
    sites = grasp_sites(piece["voxels"])
    opening_mm = float(np.clip(edge * 1000.0 + 18.0, 24.0, 56.0))
    chosen = None
    try:
        for axis, voxel in sites:
            target = origin + np.array(voxel, dtype=float) * edge
            direction = np.array([1.0, 0.0]) if axis == 0 else np.array([0.0, 1.0])
            segment = np.array([target[0] * 1000.0, target[1] * 1000.0, target[2] * 1000.0, direction[0], direction[1], opening_mm])
            seed = np.zeros(9)
            seed[0] = float(target[0] * 1000.0)
            state, segment, error = _align(model, data, index, segment, target, seed)
            if error > 4.0:
                continue
            target_geom = piece["geoms"][piece["voxels"].index(voxel)]
            depth = 0.0002
            grip_open, grip_close = _grip_angles(model, data, index, state, [target_geom], depth)
            if grip_open is None:
                continue
            above = segment.copy()
            above[2] += 50.0
            pre, _, pre_error = _align(model, data, index, above,
                                       target + np.array([0.0, 0.0, 0.05]), state)
            lifted = segment.copy()
            lifted[2] += 90.0
            lift, _, lift_error = _align(model, data, index, lifted,
                                        target + np.array([0.0, 0.0, 0.09]), state)
            if pre_error > 4.0 or lift_error > 4.0:
                continue
            chosen = {
                "piece": piece_index,
                "voxel": voxel,
                "axis": axis,
                "target": target,
                "grasp": state,
                "pre": pre,
                "lift": lift,
                "grip_open": grip_open,
                "grip_close": grip_close,
            }
            break
    finally:
        data.qpos[:] = saved_qpos
        data.qvel[:] = saved_qvel
        data.qacc_warmstart[:] = 0.0
        mujoco.mj_forward(model, data)
    return chosen


def _clearance(model, data, index, state, cube_geom, angle: float) -> tuple[float, float]:
    write_qpos(data, index, state, angle)
    mujoco.mj_forward(model, data)
    return _finger_clearance(model, data, index, cube_geom)


def _grip_angles(model, data, index, state, cube_geom, depth: float) -> tuple[float | None, float | None]:
    """Find open and lightly closed servo angles for the URDF linkage."""
    opened = gripper_rad(0.0)
    closed_limit = gripper_rad(90.0)
    left, right = _clearance(model, data, index, state, cube_geom, opened)
    if min(left, right) < 0.003:
        return None, None
    left, right = _clearance(model, data, index, state, cube_geom, closed_limit)
    if max(left, right) > -0.5 * depth:
        return None, None
    lo, hi = 0.0, 90.0
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        left, right = _clearance(model, data, index, state, cube_geom, gripper_rad(mid))
        if max(left, right) > -depth:
            lo = mid
        else:
            hi = mid
    close_angle = hi
    grip_close = gripper_rad(close_angle)
    lo, hi = 0.0, close_angle
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        left, right = _clearance(model, data, index, state, cube_geom, gripper_rad(mid))
        if min(left, right) >= 0.003:
            lo = mid
        else:
            hi = mid
    return gripper_rad(lo), grip_close


def _tracked(actual: np.ndarray, desired: np.ndarray, actual_grip: float, desired_grip: float) -> bool:
    delta = actual - desired
    delta[2] = (delta[2] + 180.0) % 360.0 - 180.0
    if float(np.hypot(delta[0], delta[1])) > 12.0:
        return False
    if float(np.max(np.abs(delta[3:8]))) > 6.0:
        return False
    return abs(np.rad2deg(actual_grip - desired_grip)) < 6.0


@dataclass
class Motion:
    """按时间插值。一段走到终点后，要等关节跟上再进入下一段。"""

    phases: list[tuple[float, np.ndarray, np.ndarray, float, float, str]]
    index: int = 0
    phase_time: float = 0.0
    dwell: float = 0.0
    finished: bool = False

    def step(self, dt: float, actual: np.ndarray, actual_grip: float) -> tuple[np.ndarray, float, str]:
        duration, start, end, grip_start, grip_end, label = self.phases[self.index]
        self.phase_time += dt
        weight = 1.0 if duration <= 1e-6 else float(np.clip(self.phase_time / duration, 0.0, 1.0))
        state = start + weight * (end - start)
        grip = grip_start + weight * (grip_end - grip_start)
        if weight >= 1.0:
            self.dwell += dt
            arrived = _tracked(actual, end, actual_grip, grip_end)
            last = self.index == len(self.phases) - 1
            if last and arrived and self.dwell >= 0.4:
                self.finished = True
            elif not last and (arrived or self.dwell >= 1.5):
                self.index += 1
                self.phase_time = 0.0
                self.dwell = 0.0
        return state, float(grip), label

    @property
    def done(self) -> bool:
        return self.finished


def make_motion(start: np.ndarray, start_grip: float, plan: dict) -> Motion:
    grasp = plan["grasp"]
    pre = plan["pre"]
    lift = plan["lift"]
    grip_open = plan["grip_open"]
    grip_close = plan["grip_close"]
    # 先把底盘平移到积木前方，手臂仍举着，避免前臂扫过整排积木。
    transit = start.copy()
    transit[0] = pre[0]
    transit[1] = pre[1]
    transit[2] = pre[2]
    return Motion(
        [
            (1.3, start, transit, start_grip, grip_open, "移动底盘"),
            (1.3, transit, pre, grip_open, grip_open, "移到上方"),
            (0.9, pre, grasp, grip_open, grip_open, "下降"),
            (0.8, grasp, grasp, grip_open, grip_close, "夹紧"),
            (0.35, grasp, grasp, grip_close, grip_close, "稳住"),
            (1.2, grasp, lift, grip_close, grip_close, "抬起"),
        ]
    )


def piece_height(data: mujoco.MjData, index: Index, piece_index: int) -> float:
    return float(data.xpos[index.pieces[piece_index]["body"]][2])
