# -*- coding: utf-8 -*-
"""JetArm 5-DoF 解析运动学（离线验证版）。

模型来源：实车 `~/ros2_ws/src/driver/kinematics/kinematics/transform.py` 的
Modified DH 表；link 长度与 base 高度同文件。位置已与实车 FK 服务
（`/kinematics/set_joint_value_target`）两个点对齐，误差 < 1e-9 m。

坐标约定：
- 原点在臂基座**底面**（桌面），x 向前，y 向左，z 向上；单位 m。
- 关节角：`joint1..joint5`，弧度。
- `phi`：工具轴相对“竖直向下”的倾角；0 = 垂直向下，正 = 向 -x 倾。
  数学上工具轴 = (-sin(phi), 0, -cos(phi))（θ1=0 时）。
- `roll`：绕工具轴的腕滚转 = joint5。

⚠️ 姿态外发约定：实车 `get_current_pose` 的 quaternion x 轴 = 本模块工具 z 轴；
若要与实车 pose 对比，需乘一个固定旋转，不要直接比 quaternion。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# 连杆 / 基座（m）
L1 = 0.12941763737
L2 = 0.12941763737
L3 = 0.05445583202
TOOL = 0.112
L_TOOL = L3 + TOOL
BASE = 0.10314916202

# [pulse_min, pulse_max, pulse_mid, angle_min_deg, angle_max_deg, angle_mid_deg]
JOINT_MAPS = {
    1: [0.0, 1000.0, 500.0, -120.0, 120.0, 0.0],
    2: [0.0, 1000.0, 500.0, 30.0, -210.0, -90.0],
    3: [0.0, 1000.0, 500.0, 120.0, -120.0, 0.0],
    4: [0.0, 1000.0, 500.0, 30.0, -210.0, -90.0],
    5: [0.0, 1000.0, 500.0, -120.0, 120.0, 0.0],
}

# 关节限位（deg），来自 transform.py；比 map 的角度范围窄
JOINT_LIMITS_DEG = {
    1: (-120.2, 120.2),
    2: (-180.2, 0.2),
    3: (-120.2, 120.2),
    4: (-200.2, 20.2),
    5: (-120.2, 120.2),
}


def _angle_transform(pulse: float, m: list[float]) -> float:
    return ((pulse - m[2]) / (m[1] - m[0])) * (m[4] - m[3]) + m[5]


def _angle_transform_inv(angle_deg: float, m: list[float]) -> float:
    return ((angle_deg - m[5]) / (m[4] - m[3])) * (m[1] - m[0]) + m[2]


def pulse_to_angle(pulses) -> tuple[float, ...]:
    """5 个脉宽 -> 5 个关节角（rad）。"""
    return tuple(math.radians(_angle_transform(float(pulses[i]), JOINT_MAPS[i + 1])) for i in range(5))


def angle_to_pulse(angles) -> tuple[float, ...]:
    """5 个关节角（rad）-> 5 个脉宽（float，不取整）。"""
    return tuple(_angle_transform_inv(math.degrees(float(angles[i])), JOINT_MAPS[i + 1]) for i in range(5))


def _dh(alpha: float, a: float, theta: float, d: float = 0.0) -> np.ndarray:
    ca, sa = math.cos(alpha), math.sin(alpha)
    ct, st = math.cos(theta), math.sin(theta)
    return np.array(
        [
            [ct, -st, 0.0, a],
            [st * ca, ct * ca, -sa, -d * sa],
            [st * sa, ct * sa, ca, d * ca],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def fk(pulses) -> np.ndarray:
    """正解：5 个脉宽 -> 4x4 齐次矩阵（基座底面坐标系）。"""
    t = pulse_to_angle(pulses)
    T = np.eye(4)
    T = T @ _dh(0.0, 0.0, t[0])
    T = T @ _dh(-math.pi / 2, 0.0, t[1])
    T = T @ _dh(0.0, L1, t[2])
    T = T @ _dh(0.0, L2, t[3])
    T = T @ _dh(-math.pi / 2, 0.0, t[4])
    T = T @ np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, L_TOOL], [0.0, 0.0, 0.0, 1.0]]
    )
    T[2, 3] += BASE
    return T


@dataclass
class Pose:
    x: float
    y: float
    z: float
    phi: float       # rad；0 = 工具垂直向下
    roll: float      # rad；joint5
    tool_axis: tuple[float, float, float]


def fk_pose(pulses) -> Pose:
    T = fk(pulses)
    t = pulse_to_angle(pulses)
    phi = t[1] + t[2] + t[3]
    # 工具轴 = T[:3,2]（DH 工具 z 轴）；θ1 已在矩阵里
    axis = (float(T[0, 2]), float(T[1, 2]), float(T[2, 2]))
    return Pose(float(T[0, 3]), float(T[1, 3]), float(T[2, 3]), phi, t[4], axis)


def _wrap_pi(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def _valid(angles) -> bool:
    for i, a in enumerate(angles):
        lo, hi = JOINT_LIMITS_DEG[i + 1]
        d = math.degrees(a)
        if d < lo or d > hi:
            return False
        p = _angle_transform_inv(d, JOINT_MAPS[i + 1])
        if p < 0.0 or p > 1000.0:
            return False
    return True


def _fit_angle(angle: float, joint: int) -> float | None:
    """把角度加/减 2π 塞进关节限位；塞不进返回 None。"""
    lo, hi = JOINT_LIMITS_DEG[joint]
    for k in (-1, 0, 1):
        a = angle + k * 2.0 * math.pi
        if lo <= math.degrees(a) <= hi:
            return a
    return None


def ik_solutions(x: float, y: float, z: float, phi: float, roll: float = 0.0) -> list[tuple[float, ...]]:
    """解析 IK：目标 TCP 位置 + 工具倾角 phi + 腕滚转 roll。

    返回 0–2 组关节角（rad），已过关节限位 / 脉宽检查。
    """
    r = math.hypot(x, y)
    t1 = math.atan2(y, x) if r > 1e-12 else 0.0
    zp = z - BASE

    # 腕心 = TCP - 工具向量；工具向量 = (-L*sin(phi), 0, -L*cos(phi))
    xw = r + L_TOOL * math.sin(phi)
    zw = zp + L_TOOL * math.cos(phi)
    d2 = xw * xw + zw * zw
    c3 = (d2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)
    if c3 < -1.0 or c3 > 1.0:
        return []

    out: list[tuple[float, ...]] = []
    for sign in (1.0, -1.0):
        t3 = sign * math.acos(max(-1.0, min(1.0, c3)))
        if abs(math.degrees(t3)) > 120.0:
            continue
        alpha = math.atan2(-zw, xw)
        t2 = alpha - math.atan2(L2 * math.sin(t3), L1 + L2 * math.cos(t3))
        t4 = phi - t2 - t3
        t1f = _fit_angle(t1, 1)
        t2f = _fit_angle(t2, 2)
        t4f = _fit_angle(t4, 4)
        if t1f is None or t2f is None or t4f is None:
            continue
        angles = (t1f, t2f, t3, t4f, roll)
        if _valid(angles):
            out.append(angles)
    return out


def ik_nearest(x: float, y: float, z: float, phi: float, roll: float, seed_pulses) -> list[float] | None:
    """多解里取脉宽变化最小的一组（保持当前构型）。"""
    seed = np.array(seed_pulses, dtype=float)
    best = None
    best_d = float("inf")
    for angles in ik_solutions(x, y, z, phi, roll):
        pulses = np.array(angle_to_pulse(angles), dtype=float)
        d = float(np.sum(np.abs(pulses - seed)))
        if d < best_d:
            best_d = d
            best = pulses.tolist()
    return best


def round_pulses(pulses, ndigits: int = 0) -> list[int]:
    return [int(round(p, ndigits)) for p in pulses]


if __name__ == "__main__":
    # 两个实车 FK 校验点
    pts = [
        ([500, 310, 135, 145, 500], (0.08341309306761897, 0.0, -0.025344877101923527)),
        ([500, 560, 130, 115, 500], (0.1304757002402505, 0.0, 0.10124598784075473)),
    ]
    for p, want in pts:
        T = fk(p)
        print("FK", p, "->", np.round(T[:3, 3], 6), "want", want)
    # 当前位姿的 IK 回代
    p0 = [500, 310, 135, 145, 500]
    pose = fk_pose(p0)
    sol = ik_nearest(pose.x, pose.y, pose.z, pose.phi, pose.roll, p0)
    print("IK current ->", sol)
    # 桌面 30 mm 木块，俯视抓取
    for x in (0.15, 0.18, 0.20):
        sol = ik_solutions(x, 0.0, -0.07315, 0.0, 0.0)
        print(f"IK top-grasp x={x} ->", [round_pulses(s) for s in sol])
