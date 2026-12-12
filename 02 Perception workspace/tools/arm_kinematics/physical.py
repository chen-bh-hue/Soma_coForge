# -*- coding: utf-8 -*-
"""JetArm 5-DoF 物理标定模型（2026-11-17 实机竖直标定）。

与 model.py（厂商 map / FK）不同：本文件用实机观测修正了 j2 的 scale 与 j4 的腕偏置。
- β2：大臂相对水平向上的角；由 j2=125→60° 离竖直、j2=324→0° 拟合：
  β2 ≈ 30° + 0.3015°·(j2−125)。
- 肘：j3=500 时 e=0（大臂小臂共线）；物理肘 e = elbow_sign · t3_map。
- 腕：j4=125（map 0）时工具垂直小臂（腕 +90°）；j4=500（map −90）时工具与小臂共线。
  物理腕角 = 90° + t4_map；工具角 γ = β2 + e − 90° − t4_map。
- 连杆：L1=L2=0.12941763737，L_TOOL=0.16645583202，BASE=0.10314916202。
- 肩在 (0, BASE)，x 向前、z 向上，单位 m。
"""

from __future__ import annotations

import math

try:  # 包内导入（`import arm_kinematics.physical`）
    from .model import JOINT_MAPS, L1, L2, L_TOOL, BASE, _angle_transform, _angle_transform_inv
except ImportError:  # 直接跑脚本 / 把本目录放进 sys.path
    from model import JOINT_MAPS, L1, L2, L_TOOL, BASE, _angle_transform, _angle_transform_inv

J2_P0 = 125.0          # β2 = 30°
J2_B0 = 30.0           # deg
J2_SLOPE = 0.3015      # deg per pulse，由 125→324 / 60°→0° 拟合


def beta2_from_j2(j2: float) -> float:
    """j2 脉冲 -> 大臂相对水平向上的角（deg）。"""
    return J2_B0 + J2_SLOPE * (j2 - J2_P0)


def j2_from_beta2(beta_deg: float) -> float:
    return J2_P0 + (beta_deg - J2_B0) / J2_SLOPE


def t3_map_from_pulse(j3: float) -> float:
    return _angle_transform(j3, JOINT_MAPS[3])


def t3_pulse_from_map(t3_deg: float) -> float:
    return _angle_transform_inv(t3_deg, JOINT_MAPS[3])


def t4_map_from_pulse(j4: float) -> float:
    return _angle_transform(j4, JOINT_MAPS[4])


def t4_pulse_from_map(t4_deg: float) -> float:
    return _angle_transform_inv(t4_deg, JOINT_MAPS[4])


def fk_phys(pulses, elbow_sign: float = -1.0):
    """物理 FK：返回 (x, z, beta_deg, e_deg, gamma_deg)。"""
    j2, j3, j4 = pulses[1], pulses[2], pulses[3]
    beta = beta2_from_j2(j2)
    e = elbow_sign * t3_map_from_pulse(j3)
    t4 = t4_map_from_pulse(j4)
    gamma = beta + e - 90.0 - t4
    b = math.radians(beta)
    f = math.radians(beta + e)
    g = math.radians(gamma)
    x = L1 * math.cos(b) + L2 * math.cos(f) + L_TOOL * math.cos(g)
    z = BASE + L1 * math.sin(b) + L2 * math.sin(f) + L_TOOL * math.sin(g)
    return x, z, beta, e, gamma


def ik_phys(x: float, z: float, gamma_deg: float, elbow_sign: float = -1.0, elbow_branch: float = -1.0):
    """物理 IK：目标 TCP (x,z) + 工具角 gamma；返回 (j2,j3,j4) 或 None。

    elbow_branch = +1 / -1：肘的两支。
    """
    g = math.radians(gamma_deg)
    # 腕心
    wx = x - L_TOOL * math.cos(g)
    wz = z - L_TOOL * math.sin(g) - BASE
    d2 = wx * wx + wz * wz
    c = (d2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)
    if c < -1.0 or c > 1.0:
        return None
    e = elbow_branch * math.acos(max(-1.0, min(1.0, c)))  # rad
    e_deg = math.degrees(e)
    beta = math.atan2(wz, wx) - math.atan2(L2 * math.sin(e), L1 + L2 * math.cos(e))
    beta_deg = math.degrees(beta)
    # 工具角 γ = β + e − 90 − t4 ⇒ t4 = β + e − 90 − γ
    t4_deg = beta_deg + e_deg - 90.0 - gamma_deg
    j2 = j2_from_beta2(beta_deg)
    j3 = t3_pulse_from_map(e_deg / elbow_sign)
    j4 = t4_pulse_from_map(t4_deg)
    for p in (j2, j3, j4):
        if p < 0.0 or p > 1000.0:
            return None
    return j2, j3, j4, beta_deg, e_deg, t4_deg


def j1_angle_from_pulse(pulse: float) -> float:
    """j1 脉宽 -> 基座偏航角（deg）。"""
    return _angle_transform(pulse, JOINT_MAPS[1])


def j1_pulse_from_angle(angle_deg: float) -> float:
    return _angle_transform_inv(angle_deg, JOINT_MAPS[1])


def full_fk(pulses, elbow_sign: float = -1.0):
    """5 脉冲 -> (x, y, z, beta_deg, e_deg, gamma_deg)。

    j1 只绕基座旋转，平面内的 r/z 与 fk_phys 相同：x = r·cosθ1，y = r·sinθ1。
    """
    r, z, beta, e, gamma = fk_phys(pulses, elbow_sign)
    a1 = math.radians(j1_angle_from_pulse(pulses[0]))
    return r * math.cos(a1), r * math.sin(a1), z, beta, e, gamma


def full_ik(
    x: float,
    y: float,
    z: float,
    gamma_deg: float,
    roll_pulse: float = 500.0,
    elbow_sign: float = -1.0,
    elbow_branch: float = -1.0,
):
    """5-DoF 物理 IK：目标 TCP (x,y,z) + 工具角 gamma -> 5 脉冲，或 None。

    j1 = atan2(y, x)（map 0.24°/脉冲，未做装配零位修正）；
    j5（腕滚转）**不做换算**，按脉宽原样透传：手指朝向尚未标定，
    roll_pulse=500 沿用台架值，换成非 500 前先在实车拍照确认两指朝向。
    """
    r = math.hypot(x, y)
    sol = ik_phys(r, z, gamma_deg, elbow_sign, elbow_branch)
    if sol is None:
        return None
    j2, j3, j4, beta_deg, e_deg, t4_deg = sol
    j1 = j1_pulse_from_angle(math.degrees(math.atan2(y, x))) if r > 1e-9 else 500.0
    for p in (j1, j2, j3, j4, roll_pulse):
        if p < 0.0 or p > 1000.0:
            return None
    return [j1, j2, j3, j4, roll_pulse]


if __name__ == "__main__":
    # 1) 竖直标定回代
    p = [500, 324, 500, 500, 500]
    print("vertical", p, "-> x,z,beta,e,gamma =", [round(v, 2) for v in fk_phys(p)])
    # 2) 预抓取 / 抓取：x=0.18，工具朝下，两个肘支
    for z in (0.10, 0.05, 0.015):
        for sign in (-1.0, +1.0):
            for branch in (-1.0, +1.0):
                r = ik_phys(0.18, z, -90.0, elbow_sign=sign, elbow_branch=branch)
                if r:
                    j2, j3, j4, b, e, t4 = r
                    print(
                        f"z={z:.3f} elbow_sign={sign:+.0f} branch={branch:+.0f} -> "
                        f"j2={j2:.0f} j3={j3:.0f} j4={j4:.0f} beta={b:.1f} e={e:.1f} t4={t4:.1f}"
                    )
