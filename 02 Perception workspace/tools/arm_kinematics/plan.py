# -*- coding: utf-8 -*-
"""6.4 抓取动作序列（纯计算，无 ROS 依赖）。

两种模式，用途不同，不要混用：

- **bench**：直接用 2026-11-17 台架 10/10 的脉宽常量（`BENCH_SETS`）。判据复现、上车
  首次验证都用它。`j1` 由偏航角算出，其余 4 个关节保持标定值。
- **geo**：按物理模型从 (x, y, z) 反解。给「换半径 / 换块尺寸 / 换高度」用，但模型 TCP
  与实际指尖高度之间还有约 **25 mm 未解释偏差**（`docs/analysis/6.4-远程取证-2026-11-17.md`
  §14），偏差未实测标定前，geo 模式不算验收依据。

脉宽单位与台架一致：j1..j5 ∈ [0, 1000]，`500` = 关节 map 零位；夹爪用 ID10（200 开、600
夹住 30 mm 块，见 §8/§14）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

try:  # 包内导入
    from . import physical
except ImportError:  # 直接跑脚本 / 把本目录放进 sys.path
    import physical

ARM_JOINTS = (1, 2, 3, 4, 5)
GRIPPER_ID = 10
PULSE_MIN = 0.0
PULSE_MAX = 1000.0

#: 台架标定半径（m）：下面所有脉宽常量都是 r = 0.18 m 处量到的
GRASP_R = 0.18

#: 指尖高度 ≈ 模型 z + TIP_OFFSET（2026-11-17 两点实测反推，见 analysis §14/§15）：
#: 模型 z=0.015 -> 指尖距桌 40 mm；模型 z=0.005 -> 指尖距桌 30 mm。差 10 mm 对 10 mm
#: ⇒ 常数偏移，不是比例误差。要让指尖到桌面 h，就令模型 z = h - TIP_OFFSET。
TIP_OFFSET = 0.025


def model_z_for_tip(tip_h: float) -> float:
    """指尖目标高度（m，相对桌面）-> 模型 z。"""
    return float(tip_h) - TIP_OFFSET

#: 台架 10/10 用的预抓取位（§14）
PRE_PULSES = (500, 244, 273, 78, 500)

#: 两组夹持高度都验证过：tip40 = 4/4，tip30 = 6/6（下调 10 mm，指尖更居中）
BENCH_SETS = {
    "tip40": {
        "grasp": (500, 238, 161, 197, 500),
        "lift": (500, 247, 239, 108, 500),
        "note": "指尖距桌 40 mm；4/4 成功",
    },
    "tip30": {
        "grasp": (500, 234, 150, 213, 500),
        "lift": (500, 248, 219, 127, 500),
        "note": "指尖距桌 30 mm，更居中；6/6 成功",
    },
}
DEFAULT_SET = "tip30"


@dataclass(frozen=True)
class Step:
    """一条 `/servo_controller` 指令。"""

    name: str
    pulses: tuple
    duration: float
    gripper: float | None = None
    note: str = ""

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "pulses": [round(float(p), 1) for p in self.pulses],
            "duration": round(float(self.duration), 2),
            "gripper": None if self.gripper is None else round(float(self.gripper), 1),
            "note": self.note,
        }


def _check(pulses, what: str) -> tuple:
    p = tuple(float(v) for v in pulses)
    if len(p) != 5:
        raise ValueError(f"{what}: 需要 5 个脉宽，收到 {len(p)}")
    for i, v in enumerate(p):
        if not (PULSE_MIN <= v <= PULSE_MAX):
            raise ValueError(f"{what}: j{i + 1}={v:.1f} 超出 [{PULSE_MIN}, {PULSE_MAX}]")
    return tuple(round(v, 1) for v in p)


def j1_pulse_from_yaw(yaw_deg: float) -> float:
    return physical.j1_pulse_from_angle(float(yaw_deg))


def lerp_steps(name: str, a, b, duration: float, max_step: float) -> list[Step]:
    """按关节空间线性插值切片，保证单步脉宽变化 ≤ max_step。"""
    a = [float(v) for v in a]
    b = [float(v) for v in b]
    n = 1
    for va, vb in zip(a, b):
        n = max(n, int(math.ceil(abs(vb - va) / max_step)))
    out = []
    for k in range(1, n + 1):
        t = k / n
        pulses = tuple(va + (vb - va) * t for va, vb in zip(a, b))
        out.append(Step(f"{name}[{k}/{n}]" if n > 1 else name, tuple(pulses), duration))
    return out


def _poses_bench(set_name: str, yaw_deg: float):
    if set_name not in BENCH_SETS:
        raise ValueError(f"未知台架组: {set_name}（可选 {sorted(BENCH_SETS)}）")
    j1 = j1_pulse_from_yaw(yaw_deg)
    pre = _check((j1,) + tuple(PRE_PULSES[1:]), "pre")
    grasp = _check((j1,) + tuple(BENCH_SETS[set_name]["grasp"][1:]), "grasp")
    lift = _check((j1,) + tuple(BENCH_SETS[set_name]["lift"][1:]), "lift")
    return pre, grasp, lift


def _poses_geo(x, y, z_pre, z_grasp, z_lift, gamma_deg, roll_pulse, elbow_sign, elbow_branch):
    out = []
    for name, z in (("pre", z_pre), ("grasp", z_grasp), ("lift", z_lift)):
        pulses = physical.full_ik(
            x, y, z, gamma_deg, roll_pulse=roll_pulse, elbow_sign=elbow_sign, elbow_branch=elbow_branch
        )
        if pulses is None:
            raise ValueError(f"geo 模式无解: {name} (x={x}, y={y}, z={z}, gamma={gamma_deg})")
        out.append(_check(pulses, name))
    return tuple(out)


def _assemble(
    pre,
    grasp,
    lift,
    gripper_open: float,
    close_steps,
    move_duration: float,
    close_duration: float,
    hold_s: float,
    max_step: float,
    tag: str,
    start=None,
) -> list[Step]:
    """三姿态 -> 完整抓取步骤：张开 → 到预抓取位 → 下降 → 闭合 → 抬升 → 保持。

    start = 当前脉宽；给了就先按 max_step 切片走过去（不在地上直接跳大角度）。
    """
    steps: list[Step] = []
    if start is None:
        steps.append(Step(f"{tag}/open", pre, 1.5, gripper=float(gripper_open), note="张开到最大"))
    else:
        # 先原地张开，再切片走到预抓取位：避免「open」这一步把臂直接拽到 pre
        steps.append(
            Step(f"{tag}/open", _check(start, "start"), 1.5, gripper=float(gripper_open), note="原地张开到最大")
        )
        steps += lerp_steps(f"{tag}/goto_pre", _check(start, "start"), pre, move_duration, max_step)
    steps += lerp_steps(f"{tag}/descend", pre, grasp, move_duration, max_step)
    for v in close_steps:
        steps.append(Step(f"{tag}/close", grasp, close_duration, gripper=float(v)))
    steps += lerp_steps(f"{tag}/lift", grasp, lift, move_duration, max_step)
    steps.append(Step(f"{tag}/hold", lift, hold_s, note=f"保持 {hold_s:g} s，观察是否下滑"))
    return steps


def plan_pick_bench(
    set_name: str = DEFAULT_SET,
    yaw_deg: float = 0.0,
    gripper_open: float = 200.0,
    close_steps=(300.0, 400.0, 500.0, 600.0),
    move_duration: float = 0.8,
    close_duration: float = 0.6,
    hold_s: float = 2.0,
    max_step: float = 60.0,
    start=None,
) -> list[Step]:
    """台架复现路径（r = 0.18 m）。判据 10 次 ≥ 8 用的就是这个序列的脉宽。"""
    pre, grasp, lift = _poses_bench(set_name, yaw_deg)
    return _assemble(
        pre, grasp, lift, gripper_open, close_steps, move_duration, close_duration, hold_s, max_step,
        f"bench-{set_name}", start,
    )


def plan_pick_geo(
    x: float,
    y: float,
    z_grasp: float,
    z_pre: float | None = None,
    z_lift: float | None = None,
    gamma_deg: float = -90.0,
    roll_pulse: float = 500.0,
    gripper_open: float = 200.0,
    close_steps=(300.0, 400.0, 500.0, 600.0),
    move_duration: float = 0.8,
    close_duration: float = 0.6,
    hold_s: float = 2.0,
    max_step: float = 60.0,
    elbow_sign: float = -1.0,
    elbow_branch: float = -1.0,
    start=None,
) -> list[Step]:
    """按物理模型反解（未标定指尖偏差，仅供探索，不作验收依据）。"""
    z_pre = z_grasp + 0.08 if z_pre is None else z_pre
    z_lift = z_grasp + 0.05 if z_lift is None else z_lift
    pre, grasp, lift = _poses_geo(
        x, y, z_pre, z_grasp, z_lift, gamma_deg, roll_pulse, elbow_sign, elbow_branch
    )
    return _assemble(
        pre, grasp, lift, gripper_open, close_steps, move_duration, close_duration, hold_s, max_step,
        "geo", start,
    )


def plan_return(from_pulses, pre_pulses, gripper_open: float = 200.0, max_step: float = 60.0, duration: float = 0.8):
    """松爪 → 退回预抓取位（可选收尾）。"""
    steps = [Step("return/open", _check(from_pulses, "from"), 1.5, gripper=float(gripper_open), note="松开")]
    steps += lerp_steps("return/retreat", from_pulses, _check(pre_pulses, "pre"), duration, max_step)
    return steps


def steps_to_records(steps: list[Step]) -> list[dict]:
    return [s.as_dict() for s in steps]


if __name__ == "__main__":
    import json

    plan = plan_pick_bench()
    print(json.dumps([s.as_dict() for s in plan], ensure_ascii=False, indent=1))
    print(f"共 {len(plan)} 步，总时长 {sum(s.duration for s in plan):.1f} s")
