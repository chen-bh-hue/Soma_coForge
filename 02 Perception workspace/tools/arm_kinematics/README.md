# JetArm 5-DoF 解析运动学（自研）

> 离线验证版，2026-11-17；2026-11-20 补 j1/j5 通道、动作序列与车端节点。

## 文件

| 文件 | 内容 | 依赖 ROS |
|---|---|---|
| `model.py` | 厂商 DH 模型：5 DoF 全解（θ1=atan2(y,x)，θ5=roll），FK/IK 多解 | 否 |
| `physical.py` | **实机标定版**：j2 斜率 0.3015°/脉冲、肘符号、腕 90° 偏置；`full_ik/full_fk` 带 j1 | 否 |
| `plan.py` | 抓取动作序列（台架脉宽复现 / 几何反解两模式） | 否 |
| `__init__.py` | 包标记（空） | 否 |
| `scripts/veh/arm/grasp_node.py` | 车端节点：发 `/servo_controller`、读关节反馈、写 JSONL | 是（仅执行时） |

> 测试自 2026-11-23 起在 `tests/arm_kinematics/`（`test_model.py` / `test_physical.py` / `test_plan.py`，裸 `assert`，无 pytest）。

模型来自实车 `~/ros2_ws/src/driver/kinematics/kinematics/transform.py` 的 Modified DH 表；位置已与实车 `/kinematics/set_joint_value_target` 两个点对齐（误差 < 1e-9 m）。⚠️ 但该文件的 **j2 map 斜率与实机不符**（0.24 vs 实测 0.3015°/脉冲），抓取一律用 `physical.py`。


## 为什么自研

厂商 `set_pose_target` 是编译好的 `.so`，只返回它内部选中的一支；在 `x≈0.08, z≈-0.03` 这类靠近基座的点会跳到折叠支（`min_variation=2041`），不能用来做桌面上方的抓取。自研解析 IK 可以：

- 指定工具倾角 `phi`（0 = 垂直向下）和腕滚转 `roll`；
- 枚举肘上 / 肘下两支，按关节限位过滤；
- 按「离当前脉宽最近」选解，保持构型连续。

## 模型

Modified DH（与 `transform.py` 一致）：

| i | α(i-1) | a(i-1) | θ(i) | d(i) |
|---|---|---|---|---|
| 1 | 0° | 0 | θ1 | 0 |
| 2 | -90° | 0 | θ2 | 0 |
| 3 | 0° | L1 | θ3 | 0 |
| 4 | 0° | L2 | θ4 | 0 |
| 5 | -90° | 0 | θ5 | 0 |

- `L1 = L2 = 0.12941763737 m`，`L3 = 0.05445583202 m`，`TOOL = 0.112 m`，`L_TOOL = L3 + TOOL`。
- `BASE = 0.10314916202 m`（基座底面到 joint1；桌面在 z=0）。
- 工具沿 z5，TCP = 腕点 + `L_TOOL` 沿 z5。

FK（θ1=0 平面内，工具倾角 `phi = θ2+θ3+θ4`）：

```
x = L1 cosθ2 + L2 cos(θ2+θ3) − L_TOOL sin(phi)
z = −L1 sinθ2 − L2 sin(θ2+θ3) − L_TOOL cos(phi)
```

带 θ1：`x' = x cosθ1`，`y' = x sinθ1`，`z' = z + BASE`。

IK：

```
θ1 = atan2(y, x)
腕心 (xw, zw) = (r + L_TOOL sinφ, z−BASE + L_TOOL cosφ)
c3 = (xw²+zw² − L1² − L2²) / (2 L1 L2)
θ3 = ±acos(c3)
θ2 = atan2(−zw, xw) − atan2(L2 sinθ3, L1 + L2 cosθ3)
θ4 = φ − θ2 − θ3
θ5 = roll
```

再按 `JOINT_LIMITS_DEG` 与脉宽 0–1000 过滤；多解用 `ik_nearest` 取离当前脉宽最近的一组。

## 用法

```python
import sys; sys.path.insert(0, "tools/arm_kinematics")

# 1) 实机标定版：目标位姿 -> 5 个脉宽（j1 由 y 得，j5 原样透传）
from physical import full_ik
print(full_ik(0.18, 0.0, 0.005, -90.0))   # -> [500, 233.5, 150.5, 213.2, 500]（台架 tip30）
print(full_ik(0.18, 0.05, 0.005, -90.0))  # y≠0：j1 自动偏航（+11.9° ≈ 564.7 脉冲）

# 2) 动作序列：台架 10/10 的脉宽 / 或按模型反解
import plan
print(plan.plan_pick_bench(set_name="tip30", start=[500, 324, 500, 500, 500]))
print(plan.plan_pick_geo(0.18, 0.0, plan.model_z_for_tip(0.030)))   # 指尖到桌面 30 mm

# 3) 厂商 DH（探索姿态用，不接实机位置）
from model import fk_pose, ik_solutions, ik_nearest, angle_to_pulse
sols = ik_solutions(0.18, 0.0, -0.0253, 0.0, 0.0)
print([[round(p) for p in angle_to_pulse(s)] for s in sols])
```

车端执行：`python3 scripts/veh/arm/grasp_node.py`（只打印计划）→ `--execute --yes`（实机）。
部署：`powershell -NoProfile -ExecutionPolicy Bypass -File scripts\veh\arm\deploy_arm.ps1`。

## 指尖高度与模型 z（2026-11-20 由台架数据反推）

两点实测：模型 `z=0.015` ↔ 指尖距桌 **40 mm**；模型 `z=0.005` ↔ 指尖距桌 **30 mm**。
差 10 mm 对 10 mm ⇒ **常数偏移**，`实际指尖高度 ≈ 模型 z + 25 mm`，即
`model_z_for_tip(h) = h − 0.025`。台架两组抓取位正好是 `z=0.015 / 0.005`，抬升 5 cm
正好是 `z+0.05` —— 模型、台架、@5 cm 三者自洽。

## 验证（三个脚本都要跑）

```bash
python tests/arm_kinematics/test_model.py      # 厂商 DH：FK/IK 多解
python tests/arm_kinematics/test_physical.py   # 实机标定：竖直、台架位姿回代、往返、j1
python tests/arm_kinematics/test_plan.py       # 动作序列：台架脉宽逐位一致、限幅、偏航
```

`test_model.py` 的历史结论（厂商 DH 口径，**不是**实机位置）：

- FK vs 实车 FK 服务两点：位置误差 `2.8e-17 / 1.4e-17 m`。
- 当前姿态 IK 回代：`[500,310,135,145,500]` 精确恢复（脉宽误差 0）。
- 桌面 30 mm 木块、TCP 高 75 mm、工具垂直：
  - x=0.15 → `[500, 336, 46, 368, 500]`
  - x=0.18 → `[500, 303, 118, 329, 500]`（TCP 在木块顶面时的解；若 TCP 取 75 mm 高则为 `[500,361,127,262,500]`）
  - x=0.20 → `[500, 277, 172, 301, 500]`
- 桌面网格 57/168 个目标有解；全关节随机位形 153/300 有解（极端位形无解属预期）。

## 待标定

- **j1 方向与零位**：`full_ik` 用 `atan2(y,x)` 直接映射（0.24°/脉冲，500=+x）。方向符号未实测——发一次 `j1=600`，看臂往 +y 还是 −y 转即可确认；若反了，`j1_pulse_from_angle` 取负。
- **j5 / 夹爪开合方向**：θ5 绕工具轴，两指朝向随 j5 变；**未标定**，`full_ik` 按脉宽原样透传 `roll_pulse`（默认 500）。多连方积木/避碰前必须先量「j5=500、560 时两指指向」。
- **指尖偏移的适用范围**：`+25 mm` 由竖直工具两点得到，倾斜工具（phi≠0）时指沿工具轴，需再验一次。
- **工具倾角 phi 的符号**：本模块 `phi>0` 使工具向 -x 倾；实车 quaternion 的 x 轴 = 本模块工具 z 轴，接实车前用 `get_current_pose` 复验一次。
- **关节零点**：pulse↔angle 用 `transform.py` 的 map；实车若有装配偏差，用 2–3 个实测点拟合 offset（j2 已按 0.3015 修正）。
