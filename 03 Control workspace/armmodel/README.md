# 底盘 + 六轴机械臂：给后续 AI 的实现说明

这份文件是真机部署时的阅读入口。运动学、限位、目标线段和逆解接口以这里列出的 Python 文件为准。`viewer/arm_kinematics.js` 是同一套公式的浏览器副本，改长度或限位时两边一起改。

本仓库只计算运动学目标，不下发电机、不发轮速、不连 ROS。真机侧另写一层，把解出的 9 维状态换成舵机角和底盘速度。

## 读哪些文件

工作目录是本目录（`armmodel`）。脚本用 `import model`，从这里运行，或把本目录放进 `sys.path`。依赖是 NumPy 和 SciPy（`scipy.optimize.least_squares`）。SQP / QP / MPC 的边界二次规划写在各自脚本里，不依赖 OSQP、CVXOPT。

| 文件 | 用途 |
| --- | --- |
| `model.py` | 唯一的几何与正运动学来源。长度、孔位、限位、`ACCURACY`、线段换算都在这里。 |
| `ik.py` | 带边界的非线性最小二乘。适合离线求一个静态姿态。入口 `inverse_contacts`。 |
| `ik_weightedJac.py` | 加权雅可比伪逆，按步迭代。入口 `inverse_contacts`。 |
| `ik_ZeroSpace.py` | 双触点主任务 + 零空间降低误差传播代价。入口 `inverse`（没有 `inverse_contacts`）。 |
| `ik_NLP_SQP.py` | 高斯–牛顿 SQP，静态最优，和 `ik.py` 解同一类问题。入口 `inverse_contacts`。 |
| `ik_NLP_QP.py` | 每周期解一次凸 QP。真机实时环用 `step_contacts`；`inverse_contacts` 只是把步连到静止目标。 |
| `ik_NLP_MPC.py` | 滚动时域。`plan` 给出一段预测，`inverse_contacts` 每周期只执行第一结点再重规划。 |
| `viewer/ik_server.py` | 本机页面和 `POST /api/ik`。给浏览器看，不是舵机驱动。 |
| `viewer/arm_kinematics.js` | 与 `model.py` 对齐的前端正运动学。 |
| `Arm_model_URDF/` | 原始 JetArm URDF、MoveIt、Gazebo。描述网格和 ROS 工程，不作为本仓库的关节轴定义。 |

不要用 `ik NLP.py`（文件名里有空格）。它是早期单点最小二乘的副本，服务不导入它。`arm_analysis.ipynb` 没有随模型更新，不要当接口说明。

自检：在本目录执行 `python model.py`。它会打印零位触点、雅可比解析与差分的差、孔位对齐和线段往返误差。

## 状态与单位

整车 9 维，名字是 `model.DOF_NAMES = ("x", "y", "yaw", "q1", "q2", "q3", "q4", "q5", "q6")`。

```text
state = [x_mm, y_mm, yaw_deg, q1_deg, q2_deg, q3_deg, q4_deg, q5_deg, q6_deg]
```

- 长度一律毫米，角度一律度。`model.jacobian9` 的航向列和关节列是 mm/rad；各逆解脚本在内部把这些列乘上 `deg2rad(1)`，变成 mm/deg，与 `state` 的单位一致。真机换算放在调用边界，不要改模型内部单位。
- `x`、`y`、`yaw` 没有机械限位。`model.DEFAULT_BASE_RANGE`（x、y 各 ±600 mm，yaw ±180°）只用于 `sample_state` 随机采样。
- `q1`…`q5` 的限位是 URDF 的 ±2.09 rad，代码里是 `±np.rad2deg(2.09)`。
- `q6` 的限位是 `model.DEFAULT_LIMITS_DEG` 最后一行：下限 −5°，上限 `np.rad2deg(1.57)`。左指关节按 `−q6` 跟随，模型里不单独占一维。
- 拆装状态用 `model.split_state` / `model.pack_state`。

## 坐标系

世界系右手，原点在底盘四个螺丝孔的中心。从车顶向下看：x 指向车右，y 指向车前，z 向上。底盘航向 `yaw` 绕世界 z，右手为正。`yaw = 0` 时底盘 +y 与世界 +y 重合。

底盘是平面刚体，四个轮子不单独运动。没有俯仰和侧倾，所以轮轴高度不随位姿改变。

世界系位姿：

```text
p_world = Rz(yaw) @ (p_q1 + Q1_IN_CHASSIS) + [x, y, 0]
```

`Q1_IN_CHASSIS = [0, 85, 43.5]` mm，由螺丝孔对齐得到，不要手写另一套安装偏置。

- 机械臂基座四个孔（基座系，mm）：左前 `[-60, 47.5, 5]`，右前 `[60, 47.5, 5]`，左后 `[-60, -217.5, 5]`，右后 `[60, -217.5, 5]`。
- 底盘四个孔（底盘系；位姿为 0 时即世界系）：左前 `[-60, 132.5, 0]`，右前 `[60, 132.5, 0]`，左后 `[-60, -132.5, 0]`，右后 `[60, -132.5, 0]`。
- 四孔只差同一个平移 `ARM_BASE_IN_CHASSIS = [0, 85, -5]`。两套孔的差值如果不再相同，`import model` 会直接抛错。
- `q1` 原点在机械臂基座系的 `[0, 0, 48.5]`。正运动学 `forward` 的位置在 q1 系，轴向与基座平行。世界系位置用 `forward_world` 或 `forward9`。

## 关节轴

保持 `model.transforms` 的定义，与 URDF 的关节轴一致。

- `q1`：绕 +Z。
- `q2`、`q3`、`q4`：先沿上一连杆的 z 平移，再绕 +X 旋转。平移量分别是 `D1`、`A2`、`A3`。安装时基座绕 z 转了 +90°，URDF 局部轴 `0 -1 0` 落到车体 +X，所以正角与舵机同号，并把连杆从 +Z 转向车尾（−Y）。伸到车前要用负角。
- `q5`：沿 z 平移 `A4` 后绕 +Z。
- `q6` 不进入 `T01`…`T45`。它只在坐标系 5 里张开两指：

```text
p5L = [0, −FINGER_R cos(q6), FINGER_Z0 + FINGER_R sin(q6), 1]
p5R = [0, +FINGER_R cos(q6), FINGER_Z0 + FINGER_R sin(q6), 1]
```

`pL` 是坐标系 5 里 y 为负的那一指，`pR` 是 y 为正的那一指。零位时这个方向是世界 +y（车前），所以 `pL` 在后、`pR` 在前。不要按相机画面的左右去对调这两个名字。

`pM = (pL + pR) / 2` 在关节 5 的轴线上，与 `q5` 无关。

连杆长度（mm，写在 `model.py` 顶部）：

```text
D1 = 54.048012164686
A2 = 134.416446394797
A3 = 134.444631186569
A4 = 54.4833339503674
FINGER_Z0 = 62.4968
FINGER_R = 30.0
```

零位、底盘位姿为 0 时，世界系：

```text
pL = [0, 55, 483.3892]
pR = [0, 115, 483.3892]
pM = [0, 85, 483.3892]
线段 = [0, 85, 483.3892, 0, 1, 60]，z_sign = +1
```

两指间距是 `|2 * FINGER_R * cos(q6)|`，最长 60 mm。`q6 = 0` 张到最大，`q6` 增大则合拢。目标长度超过 60 mm 时逆解到不了。

## 目标：有向线段

真机任务是两个触点连成的线段，方向始终从 `pL` 指向 `pR`。6 个数是：

```text
segment = [mid_x, mid_y, mid_z, n_x, n_y, length]
```

单位：中点和长度是 mm，`n_x`、`n_y` 无量纲。单位方向的第三分量不放进这 6 个数：

```text
若 n_x² + n_y² > 1：把 (n_x, n_y) 缩到单位圆上，n_z = 0
否则：n_z = σ * sqrt(1 − n_x² − n_y²)
σ = −1 当 n_z < 0，否则 σ = +1
```

`σ` 必须另存（请求字段 `z_sign`）。缺省 `+1`。只改 `n_x`、`n_y` 时沿用上一次的符号。

端点：

```text
pL = midpoint − (length / 2) * n
pR = midpoint + (length / 2) * n
```

换算只用这两个函数：

```python
seg = model.contact_segment(pL, pR)          # 触点重合会抛错
pL, pR = model.contacts_from_segment(seg["coords"], seg["z_sign"])
```

`contact_segment` 返回 `coords`（长度 6）、`midpoint`、`direction`（长度 3）、`length`、`z_sign`。长度 0 在 `contacts_from_segment` 里允许，在 `contact_segment` 里不允许。

## 调用哪一个逆解

下面的 `pL`、`pR` 都是世界系毫米坐标。`state0` 用当前测量状态。带姿态项的求解器把 `state_ref` 也设成当前状态时，会少动高精度代价高的自由度；要靠向某个待命姿态，就把那个姿态传给 `state_ref`。

姿态权重默认 `model.ACCURACY`：

```text
[0.3, 0.3, 0.7, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]
```

前两项是 x、y 的每毫米，后七项是 yaw 和六个关节的每度。数值大表示该自由度更贵、求解时少动。它同时是 `ik_ZeroSpace.py` 里的标准差 `σ`。航向的姿态误差会折到 `(−180, 180]`。

成功判据默认是每个触点的位置误差都不超过 `tol_mm`（0.5 mm）。姿态项还在的时候，最小二乘、SQP、QP 可能停在 0.5 mm 外侧并给出 `success=False`，这是正则化后的最优点，不是雅可比坏了。零空间方法没有姿态项，同样的线段通常更靠近两端。

```python
import model
import ik
import ik_weightedJac
import ik_ZeroSpace
import ik_NLP_SQP
import ik_NLP_QP
import ik_NLP_MPC

pL, pR = model.contacts_from_segment(segment, z_sign)

# 离线静态姿态
out = ik.inverse_contacts(pL, pR, state0=measured, state_ref=measured)
out = ik_NLP_SQP.inverse_contacts(pL, pR, state0=measured, state_ref=measured)

# 迭代到收敛，但每步按精度分配
out = ik_weightedJac.inverse_contacts(pL, pR, state0=measured)

# 跟踪两端，并在零空间里降低 tr(J Σ J^T)
out = ik_ZeroSpace.inverse(pL, pR, state0=measured)  # 默认 k=5.0

# 一个控制周期走一步。delta 是本周期增量，单位与 state 相同
out = ik_NLP_QP.step_contacts(pL, pR, measured, state_ref=measured)

# 静止目标上把 QP 步连起来，trajectory 形状 (N, 9)，含起点
out = ik_NLP_QP.inverse_contacts(pL, pR, state0=measured, state_ref=measured)

# 目标在变：每周期重规划，只执行 trajectory 的下一结点
out = ik_NLP_MPC.inverse_contacts(pL, pR, state0=measured, state_ref=measured)
```

返回里都有 `state`（长度 9）、`success`。触点类结果还有 `pL`、`pR`、`error`（`[pL; pR] − 目标`，长度 6）、`norm_mm`。`ik.inverse_contacts` 的 `norm_mm` 是两指误差的较大值，并带 `nfev`。加权、零空间、SQP 带 `iterations`。QP 的 `inverse_contacts` 和 MPC 带 `trajectory`；MPC 的计数键是 `cycles`，`norm_mm` 同样是两指误差的较大值。QP 的 `step_contacts` 返回 `state`、`delta`、`error`、`norm_mm`，线搜索拒绝时 `delta` 为 0、状态不动。

各脚本里的 `inverse(...)` 仍是单点任务（`pL` / `pR` / `pM` / `o5` 里选一个）。真机抓取线段时用上面的双触点入口，不要调用单点 `inverse`。

单步上限（前两项 mm，后七项度）：加权和零空间 `[40, 40, 20, 12×6]`，QP `[30, 30, 15, 8×6]`。加权的双触点步长按这个上限整体缩放，以保持方向。MPC 的相邻结点平滑权重 `_RATE = [0.8, 0.8, 1.2, 1.5×6]`，一次线性化的信赖域 `_TRUST = [80, 80, 30, 20×6]`，默认预测长度 8、线性化 6 轮。这些轨迹是几何结点，没有时间戳。页面播放间隔 80 ms 只用于显示。

`x`、`y`、`yaw` 在优化里无界。下发前由真机侧限制场地和碰撞。模型不含自碰撞、动力学和轮速分配。

## 底盘几何（速度解算不要从这里反推）

轮子参数只用于模型和页面摆放，没有麦轮逆运动学。

- `WHEEL_RADIUS = 96` 是直径（上下接地点间距），滚动半径按 48 mm 画。
- 轮宽 `WHEEL_WIDTH = 45`。轮轴世界高度 `WHEEL_AXIS_Z = −37`，底盘不俯仰，航向改变后 z 仍是这个值。
- 平面位置（底盘系，mm）：前 y = 110.5，后 y = −87.5，左 x = −107.5，右 x = 107.5。
- `ROLLER_SIGN = [-1, 1, 1, -1]` 对应左前、右前、左后、右后。俯视轮顶时左前和右后是 `\`，右前和左后是 `/`，四轮辊子成 X。这是布置记录，不是轮速符号表。

真机底盘指令应来自解出的 `x`、`y`、`yaw` 或其增量。轮速映射另写，不要用 `ROLLER_SIGN` 凑一套。

## 页面服务

只在需要看三维结果时启动：

```text
python viewer/ik_server.py
```

监听 `127.0.0.1:8765`，浏览器打开终端打印的地址。同一端口只能有一个进程。`POST /api/ik`，JSON：

```json
{
  "method": "nls",
  "segment": [0, 85, 483.3892, 0, 1, 60],
  "z_sign": 1,
  "state": [0, 0, 0, 0, 0, 0, 0, 0, 0]
}
```

`method` 只能是 `nls`、`weighted`、`zerospace`、`sqp`、`qp`、`mpc`。成功时 HTTP 200，`ok` 为 true；`success` 仍表示两指是否都在 0.5 mm 内。`message` 里的三个数是线段中点误差（mm）、方向夹角（度）、长度误差（mm）。`qp` 和 `mpc` 多返回 `trajectory`。异常是 HTTP 400，`{"ok": false, "message": "..."}`。

请求体用 `segment`，不要再发旧的 3 维 `target`。

## 接到真机时保持不变的约定

- 关节轴、孔位平移、`pL`/`pR` 的正负 y、线段方向从左触点到右触点，都按 `model.py`。
- 模型输出度。若舵机协议用弧度或 0–1000 的脉宽，只在驱动层转换。`q6` 是右指角，左指命令是 `−q6`。
- 模型输出的底盘量是世界系绝对位姿（mm、度），不是轮子转速。
- 测量反馈先换成上面的 `state` 再送进求解器。`state0` 偏离真机当前姿态时，解可以在运动学上正确，但轨迹会从错误的起点出发。
- 改 `D1`、`A2`、`A3`、`A4`、`FINGER_Z0`、`FINGER_R`、孔位或 `DEFAULT_LIMITS_DEG` 时，同步 `viewer/arm_kinematics.js` 里的同名常量。
