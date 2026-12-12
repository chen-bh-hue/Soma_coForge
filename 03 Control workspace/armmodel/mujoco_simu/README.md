# MuJoCo 仿真 API

此包提供无界面的仿真、物块中心观测、接触线段状态、轨迹采集和 Gymnasium 接口。默认场景为七块索玛积木和一条 JetArm；`Simulation` 可加载自定义 MJCF，用 `fingertip_sites` 配置任意数量的平行夹爪。默认 XML **没有** 第二条机械臂。

默认 JetArm 的整条机械臂和夹爪运动树由 `Arm_model_URDF` 的 xacro 生成，再经 MuJoCo 的 URDF 导入器转换；每个连杆的外观网格和局部变换也来自原 URDF。机械臂在底盘上的安装原点为 `(0, 85, -5) mm`，安装时绕 z 轴转 90°，抵消原 URDF 的基座外观网格 −90° 旋转，使四对安装孔重合。底盘孔位、轮心和地面高度继续沿用 `model.py`；URDF 的 `joint1` 局部高度为 50 mm，因此其世界高度为 45 mm，和 `model.py` 的 43.5 mm 简化值相差 1.5 mm。真实舵机角度 q6 限于 −5° 到 90°，按实机照片校准为 `r_joint = 90° − q6`：舵机约 +10° 时，URDF 关节约 +80°，两指保持在各自齿轮的一侧。`model.py` 的 q6 仅作为简化运动学参数；真实指端位置从原机连杆上的 site 读取，抓取姿态通过 MuJoCo 指端位置求解。

![从 URDF 导入的默认场景](docs/model_aligned.png)

![原机夹爪近景](docs/original_gripper.png)

## 安装

在仓库根目录执行：

```bash
python -m pip install -e ".[rl]"
```

不需要强化学习接口时可用 `python -m pip install -e .`。网格资源随包安装，外部程序无需依赖仓库的 URDF 目录。交互式旧演示仍可用 `python -m mujoco_simu.main` 启动。

修改 `Arm_model_URDF` 后，在仓库根目录执行 `python -m pip install -e ".[rebuild]"`，再运行 `python -m mujoco_simu.model.jetarm_6dof.rebuild_from_urdf`，更新包内的 `original_arm.urdf` 和 `jetarm_6dof.xml`。原机夹爪的示例抬起动作已用 1.5 cm 物块验证；其他尺寸需要按原机接触几何重新标定抓取控制参数。

## 无界面运行与数据采集

```python
import numpy as np
from mujoco_simu import SomaSimulation, collect_trajectory, training_windows

sim = SomaSimulation(edge=0.02, control_dt=0.02)
obs = sim.reset()
print(sim.actuator_names)                  # 9 个位置执行器
print(obs["object_pose"].shape)           # (7, 7): xyz + wxyz
print(obs["contact_line_pose"].shape)     # (1, 7): 中心 + wxyz
print(sim.object_points(0).shape)         # 物块局部坐标系中的角点云

hold = sim.data.ctrl.copy()
episode = collect_trajectory(sim, lambda obs: hold, 100, contact_labels=True)
episode.save_npz("data/soma_episode.npz")
windows = training_windows(episode, object_index=0, history=8, horizon=10)
print(windows["object_history"].shape)    # (84, 8, 13)
print(windows["contact_history"].shape)   # (84, 8, 1, 15)

sim.restore(sim.snapshot())
predicted = sim.rollout([hold] * 5)       # 返回预测状态，原仿真状态自动恢复
```

`object_pose` 为世界系 xyz (m) 和 wxyz 四元数；`object_velocity` 为世界系线速度、角速度 (m/s, rad/s)。`contact_line_pose` 的 x 轴沿左指尖指向右指尖；夹爪参考方向定义其绕线段轴的朝向。`contact_line_length` 为指尖 site 间距，另有线段速度和长度变化率。`relative_contact_line_pose` 是在物块局部坐标系中的线段位姿。默认指尖 site 固定在原机 `l_out_link` / `r_out_link` 的指端，随实体连杆运动；它们不等于 `model.py` 的等效 `pL/pR`。`training_windows` 只把物块和触点运动放进输入，**不包含**接触力；`contact_labels=True` 把仿真接触力单独保存为可选监督标签。

`step(control)` 接受 MuJoCo 执行器原生单位中的目标值，返回新的观测。`reset`、`set_free_body_pose`、`snapshot`、`restore`、`rollout` 可用于场景设置、模型预测控制和反事实轨迹。每次 `step` 默认执行一个控制周期（默认 20 ms，对应 10 个 2 ms MuJoCo 子步）。

## 自定义多臂场景

```python
from mujoco_simu import Simulation

sim = Simulation(
    "my_two_arm_scene.xml",
    object_bodies=("block",),
    tracked_bodies=("left_gripper", "right_gripper"),
    fingertip_sites=(("arm1_left_tip", "arm1_right_tip"),
                     ("arm2_left_tip", "arm2_right_tip")),
    control_dt=0.02,
)
```

每个 site 对生成一条触点线段，`contact_line_pose` 的首维是机械臂数。MJCF 应提供物块自由关节、机械臂及执行器。可向 `Simulation` 传入 XML 路径或已编译的 `MjModel`，也可用 `Simulation.from_xml_string(xml, assets=...)` 在内存中创建场景。本包按模型名读取状态并执行控制。学习预测器、接触空间 MPC 和现成的多臂 MJCF 尚未在此包实现。

包内 `_kinematics.py` / `_inverse_kinematics.py` 是仓库根目录 `model.py` / `ik.py` 的包内副本，避免外部项目的同名模块影响抓取规划。更新根目录运动学实现时，请同步这两个副本。

## 强化学习

```python
import numpy as np
from mujoco_simu.gym_env import make_soma_goal_env

env = make_soma_goal_env(piece_index=0, goal_position=np.array([0.0, 0.3, 0.04]))
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

动作在 [-1, 1] 内，并映射到执行器目标范围。默认奖励是目标物块位置误差的负值，成功时加 1；任务奖励可通过 `ObjectGoalEnv(reward_fn=...)` 更换。`info["raw_observation"]` 保留结构化状态。这里的 Gym 接口只是训练环境，不包含强化学习算法。
