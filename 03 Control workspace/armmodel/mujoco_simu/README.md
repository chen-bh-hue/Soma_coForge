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

## 已采集数据总目录

双击 [数据总目录](../datasets/catalog/index.html) 可按夹爪数和环境接触筛选采集批次，打开各批的独立查看器及原始清单。[逐轨迹 CSV](../datasets/catalog/episodes.csv) 可按任务、物块和数据划分读取，[JSON 索引](../datasets/catalog/catalog.json) 同时保存模型、数据字段、源轨迹和待补案例。索引中的路径相对于工程根目录，原始 NPZ 按批次存放。

采集新批次后，从工程根目录运行 `python -m mujoco_simu.dataset_catalog` 刷新目录。生成时会检查轨迹文件、数据划分、状态采样步长及跨批次模型校验值。原始字段、时间对齐及训练样本的读取示例见 [训练数据读取与对齐](dataset_input.md)。

## 物块完整表面点云

~~~powershell
python -m mujoco_simu.asset_point_clouds
python -m mujoco_simu.dataset_catalog
~~~

每个物块对应一份二进制 PCD 0.7，默认 **8,192 个 XYZ float32 点**。点云按 OBJ 三角面做表面采样，每个非退化三角面至少有一个采样点，剩余点按面积分配。输出沿用原 OBJ 的局部坐标轴、原点和米制单位。该点云描述几何表面，包含从单一视角会被遮挡的外表面。

`datasets/asset_point_clouds_v1` 下按 `train`、`validation` 和 `test` 存放。`point_clouds.json` 给出物块 ID、采样参数、OBJ 与 PCD 校验值。总目录的 CSV 和 JSON 用 `geometry_point_cloud` 关联目标物块，用 `environment_geometry_point_cloud` 关联同场景中的固定或自由物块。地面和墙面仍沿用各自的环境几何字段。

## 无夹爪的单物块自由运动数据集

在仓库根目录生成第一阶段数据：

```powershell
python -m mujoco_simu.free_flight --out datasets/free_flight_v1
```

默认生成 47 个物体模型和 752 条轨迹。形状包含长方体、球体、圆柱、现有工程里的七块索玛积木、随机凸多面体和随机非凸方块组合。每个场景只有一个自由刚体，初始位姿、线速度和角速度按种子采样，之后由重力与近似空气阻力推进。导出的初始加速度由实际初始物理状态计算。空气阻力施加在质心，转动使用刚体惯量；模型未加入空气对转动的扭矩。每个物体使用一个随机采样的均匀密度。

- `manifest.json` 是数据入口，记录轨迹所属的几何、文件路径、初始状态、物理参数、校验结果及数据集划分。同一个物体模型的所有轨迹都在同一个划分。
- `models/<asset_id>.obj` 是物体局部坐标系下的三角网格，单位为米，可以按三角面的面积采样点云和表面法向。体素组合只导出外表面，保留凹陷。旁边的 MJCF 定义仿真几何与惯量，球和柱的 OBJ 是对应解析几何的三角化表面。
- `episodes/<episode_id>.npz` 以 200 Hz 保存 `time`、`block_pose`、`block_velocity`、`block_acceleration`、空气阻力及 MuJoCo 原生状态 `qpos`、`qvel`。这些 `block_*` 字段沿用夹爪样例的顺序：位姿是 xyz + wxyz，速度和加速度是线量 xyz + 角量 xyz。点云网格和物块位姿共享质心原点。力与加速度在世界系中表达；接触表为空。

例如，用以下方式定位任意一条轨迹和对应的网格：

```python
import json
from pathlib import Path
import numpy as np

root = Path("datasets/free_flight_v1")
manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
episode = manifest["episodes"][0]
asset = next(item for item in manifest["assets"] if item["asset_id"] == episode["asset_id"])
mesh_path = root / asset["mesh"]
with np.load(root / episode["file"], allow_pickle=False) as data:
    print(mesh_path, data["block_pose"].shape, data["initial_acceleration"])
```

可用 `--seed`、`--assets-per-family` 和 `--trials-per-asset` 调节采集规模。输出目录须为空，可为每批数据指定不同目录。

## 无夹爪的环境碰撞数据集

```powershell
python -m mujoco_simu.environment_collision --source datasets/free_flight_v1 --out datasets/environment_collision_v1
python -m mujoco_simu.environment_viewer datasets/environment_collision_v1
Invoke-Item .\datasets\environment_collision_v1\viewer.html
```

默认使用全套 47 个原始模型，每个模型在四种环境各采 4 条。地面是 (z=0) 的平面，墙是有厚度的有限长方体，固定和自由运动物块均从目标物块所属划分内选择。自由运动的环境物块具有自身的位姿、速度、质量和惯量，和目标物块一起积分。原始 OBJ 和对应 MJCF 同名复制到新批次的 `models/`。

| 字段 | 含义 |
| --- | --- |
| `block_pose`、`block_velocity`、`block_acceleration` | 沿用自由飞行的 200 Hz 布局。这里的加速度由保存帧起始处的第一个子步速度增量求得，最后一帧使用前一子步。 |
| `block_acceleration_avg` | 相邻 200 Hz 样本间的平均加速度。第 1 帧使用向前区间，之后使用向后区间。 |
| `environment_*` | 环境类型、引用 OBJ 的 `environment_asset_id`、尺寸、固定/自由标记、同步位姿和运动量。自由物块保存质量及主惯量；固定环境无质量输入。 |
| `surface_friction`、`contact_friction`、`contact_solref`、`contact_solimp` | 剧集设定的滑动摩擦系数、每个接触实际使用的摩擦参数、接触柔顺与求解参数。摩擦可按部署条件作为可选模型输入。 |
| `contact_step`、`contact_time`、`contact_geom`、`contact_entity` | 稀疏接触表索引。物理子步 0.5 ms，`contact_step` 是力对应区间的起点。两个实体的 ID 按求解器 geom 顺序保存，目标为 0，环境为 1。 |
| `contact_point`、`contact_normal`、`contact_force`、`contact_torque_about_com` | 世界系接触点、指向目标物块的法向、作用在目标物块上的力及关于其质心的力矩。 |
| `event_*` | 首次受力前的状态、最后受力子步结束处的状态、线冲量和角冲量。少于或等于 5 ms 的未受力间隔并入同一事件。双物体状态按目标、环境排序。持续受力事件和截至剧集结尾仍在接触的事件单独标记。 |

每条轨迹要求实际发生接触。合格的样例会保留碰撞前的自由运动；若采样的发射条件未命中则重新采样，清单记录选中轨迹用了几次尝试。完整接触表在 NPZ 中。查看器内置抽帧轨迹和碰撞前后状态，力箭头显示当前预览帧附近的一个实际子步及其时间。

## 单夹爪、无环境碰撞的批量数据

```powershell
python -m mujoco_simu.grasp_collection --source datasets/free_flight_v1 --out datasets/single_gripper_v1
python -m mujoco_simu.environment_viewer datasets/single_gripper_v1
Invoke-Item .\datasets\single_gripper_v1\viewer.html
```

默认使用原有 47 个模型，每个模型采 8 条通过验证的轨迹。采集器从模型表面找出两侧相对的夹持点，据此设置指垫行程和开度。每条轨迹在物块开始飞行后读取一次真实状态，预测交会并规划从侧方静止起步的夹爪轨迹，随后闭合、夹持、张开释放。物块保持自由刚体，只有重力、近似空气阻力和指垫接触力参与动力学。尝试失败的次数和原因写入清单，NPZ 只收录通过夹持及释放检查的轨迹。

- `time`、`block_pose`、`block_velocity`、`block_acceleration`、`gripper_pose`、`tip_endpoints`、`tip_line_velocity`、`opening`、`opening_rate` 等按物理子步边界保存，步长 0.5 ms。速度和加速度使用世界系线量 XYZ 加角量 XYZ。加速度由上一子步的速度变化计算，初值用第一子步。
- `gripper_command` 与 `gripper_applied_wrench` 按区间保存，与下一次物理积分对应。指令顺序为基座 xyz、wxyz、目标线速度 xyz、目标开度。 `planning_step` 及 `planning_block_*` 是用于预测交会的实际物块状态。
- `contact_*` 是子步接触表，`contact_step * timestep` 是力对应的区间起点。`contact_pad_id` 的 0 和 1 分别代表左右指垫。接触力和力矩是世界系下作用在物块上的量。`pad_inward_force` 是按左右指垫聚合的闭合轴分量。
- `phase_*` 保存首次碰触前、双指稳定夹持开始后、张开指令开始前和完全释放后的物块、夹爪精确状态。`bilateral_grasp_mask` 标记两侧受力子步；验收要求至少 25 ms 连续双侧受力，释放后至少 25 ms 无再接触。

查看器可离线播放夹爪追赶和释放、跳到两个阶段，并查看目标与实际开度、双指夹紧力及碰撞前后速度。三维物块使用原 OBJ，完整状态和力仍在 NPZ 内。

## 单夹爪与环境碰撞的批量数据

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -m mujoco_simu.grasp_environment --source datasets/free_flight_v1 --out datasets/gripper_environment_v1 --jobs 10
python -m mujoco_simu.environment_viewer datasets/gripper_environment_v1
Invoke-Item .\datasets\gripper_environment_v1\viewer.html
```

默认对每个原始模型采集八条轨迹，覆盖地面、墙面、固定物块、自由物块与两种事件顺序的组合。环境物块从相同的数据划分选择。夹爪从侧面静止起步。对于先碰撞的轨迹，等待环境接触停止后，根据物块实际的位姿、线速度和角速度计算交会及夹爪朝向。对于先释放的轨迹，从侧方拦截并完成释放后，物块继续在重力和空气阻力下飞行，再与环境相撞。只有符合实际事件顺序、通过双指夹持和释放检查的轨迹才会被保存。

- `contact_source` 的 0 表示指垫，1 表示环境。两类接触仍保存在同一张按物理子步排序的表中，力和力矩都表达为作用在目标物块上的世界系向量。环境行的 `contact_pad_id` 为 -1；指垫行的 0、1 分别表示左、右。 `surface_friction`、`environment_friction` 分别是指垫与环境的滑动摩擦系数，各行的实际摩擦参数通过 `contact_friction` 读取。
- `event_source` 对碰撞事件使用相同编号。`event_start_step`、`event_end_step` 指向 0.5 ms 的状态边界，可用它们取得物块、夹爪、环境的同步状态。`event_pose_*` 和 `event_velocity_*` 的实体轴依次为目标和环境。 `phase_*` 另保存夹持与释放前后的快照。
- 独立查看器按环境、事件顺序和物块筛选。两种颜色的箭头分别表示指垫和环境接触力；可分别跳到首次环境碰撞和夹持，查看事件前后速度、双指受力和开度。完整接触力仍在 NPZ 中。

## 双夹爪依次夹持、无环境碰撞的批量数据

~~~powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -m mujoco_simu.relay_collection --source datasets/single_gripper_v1 --out datasets/two_gripper_relay_v1 --jobs 12
python -m mujoco_simu.environment_viewer datasets/two_gripper_relay_v1
Invoke-Item .\datasets\two_gripper_relay_v1\viewer.html
~~~

默认复用单夹爪数据里的 47 个模型和划分，每个模型采四条接力轨迹。单夹爪样例提供首次抛射条件和第一个夹爪的开度指令，两个夹爪的交会路径都在新仿真中按实际观测重新规划。二号夹爪在相对侧面停靠。确认一号指垫接近完全张开，且至少 3 ms 无接触后，才用当时物块的实际位姿、线速度和角速度规划第二次交会。全过程保留两次双侧夹紧和两次完全释放。

- 原始状态和子步接触均为 0.5 ms。夹爪状态、运动指令和双指受力的时间轴后有一个槽位轴，0 为先手夹爪，1 为接力夹爪。\`gripper_plan_start_step\` 和 \`planning_block_*\` 记录每次规划使用的实际状态。 \`surface_friction\` 按夹爪编号保存。
- \`contact_gripper_id\` 和 \`event_gripper_id\` 分别标识稀疏接触表与事件表所属夹爪；\`contact_pad_id\` 为左指垫 0 或右指垫 1。作用力、力矩和事件冲量均采用世界坐标系下作用在物块上的方向。
- \`phase_step\` 和 \`phase_time\` 的形状是 \`[2, 4]\`，四列依次为首次受力、建立双指夹持、开始释放、最后受力后。\`phase_block_*\` 与 \`phase_gripper_*\` 保留这些边界的状态。后者的前两个轴是事件归属夹爪和阶段，之后的夹爪轴包含两只夹爪的同步状态。

离线查看器可以分别跳到两次夹持，在事件下拉框里查看两次释放，并切换两只夹爪的目标/实际开度或左右指垫受力。查看器使用抽帧，NPZ 保留完整数据。

## 双夹爪依次夹持与环境碰撞的批量数据

~~~powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -m mujoco_simu.relay_environment --out datasets/two_gripper_environment_v1 --jobs 16 --attempts 18
python -m mujoco_simu.environment_viewer datasets/two_gripper_environment_v1
Invoke-Item .\datasets\two_gripper_environment_v1\viewer.html
~~~

按地面、墙面、固定物块和自由物块，以及首次夹持前、两次夹持之间和第二次释放后分组。目标与环境物块沿用原来划分。环境形状和两只浮动夹爪与前几批相同。对于两次夹持之间的碰撞，第二只夹爪在第一只完全释放且环境接触结束后，从侧方静止起步，并以当时物块的实际状态规划交会。夹持与环境接触重叠的尝试会被剔除。有缺口时可使用 `--retry-missing` 对缺失组合继续采集，已采好的轨迹保留。

难复现的缺口可同时加 `--resample` 和新的 `--seed`。这会重新采样碰撞布局与第二只夹爪的接近路径。地面场景会优先尝试接触面较平、支撑位置接近质心投影的落地姿态，以减少反弹时的旋转。验收仍使用原有碰撞顺序、双指持握和释放条件。补采后重建查看器并运行 `python -m mujoco_simu.dataset_catalog` 刷新总目录。

- `contact_source` 为 0 时由指垫施力，`contact_gripper_id` 和 `contact_pad_id` 给出夹爪编号、左右指垫。来源为 1 时由环境施力，两种 ID 均为 -1。几何对和接触时间均保存，力和力矩统一作用在目标物块上，采样步长为 0.5 ms。
- `surface_friction` 是两个夹爪的滑动摩擦系数，`environment_friction` 是环境摩擦系数，`contact_friction` 是每个接触实际使用的参数。固定环境记录位姿与几何，自由环境物块另有同步状态和惯量。
- `phase_step`、`phase_*` 保存两次夹持和释放前后的秩序及状态。 `event_source`、`event_gripper_id` 识别碰撞事件；`event_environment_phase` 用 0、1、2 分别表示首次夹持前、两次之间及第二次释放后。事件边界索引对应所有实体的状态。反弹后若发生额外碰撞，也按实际时段保留。

独立查看器可按环境和主要碰撞阶段筛选，分别跳到两次夹持和环境碰撞，并用三种颜色区分两只夹爪和环境的接触力。

## 单夹爪持续夹持与搬运动作

~~~powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -m mujoco_simu.sustained_grasp --out datasets/sustained_grasp_v1 --jobs 16 --trials 16
python -m mujoco_simu.environment_viewer datasets/sustained_grasp_v1
Invoke-Item .\datasets\sustained_grasp_v1\viewer.html
~~~

沿用单夹爪批次的模型和数据划分，以已有的抛射状态作为采样起点。夹爪根据新仿真的实际飞行状态规划交会。检测到双指受力后，按顺序执行减速稳持、平移、转动、平移加转动和再次换向。每段采用连续的位姿、速度和加速度参考。动作幅度、方向、时长、夹紧强度及摩擦参数均变化。片段结束时物块仍在夹爪内，物块通过接触受力保持，滑移和相对转动会保留在数据里。

- 位姿和速度按 200 Hz 保存。`physics_step_at_frame` 把状态帧映射到 0.5 ms 子步。`gripper_command`、指垫开度伺服量、实际执行器力、双侧受力掩码和接触力保留子步分辨率。
- `action_names` 与 `action_boundary_time` 给出动作顺序和起止时间。`action_*_pose`、`action_*_velocity` 保存边界状态。`block_pose_in_gripper`、`relative_displacement`、`relative_rotation_rad` 保存物块相对夹爪的运动，后两项相对于开始稳持时。
- `contact_pad_id` 区分左右指垫。滑动摩擦和等效扭转摩擦分别通过 `surface_friction`、`torsional_friction_m` 记录。力控制阶段使用等效弹簧目标，`gripper_command` 的开度列可能小于零；模拟关节行程仍限制实际指垫不相互穿过。
- 球体用圆形指垫无法稳定完成动作时，可用 `--retry-missing` 补采。补采使用实体平面指垫，并在清单与 NPZ 中记录指垫形状和尺寸。
- 只有完成全部动作且夹持通过验证的轨迹才会保存。稳持到结束期间要求至少 97% 子步双指受力，任何连续失去双指受力的区间至多 14 ms，最终子步仍须受力。数据清单列出轨迹时长、双指受力比例、最大相对位移与转角、动量残差以及未收录的尝试。

离线查看器可切换模型和轨迹、按动作跳转、调整播放速度，并查看夹爪开度、左右指垫力和物块相对运动。

## 双夹爪同时持续夹持与协同搬运

~~~powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -m mujoco_simu.cooperative_grasp --out datasets/cooperative_grasp_v1 --jobs 16 --trials 8
python -m mujoco_simu.environment_viewer datasets/cooperative_grasp_v1
Invoke-Item .\datasets\cooperative_grasp_v1\viewer.html
~~~

场景只有一个自由物块和两只独立浮动夹爪。根据原有 OBJ 搜索同一闭合方向下的两条不同夹持线。两只夹爪从各自打开的位置闭合，建立双指接触后完成减速稳持、平移、转动、平移加转动和差动换向。最后一段给两只夹爪施加小幅反向位置偏差及不同的夹紧力。每条轨迹末尾仍处于双夹爪夹持。物块与指垫通过碰撞约束和摩擦交换力，物块的位置和速度由动力学积分产生。

- `gripper_pose`、`gripper_command`、`finger_actuator_force`、`pad_inward_force`、`relative_displacement` 和 `relative_rotation_rad` 等记录了两只夹爪。时间轴后的槽位 0、1 分别表示夹爪 1、2。双夹爪接触表用 `contact_gripper_id` 和 `contact_pad_id` 标记夹爪和左右指垫。 `physics_step_at_frame` 将 200 Hz 状态对应到 0.5 ms 的控制与接触子步。
- `action_boundary_time` 和 `action_*` 给出各动作边界的时间及两爪和物块状态。 `simultaneous_grasp_mask` 标记每个子步四个指垫是否同时受力。物块相对两只夹爪的位姿和相对变化直接保存在 NPZ 中。
- `surface_friction` 和 `torsional_friction_m` 按夹爪记录。`differential_amplitude_m` 是末段每只夹爪的局部反向位移幅值。两条夹持线和有限宽度的平面指垫尺寸也随轨迹保存。

查看器可跳到两只夹爪建立接触及各个动作，按夹爪切换开度、指垫受力和物块相对运动。

## 双夹爪同时持续夹持与环境接触

~~~powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -m mujoco_simu.cooperative_environment --out datasets/cooperative_environment_v1 --jobs 16 --attempts 10
python -m mujoco_simu.environment_viewer datasets/cooperative_environment_v1
Invoke-Item .\datasets\cooperative_environment_v1\viewer.html
~~~

两个独立浮动夹爪在不同位置夹住同一自由物块。共同稳持后，夹爪带着物块接近地面、墙面、固定物块或自由物块，发生接触后撤回，再执行平移、转动和差动换向。部分接触动作在移向环境的同时绕接触方向转动。自由环境物块在仿真开始时获得初始速度，随后受重力、空气阻力和接触力自由运动。模型求解目标物块与环境、目标物块与指垫的接触。

- 原始模型和划分沿用双夹爪无环境批次，环境物块从同一数据划分中选择。`environment_kind`、`environment_asset_id`、`environment_pose`、`environment_velocity` 和 `environment_half_size` 给出环境几何与运动。每只夹爪的摩擦和环境摩擦分别保存。
- `contact_source` 为 0 时由指垫施力，`contact_gripper_id` 和 `contact_pad_id` 给出夹爪和指垫编号。来源为 1 时由环境施力，两种 ID 均为 -1。接触位置、力和力矩均在世界系中记录，步长为 0.5 ms。
- `environment_event_start_step`、`environment_event_end_step` 定位开始受力前和最后受力后的子步边界。 `environment_event_*_before` 与 `environment_event_*_after` 保存物块、两只夹爪和环境的精确位姿、速度；分别保存环境冲量和同一期间的夹爪冲量。常规状态按 200 Hz 保存。
- 每条轨迹至少有一次发生在预定接近、撤离区间内的完整环境接触。要求第一步环境受力时两只夹爪同时夹持，环境受力期间的共同夹持比例至少为 97%，结束时目标物块仍由两只夹爪夹持。未通过的尝试不收录，可用 `--retry-missing` 补采缺口。

独立查看器按环境和模型筛选，可跳到两次夹持或环境接触，用三种颜色区分夹爪 1、夹爪 2 和环境接触力。事件面板显示原始子步边界的碰撞前后速度。

## 双夹爪持续差动夹持

~~~powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -m mujoco_simu.cooperative_grasp --differential --out datasets/cooperative_differential_v1 --jobs 16 --seed 20261225 --trials 2 --attempts 12
python -m mujoco_simu.environment_viewer datasets/cooperative_differential_v1
Invoke-Item .\datasets\cooperative_differential_v1\viewer.html
~~~

沿用持续协同夹持批次的物块 OBJ、XML 和资产级数据划分。每种物块默认每种情形采两条。两只浮动夹爪先双指夹持，做平移、转动及组合动作，再做两次平滑的差动脉冲，随后恢复共同稳持。场景无环境碰撞。

- `position_offset` 给两只夹爪的指尖连线中心施加反向位移指令。
- `orientation_offset` 围绕各自的指尖连线中心施加反向转动指令。
- `combined_offset` 同时施加反向位移和反向转动。
- `motion_lag` 两只夹爪做同向位移和转动，第二个脉冲交换领先夹爪并反向运动。

`differential_pulse_start_step`、`differential_pulse_end_step` 和 `differential_pulse_sign` 的轴依次是脉冲、夹爪。起止步对应平滑脉冲的零偏移边界。`differential_offset_world` 每个物理子步保存各夹爪的平移偏移和旋转向量，单位 m、rad。`gripper_command_linear_acceleration_angular_velocity` 保存夹爪基座的线加速度和角速度指令，单位 m/s²、rad/s。常规 `gripper_command`、指垫力、物块和夹爪状态及动作边界快照与持续夹持批次一致。

`differential_relative_position` 和 `differential_relative_angle_rad` 随 200 Hz 状态帧记录，列顺序为指令、实测。位置比较两夹爪指尖中心之间的世界系向量，姿态比较两夹爪的相对转动，两者均以差动起点为基准。有对应指令的通道沿指令轴取有符号投影，未施加对应指令的通道保存范数，可观察耦合响应。查看器用 mm 和度显示曲线。

接触仍按 0.5 ms 保存，`contact_gripper_id` 和 `contact_pad_id` 的编号均从 0 开始。每条轨迹要求差动段和恢复段各有至少 97% 的子步满足四个指垫同时受力，并通过物块线动量校验。可用 `--retry-missing` 配合新 `--seed` 补采清单中的缺失案例。

## 高速物块与独立夹爪的采集样例

从仓库根目录运行。长方体获得一次抛射初速度，随后由重力、近似空气阻力和接触力推进。浮动夹爪从飞行路径侧方静止起步，使用物块初始位置及速度预测自由飞行轨迹，在驱动力预算内选择交会时刻。夹爪先完成侧向接近，再跟上物块并双指闭合。减速后夹爪张开抬离，释放物块。这个样例在抛射开始时规划一次交会，随后跟踪该条轨迹。

```powershell
python -m mujoco_simu.flight_contact --out samples/flight_contact.npz
python -m mujoco_simu.flight_contact --replay samples/flight_contact.npz
```

采集需要可用的 MuJoCo 离屏渲染。回放使用文件里的 MJCF、时间、关节位置和速度按原轨迹播放，默认以实时时间的 5% 循环。可用 `--speed` 调速；采集时用 `--dt` 调整物理步长，例如用 `--dt 0.00005` 比较碰撞结果。

默认的抛射初速度为 `(4, 0, 0.65)` m/s。使用 `--launch-xz 3.7 0.55` 可改变水平和竖直初速度，交会计划也根据新初始状态重新计算。超出场景可达范围时，采集程序会报告计划或夹持验证失败。

用 `np.load(path, allow_pickle=False)` 打开样例。物理步长默认 0.1 ms，深度点云每 10 ms 一帧。数组约定如下：

| 字段 | 含义 |
| --- | --- |
| `time`、`qpos`、`qvel`、`block_pose`、`block_velocity`、`block_acceleration` | 物理步边界状态。位姿为 xyz + wxyz，运动量为线性 xyz + 角 xyz，均在世界系表达。加速度为上一子步速度差除以步长，初值为空（NaN）。 |
| `gripper_pose`、`tip_endpoints`、`tip_line_center`、`tip_line_velocity`、`tip_line_acceleration`、`opening`、`opening_rate` | 动态夹爪和固定在左右指垫上的参考点。连线运动量由中点平移与夹爪旋转构成，开度单独保存。 |
| `gripper_command[k]`、`gripper_applied_wrench[k]` | 区间 `[time[k], time[k+1])` 使用的目标 xyz、wxyz、目标线速度 xyz、目标开度，以及施加到基座的世界系力与力矩。 |
| `block_drag_force`、`planned_intercept_time`、`planned_intercept_block_state` | 每个子步作用于质心的近似空气阻力，计划交会时刻，以及规划时预测的物块位置和线速度。实际接触时刻由接触表确定。 |
| `contact_*` | 稀疏子步接触表。 `contact_step` 是区间起点下标，`contact_geom` 保存求解器中两侧 geom ID，可用文件内的 `scene_xml` 查名。记录点、法向、作用在物块上的力、接触点力矩、关于物块质心的力矩和有符号接触距离；向量在世界系表达。 |
| `pad_inward_force`、`bilateral_grasp_mask` | 每个子步左右指垫沿闭合轴施加的向内力。两侧都超过 0.5 N 时该子步标记为双侧受力。样例验收还检查连续双侧受力时间及夹持期间物块相对夹爪中心的位移。 |
| `cloud_xyz_world`、`cloud_offsets`、`cloud_state_index`、`cloud_camera_index` | 四路虚拟深度相机回投并融合的可见点云。第 j 帧的点位于 `cloud_offsets[j]:cloud_offsets[j+1]`，对应状态 `cloud_state_index[j]`。每个点带相机索引，内参在 `camera_intrinsics`，相机到世界变换在 `camera_to_world`（MuJoCo 相机轴）。 |
| `initial_cloud_xyz_block`、`verification_json` | 交互前覆盖六个面的深度点云（物块局部坐标系），以及碰撞前后速度、冲量和动量残差。 |

位置、速度和力使用 SI 单位。接触表可直接按子步积分冲量，并与夹持前、释放后的物块动量变化比较。

### 双夹爪接力

```powershell
python -m mujoco_simu.flight_contact --relay --out samples/flight_contact_relay.npz
python -m mujoco_simu.flight_contact --replay samples/flight_contact_relay.npz
```

第二个夹爪停在飞行路径另一侧。第一个夹爪开始张开且至少连续 2 ms 没有求解出接触力后，第二个夹爪从静止起步，用当前物块的位置、姿态、线速度和角速度预测交会，再夹持和释放。两个夹爪分别用蓝色和绿色显示。

接力文件（`schema_version=4`）沿用上表字段。夹爪状态、指令、基座施加的力和力矩、双侧夹持掩码及指垫向内力均增加夹爪维，位于时间维之后。夹爪轴索引 **0** 对应蓝色夹爪，**1** 对应绿色夹爪。接触表仍是稀疏表，`contact_gripper_id` 标明夹爪，`contact_pad_id` 标明左指垫（0）或右指垫（1）。可通过 `gripper_plan_start_step`、`planning_block_pose` 和 `planning_block_velocity` 核对每个夹爪开始规划时实际看到的物块状态。单夹爪文件的形状与回放命令沿用原格式。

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
