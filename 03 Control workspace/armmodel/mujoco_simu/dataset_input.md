# MuJoCo 训练数据读取与对齐

当前总目录有 4,700 条场景轨迹和 47 份完整表面点云。正式数据的读取单位是一个场景 NPZ 加一个或两个资产 PCD。训练样本可以从一条场景轨迹切出多个历史与未来时间窗。先按 CSV 的 `split` 筛选轨迹，再在各自划分内切窗。

## 直接加载已打包的训练数据

`datasets/training_windows_v1` 是统一后的 200 Hz 数据。每个窗口取含当前帧的 20 帧历史（相对时间 -95 至 0 ms），并预测后续 5 帧（+5 至 +25 ms）。窗口每 5 ms 滑动一次，历史首帧还需要一帧过去速度计算加速度。窗口完全处于同一源轨迹和划分内。

~~~python
from torch.utils.data import DataLoader
from mujoco_simu.learning_dataset import PredictionDataset

path = "datasets/training_windows_v1"
train = PredictionDataset(path, "train")
validation = PredictionDataset(path, "validation")
test = PredictionDataset(path, "test")

batch = next(iter(DataLoader(train, batch_size=16, shuffle=True)))
print(batch["object_points"].shape)       # torch.Size([16, 8192, 3])
print(batch["gripper_history"].shape)     # torch.Size([16, 20, 2, 24])
print(batch["target"].shape)              # torch.Size([16, 5, 18])
~~~

加载器实现 PyTorch 的 map-style 接口，也可按 `train[0]` 直接读取 NumPy 字典。点云按物块共享保存，状态以分割后的内存映射数组存放，窗口在索引读取时构造。每个形状字段不含批次维；加载器负责补掩码和缺失槽位。

| 加载器字段 | 单窗口形状 | 内容 |
| --- | --- | --- |
| `object_points`、`environment_points` | `[8192, 3]` 各一份 | 各自的物块局部坐标。无环境物块时环境点云填零 |
| `object_history` | `[20, 19]` | 当前目标锚点下的位姿 7、线角速度 6、线角加速度 6 |
| `gripper_history`、`gripper_present` | `[20, 2, 24]`、`[20, 2]` | 两个夹爪槽位和布尔掩码 |
| `environment_history`、`environment_present` | `[20, 13]`、`[20]` | 环境位姿 7、线角速度 6、布尔掩码 |
| `environment_point_mask`、`environment_type`、`environment_dynamic` | 标量 | 是否有环境 PCD、环境类型和是否自由运动。类型从 0 起依次为无、地面、墙面、固定物块、自由物块 |
| `environment_half_size_m`、`environment_physics` | `[3]`、`[5]` | 墙几何半尺寸，环境摩擦、质量和三个主惯量。无动力学环境的质量与惯量字段为零 |
| `gravity`、`target` | `[3]`、`[5, 18]` | 当前锚坐标系下的重力，以及位移 3、相对旋转向量 3、线角速度增量 6、线角加速度增量 6 |

`episode_id`、`anchor_frame`、`anchor_time_s` 和 `anchor_pose_world` 用于追溯与转换回世界系。原始动作和 0.5 ms 接触力通过 `training_index.json` 中的 `source_file` 回查，统一训练输入只使用历史实际状态。若需重建，使用 `python -m mujoco_simu.learning_dataset --out <新的输出路径>`。

## 从索引加载一条轨迹

在工程根目录打开 `datasets/catalog/episodes.csv`。每行的路径相对于工程根目录。

| 列 | 用途 |
| --- | --- |
| `batch_id`、`episode_id`、`split` | 决定任务、轨迹和训练／验证／测试划分 |
| `file` | 用 `np.load(path, allow_pickle=False)` 读取原始轨迹 |
| `geometry_point_cloud` | 目标 PCD，固定 `(8192, 3)`、float32 XYZ，单位为米，坐标是目标物块的局部坐标 |
| `environment_geometry_point_cloud` | 固定或自由环境物块的局部 PCD。地面、墙和无环境场景留下空值 |
| `state_dt_s`、`physics_dt_s` | 状态帧间隔及物理子步间隔 |

正式批次的 PCD 来自 OBJ 的完整表面，可在整条轨迹中复用。两个早期样例另带逐帧仿真深度点云；正式批次使用几何点云。物块当前处于世界系时，点的位置为 `R(q)·p_local + x`。输出以下述当前物块坐标系为基准时，目标 PCD 可以直接使用。

## 原始 NPZ 的形状

令 `T` 为记录帧数，`S` 为实际积分的子步数，`G` 为场景里的夹爪数，`C` 为稀疏接触行数。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `time`、`physics_step_at_frame` | `[T]` | 秒及对应的物理子步号。无后者时可用 `round(time / timestep)` |
| `block_pose` | `[T, 7]` | 世界系位置 XYZ 和四元数 WXYZ |
| `block_velocity`、`block_acceleration` | `[T, 6]` | 世界系线量 XYZ 与角量 XYZ，分别用 m/s、rad/s 和 m/s²、rad/s² |
| `tip_endpoints` | `[T, G, 2, 3]` | 世界系两指尖位置，端点顺序为左、右 |
| `gripper_pose` | `[T, G, 7]` | 浮动夹爪基座位姿。四元数给出绕指尖连线的转向信息 |
| `tip_line_velocity`、`tip_line_acceleration` | `[T, G, 6]` | 指尖连线中心的线量，拼接夹爪基座的角量 |
| `opening`、`opening_rate` | `[T, G]` | 实际两指尖间距和开度变化率，单位 m 和 m/s |
| `gripper_command` | `[S, G, 11]` | 每个子步的基座位置 XYZ、WXYZ 四元数、基座线速度 XYZ、开度指令 |
| `pad_inward_force`、`bilateral_grasp_mask` | `[S, G, 2]`、`[S, G]` | 左右指垫向内力（N）与双指夹持标签 |
| `contact_step`、`contact_point`、`contact_force` | `[C]`、`[C, 3]`、`[C, 3]` | 物理子步编号、世界系接触点（m）、施加在目标物块上的世界系力（N） |
| `environment_pose`、`environment_velocity` | `[T, 7]`、`[T, 6]` | 有环境的批次给出环境状态。固定环境的速度为零 |

单夹爪文件省略轴 `G`，无夹爪文件省略相应字段；读入时可补轴、填充到两个夹爪槽，并加 `gripper_present[K, 2]`。这个掩码表示槽位是否有实际夹爪。接触标签可另外保存，夹爪在接近、接触和离开时的历史状态都可以使用。若设备没有相应观测，仿真真实接触点、接触力和双指夹持掩码适合作为监督或分析信息。

带指垫和环境的批次用 `contact_source` 的 0、1 分别表示指垫和环境；双夹爪批次的 `contact_gripper_id` 为 0、1，环境为 -1。单夹爪可按场景补编号 0，纯环境碰撞的接触行都属于环境。重对齐到 5 ms 帧时，一帧的冲量按 `J = timestep × Σ F` 对区间 `[s_k, s_{k+1})` 内的原始行求和，按来源和夹爪分别积累。保留 0.5 ms 原始接触表供冲击分析。

## 一种统一的输入与输出

正式批次的物理子步都是 0.5 ms。状态间隔有 0.5 ms 和 5 ms 两种：前者每 10 帧取一帧即可与后者对齐。平移、速度和开度按状态帧索引；指令和接触力按子步索引。若使用速度差估计加速度，在统一时间网格上用向后差分，可避免从未来取值，也统一了跨碰撞时的加速度含义。

以下例子采用 200 Hz、8 帧历史（含当前帧）、预测未来 5 帧。用**当前帧**物块位姿作为固定坐标变换，历史和每个预测步都使用同一个锚点。

| 张量 | 建议形状 | 内容 |
| --- | --- | --- |
| `object_points` | `[8192, 3]` | 目标物块局部 PCD |
| `object_history` | `[8, 19]` | 位置 3、WXYZ 姿态 4、线角速度 6、线角加速度 6 |
| `gripper_history` | `[8, 2, 24]` | 左右端点 6、基座 WXYZ 姿态 4、实际开度 1、相对开度 1、指尖连线线角速度 6、线角加速度 6 |
| `gripper_present` | `[8, 2]` | 夹爪槽位掩码 |
| `environment` | 可选 | 类型、当前位姿与速度及摩擦；平面可用位姿得到法向和原点，墙另带半长宽高，两类环境物块用 PCD 加位姿，自由物块可加质量与惯量 |
| `target` | `[5, 18]` | 相对当前帧的位移 3、相对旋转向量 3、线角速度增量 6、线角加速度增量 6 |

开度比以当前夹持线的参考宽度为分母。追夹、接力和单夹爪持续夹持可取 `planned_grasp_width`。当前双夹爪持续夹持系列可按其采集规则用 `gripper_open_width - 0.038` m 恢复该宽度。开度比描述夹紧程度，实际力还受指垫、控制命令和接触几何影响。有可用的指尖力或电流观测时可另作输入。指线方向可由右端点减左端点恢复；需要专用的指线坐标系时，再用基座方向确定绕轴转角。质量和惯量应与是否能在真实输入中观测一致，几何相同的刚体仍可能因质量和惯量不同而有不同响应。

物块姿态增量取 `Log(R_now⁻¹·R_future)`，单位 rad。未来控制指令只有在部署时也能提前获得时才可作为条件输入；未来实测夹爪状态及接触力保留在标签侧。用绝对时间或秒数设置预测窗口，即使日后更改记录频率也能复现同样的预测时长。

## 可运行的双夹爪加固定物块示例

从工程根目录运行。例中目标和固定环境物块都使用 `box-001`，两者各有自己的场景位姿。截取 0.690 s 为当前帧，预测 0.695–0.715 s。环境摩擦指该固定物块与目标物块之间的接触参数。

~~~python
from pathlib import Path
import csv
import numpy as np
from scipy.spatial.transform import Rotation

root = Path.cwd()
with (root / "datasets/catalog/episodes.csv").open(encoding="utf-8-sig", newline="") as handle:
    row = next(r for r in csv.DictReader(handle)
               if r["episode_id"] == "box-001-cooperative-fixed_block-01")

def read_xyz_pcd(path):
    header, payload = path.read_bytes().split(b"DATA binary\n", 1)
    assert b"FIELDS x y z\n" in header and b"POINTS 8192\n" in header
    return np.frombuffer(payload, dtype="<f4").reshape(8192, 3)

def take_rotation(wxyz):
    return Rotation.from_quat(wxyz[..., [1, 2, 3, 0]].reshape(-1, 4))

def as_wxyz(rotation):
    q = rotation.as_quat()[:, [3, 0, 1, 2]]
    return q * np.where(q[:, :1] < 0, -1, 1)

with np.load(root / row["file"], allow_pickle=False) as data:
    step_dt = data["timestep"].item()
    physics = data["physics_step_at_frame"]
    interval = 0.005
    grid = np.flatnonzero(physics % round(interval / step_dt) == 0)
    t = data["time"][grid]
    k = int(np.searchsorted(t, 0.690 - 1e-9))
    past = np.arange(k - 7, k + 1)
    future = np.arange(k + 1, k + 6)
    assert past[0] > 0 and future[-1] < len(t)

    pose = data["block_pose"][grid]
    v = data["block_velocity"][grid]
    tip_v = data["tip_line_velocity"][grid]
    origin = pose[k, :3]
    world_to_anchor = take_rotation(pose[k:k+1, 3:])[0].inv()

    def rotate_vectors(values):
        return world_to_anchor.apply(values.reshape(-1, 3)).reshape(values.shape)

    def anchored_pose(values):
        xyz = rotate_vectors(values[..., :3] - origin)
        q = as_wxyz(world_to_anchor * take_rotation(values[..., 3:]))
        return np.concatenate([xyz, q.reshape(*xyz.shape[:-1], 4)], axis=-1)

    def backward(values, ids):
        return (values[ids] - values[ids - 1]) / interval

    width = data["gripper_open_width"] - 0.038
    opening = data["opening"][grid[past]]
    sample = {
        "object_points": read_xyz_pcd(root / row["geometry_point_cloud"]),
        "object_history": np.column_stack([anchored_pose(pose[past]),
                                           rotate_vectors(v[past]),
                                           rotate_vectors(backward(v, past))]),
        "gripper_history": np.concatenate([
            rotate_vectors(data["tip_endpoints"][grid[past]] - origin).reshape(8, 2, 6),
            anchored_pose(data["gripper_pose"][grid[past]])[..., 3:],
            opening[..., None], (opening / width)[..., None],
            rotate_vectors(tip_v[past]), rotate_vectors(backward(tip_v, past)),
        ], axis=-1),
        "gripper_present": np.ones((8, 2), dtype=bool),
        "gravity": rotate_vectors(data["gravity"]),
        "environment": {
            "kind": row["environment_kind"],
            "points_local": read_xyz_pcd(root / row["environment_geometry_point_cloud"]),
            "pose_history": anchored_pose(data["environment_pose"][grid[past]]),
            "velocity_history": rotate_vectors(data["environment_velocity"][grid[past]]),
            "friction": data["environment_friction"].item(),
        },
        "target": np.column_stack([
            rotate_vectors(pose[future, :3] - origin),
            (world_to_anchor * take_rotation(pose[future, 3:])).as_rotvec(),
            rotate_vectors(v[future] - v[k]),
            rotate_vectors(backward(v, future) - backward(v, np.array([k]))),
        ]),
    }
    print({name: value.shape for name, value in sample.items() if isinstance(value, np.ndarray)})
    print("t =", t[k], "future =", t[future], "environment friction =", sample["environment"]["friction"])
~~~
