"""Initial masked PointNet/GRU baseline for 5-step rigid-body prediction."""

import torch
from torch import nn

'INPUT'
'物体特征'
# object_points: [8192, 3]，目标物块点云，单位米。
# [[0.0074, -0.0239, 0.0111], ...]
'物体特征 下面的20代表20帧'
# object_history: [20, 19]，当前锚点坐标系下的位姿 7（XYZ + WXYZ）、线角速度 6、线角加速度 6。
# 20 * [0.0000, 0.0000, 0.0000, 1.0000, 0.0000, 0.0000, 0.0000,|| -0.5422, -0.0520, 4.2290, -0.0108, 1.1360, 0.0050,|| 2.4872, -0.0269, 9.2625, 0.0006, 0.0000, -0.0034]
# gripper_history: [20, 2, 24]，两个夹爪槽。每槽是指尖端点 6、基座 WXYZ 4、开度 1、相对开度 1、指尖连线线角速度 6、线角加速度 6。
# 20 * [[-0.0456, 0.0452, -0.0177,|| -0.0457, -0.0444, -0.0179,|| 0.1262, -0.0002, -0.9920, -0.0015,|| 0.0896,|| 1.8739,|| -0.8588, -0.0531, 4.3888, 0.0000, 0.0001, 0.0000,|| 2.4564, -0.0298, 9.4974, -0.0002, -0.0026, 0.0000], ...]
# gripper_present: [20, 2]，对应槽位是否有夹爪。
# 20 * [True, True]
'环境特征'
# environment_points: [8192, 3]，环境物块局部坐标。没有点云时填零。
# [0.0342, 0.0124, 0.0147]
# environment_point_mask: 标量，是否有环境点云。
# True
'环境特征 下面的20代表20帧'
# environment_history: [20, 13]，锚点坐标系下的环境位姿 7、线角速度 6。
# [-0.0869, -0.0012, 0.0027, 0.1262, -0.0002, -0.9920, -0.0015, 0.9866, 0.0056, 4.3118, 0.0000, 0.0000, 0.0000]
# environment_present: [20]，该帧是否有环境。
# True
# environment_type: 标量整数。0 无、1 地面、2 墙面、3 固定物块、4 自由物块。
# 4
# environment_half_size_m: [3]，墙的半长、半宽、半高，单位米。
# [0.0000, 0.0000, 0.0000]
# environment_physics: [5]，环境摩擦、质量（kg）和三个主惯量。没有动力学时质量与惯量为零。
# [0.2000, 0.1272, 9.039e-05, 7.544e-05, 1.139e-04]
# environment_dynamic: 标量，环境物块是否自由运动。
# True
# gravity: [3]，锚点坐标系下的重力，单位 m/s²。
# [2.4566, -0.0298, 9.4974]

MODEL_INPUTS = (
    "object_points", "object_history", "gripper_history", "gripper_present",
    "environment_points", "environment_point_mask", "environment_history",
    "environment_present", "environment_type", "environment_half_size_m",
    "environment_physics", "environment_dynamic", "gravity",
)


class DynamicsModel(nn.Module):
    """Return five normalized, 18-component increments in the current object frame."""

    def __init__(self, hidden_dim=128, point_dim=96):
        super().__init__()
        self.points = nn.Sequential(nn.Linear(3, 48), nn.ReLU(), nn.Linear(48, point_dim), nn.ReLU())
        self.environment_type = nn.Embedding(5, 8)
        self.history = nn.GRU(19 + 2 * 24 + 2 + 13 + 1, hidden_dim, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + 2 * point_dim + 8 + 14, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 5 * 18),
        )
        twist = [3.] * 3 + [10.] * 3
        acceleration = [50.] * 3 + [100.] * 3
        self.register_buffer("object_scale", torch.tensor([.1]*3 + [1.]*4 + twist + acceleration))
        self.register_buffer("gripper_scale", torch.tensor([.1]*6 + [1.]*4 + [.1,1.] + twist + acceleration))
        self.register_buffer("environment_scale", torch.tensor([.2]*3 + [1.]*4 + twist))
        self.register_buffer("physics_scale", torch.tensor([1., .2, .001, .001, .001]))

    def forward(self, inputs):
        gripper_mask = inputs["gripper_present"].unsqueeze(-1)
        env_mask = inputs["environment_present"].unsqueeze(-1)
        grippers = (inputs["gripper_history"] / self.gripper_scale).masked_fill(~gripper_mask, 0.)
        environment = (inputs["environment_history"] / self.environment_scale).masked_fill(~env_mask, 0.)
        frames = torch.cat([
            inputs["object_history"] / self.object_scale, grippers.flatten(2),
            gripper_mask.squeeze(-1), environment, env_mask,
        ], dim=-1).clamp(-20.,20.)
        _, hidden = self.history(frames)

        target_geometry = self.points(inputs["object_points"] * 10.).amax(dim=1)
        point_mask = inputs["environment_point_mask"].unsqueeze(-1)
        env_points = inputs["environment_points"].masked_fill(~point_mask.unsqueeze(-1), 0.)
        env_geometry = self.points(env_points * 10.).amax(dim=1).masked_fill(~point_mask, 0.)
        has_environment = env_mask[:, -1]
        context = torch.cat([
            inputs["environment_half_size_m"] * 10.,
            inputs["environment_physics"] / self.physics_scale,
            inputs["environment_dynamic"].unsqueeze(-1), has_environment, point_mask,
        ], dim=-1).masked_fill(~has_environment, 0.)
        env_type = inputs["environment_type"].masked_fill(~has_environment.squeeze(-1), 0)
        features = torch.cat([
            hidden[-1], target_geometry, env_geometry, self.environment_type(env_type),
            context, inputs["gravity"] / 9.81,
        ], dim=-1)
        return self.head(features).reshape(-1, 5, 18)

# 输出 [5, 18]，不含 batch。五个时距依次是 +5、+10、+15、+20、+25 ms。
# forward 返回的是除以 target_scale 之后的标准化增量。乘回该尺度才是物理量：
# 位移 3（m）、相对旋转向量 3（rad）、线速度增量 3（m/s）、角速度增量 3（rad/s）、线加速度增量 3（m/s²）、角加速度增量 3（rad/s²）。
# 与上面同一窗口的物理标签：
# [-0.0027, -0.0003, 0.0213, -0.0001, 0.0057, 0.0000, 0.0124, -0.0001, 0.0463, 0.0000, 0.0000, 0.0000, -0.0003, 0.0000, -0.0054, 0.0000, 0.0000, 0.0000]
# [-0.0053, -0.0005, 0.0428, -0.0001, 0.0114, 0.0000, 0.0249, -0.0003, 0.0925, 0.0000, 0.0000, 0.0000, -0.0007, 0.0001, -0.0110, 0.0000, 0.0000, 0.0000]
# [-0.0078, -0.0008, 0.0645, -0.0002, 0.0170, 0.0001, 0.0373, -0.0004, 0.1388, 0.0000, 0.0000, -0.0001, -0.0010, 0.0001, -0.0166, -0.0001, 0.0000, 0.0000]
# [-0.0103, -0.0010, 0.0865, -0.0002, 0.0227, 0.0001, 0.0497, -0.0005, 0.1850, 0.0000, 0.0000, -0.0001, -0.0014, 0.0002, -0.0223, -0.0001, 0.0000, 0.0000]
# [-0.0103, -0.0013, 0.1086, -0.0003, 0.1663, -0.0027, 0.6281, 0.0126, 0.2182, -0.0028, 32.2673, -0.6022, 113.1812, 2.6453, -2.6105, -0.5677, 6453.4512, -120.4133] 