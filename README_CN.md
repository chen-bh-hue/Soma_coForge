# Soma-coForge

[English](README.md) | 中文

Soma-coForge 是清华大学 LEAD 实验室机械臂群体协同小组的研究项目。项目面向造运建一体化场景中的复杂装配任务，以七块索玛积木的拼搭为验证平台，研究多台低成本机械臂如何协同完成装配。

在来料顺序未知的情况下，机械臂需要区分互为镜像的积木，为每块到达的积木选择放置位置，并准确完成抓取和放置。我们也在研究如何利用动作条件世界模型支持多机械臂协同决策。

## 从哪里开始

| 任务 | 相关模块与资料 |
| --- | --- |
| 规划装配顺序 | [Soma_kitplan](01%20Planning%20workspace/Soma_kitplan/README.md) 离线枚举装配序列并存入前缀树。每当积木到达，在线规划器就从树中选择下一步放置位置。该模块不生成关节轨迹。 |
| 识别积木 | 使用[几何与分类工具](02%20Perception%20workspace/tools/soma/README.md)枚举七类积木的几何形态，评测 2.5D 分类效果。[JetArm 采集的 RGB-D 样本](02%20Perception%20workspace/data/raw/README.md)目前仅覆盖平放姿态。 |
| 调试 JetArm | [运动学指南](02%20Perception%20workspace/tools/arm_kinematics/README.md)介绍正逆运动学、实机标定和抓取动作序列。[相机工具](03%20Control%20workspace/jetArm_ctl/)提供实时预览和 AprilTag 检测。 |
| 预测积木运动 | 从 [MuJoCo 仿真](03%20Control%20workspace/armmodel/mujoco_simu/README.md)和 [PointNet + GRU 基线模型](03%20Control%20workspace/armmodel/train/README.md)入手。基线模型根据点云和过去 20 帧的状态预测未来 5 帧的运动。[framework_1](03%20Control%20workspace/armmodel/framework_1/README.md) 包含接触建模和惯量辨识实验。 |

**运行规划模块前**，请安装 Python 3.10 或更高版本，并准备描述 27 个目标格子的案例 JSON 文件。仓库未附带示例案例或预生成的方案树。上方的规划模块文档介绍了如何设置 `PYTHONPATH` 并运行 `python -m kitplan`。

## 项目资料

- [总体进度表](90%20Overall%20Schedule/Schedule.xlsx) · [会议材料](91%20Meetings/) · [问题与解答](92%20Q&A/)
- [研究灵感](93%20Inspirations/) · [资源共享](94%20Resource%20Sharing/) · [项目文档](98%20Documents/) · [参考文献](99%20References/)

## 项目成员

陈炳赫、黄语佳、李俊铖、田璐铭、杨鸿儒
