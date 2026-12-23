# Soma-coForge · 多机械臂协同装配

[English](README.md) | **中文**　·　[项目汇报](91%20Meetings/12-24-SRT大组会/)　[English PPTX](91%20Meetings/12-24-SRT%E5%A4%A7%E7%BB%84%E4%BC%9A/Multi-Arm-Assembly-EN.pptx) · [中文 PPTX](91%20Meetings/12-24-SRT%E5%A4%A7%E7%BB%84%E4%BC%9A/%E5%A4%9A%E6%9C%BA%E6%A2%B0%E8%87%82%E5%8D%8F%E5%90%8C-%E9%99%88%E7%82%B3%E8%B5%AB.pptx)

清华大学 LEAD 实验室机械臂群体协同小组研究如何让多台低成本移动机械臂从混杂料筐中取出异形零件，协同搬运，并在多个工位并行装配。项目面向造运建一体化场景中的多品种、小批量生产，重点解决零件相互遮挡、来料次序未知和抓取后滑移带来的问题。

我们用**七块索玛积木**验证这些方法。例如，两块互为镜像的积木从上方看可能完全相同。机械臂需要决定是否换个角度观察、把积木送往哪个工位，以及如何在交接时保持积木姿态，给后续零件留出装配空间。

## 从料筐到工位

| 研究方向 | 要解决的问题 | 方法 |
| --- | --- | --- |
| 主动三维感知 | 被遮挡的部分是什么形状？ | 将 RGB 实例掩膜映射到深度图，提取单件点云并初步分类。若多种形状都符合观测，就权衡预期信息增益与移动代价，选择新视角，融合观测估计类别和六自由度位姿。 |
| 抓取与全身控制 | 夹爪到位后，零件还会滑动或转动吗？ | 用两触点间线段的中点、方向和长度描述夹爪。结合支撑、摩擦和碰撞预测零件运动，研究如何用模型预测控制（MPC）协调多个夹爪，并由底盘和机械臂共同跟踪目标。 |
| 动态装配规划 | 当前能取出的零件应送往哪个工位？ | 离线枚举可行装配序列，在线按来料选择下一步。用偏序关系描述遮挡和工序先后约束，研究如何匹配可取零件与工位需求，减少零件等待和机械臂空闲时间。 |

## 实验进展

以下数据来自 12 月 24 日项目汇报，各项指标对应独立实验。

| 实验 | 结果 |
| --- | --- |
| 三维感知 | 借助 AprilTag 采集 7 类积木，每类 60 种摆放姿态，模型投影的平均交并比（IoU）为 0.861。另生成 4,662 条单件及多件合成样本。 |
| 真机误差测量 | 双相机定位精度为 0.18 mm / 0.10°，去畸变后 AprilTag 重投影误差均方根为 0.18 像素。这些测量用于建立指令与实际执行之间的多层感知机（MLP）残差补偿模型。 |
| 接触动力学 | 在 MuJoCo 中用 47 种物块模型采集 4,700 条轨迹，覆盖自由运动、碰撞、单夹爪和双夹爪操作。 |
| 短时运动预测 | PointNet + GRU 根据点云和 20 帧历史预测未来 5 帧。在 147,739 个仿真测试窗口上，位置误差为 1.219 mm，旋转向量误差为 0.01135 rad。 |

![双夹爪交接索玛积木的仿真预测示例](03%20Control%20workspace/armmodel/framework_1/prediction_gifs/05_two_gripper_relay_v1/soma-006-relay-04.gif)

*双夹爪交接仿真。更多示例见[运动预测动画](03%20Control%20workspace/armmodel/framework_1/prediction_gifs/)。*

**当前局限与下一步**　短时预测误差不能直接代表真机装配精度。SourceModel-Residual 模型在长时间递推时出现明显发散。下一步将改进长时预测，训练执行误差补偿模型，并在仿真和真机上联合验证感知、控制与多工位调度。

## 代码与数据入口

| 任务 | 入口 |
| --- | --- |
| 查看积木与观测数据 | [积木类别图](02%20Perception%20workspace/data/piece-map/) · [JetArm RGB-D 样本](02%20Perception%20workspace/data/raw/README.md) · [几何与分类工具](02%20Perception%20workspace/tools/soma/README.md) · [形状补全与主动视角](02%20Perception%20workspace/ljc_research/2026-12-09-形状补全与主动视角/README.md) |
| 标定与求解抓取姿态 | [相机与 AprilTag 工具](03%20Control%20workspace/jetArm_ctl/) · [JetArm 标定与抓取](02%20Perception%20workspace/tools/arm_kinematics/README.md) · [底盘与机械臂联合运动学](03%20Control%20workspace/armmodel/README.md) |
| 训练运动预测模型 | [MuJoCo 仿真](03%20Control%20workspace/armmodel/mujoco_simu/README.md) · [PointNet + GRU 基线](03%20Control%20workspace/armmodel/train/README.md) · [接触建模与惯量辨识](03%20Control%20workspace/armmodel/framework_1/README.md) |
| 规划装配与分工 | [Soma_kitplan](01%20Planning%20workspace/Soma_kitplan/README.md) 将装配序列存入前缀树，按来料选择工位和放置动作。关节轨迹由控制模块负责。[LEADFrame](01%20Planning%20workspace/LEADFrame/) 提供分层多智能体系统建模资料。 |

**运行规划模块前**，请安装 Python 3.10 或更高版本，并准备描述 27 个目标格子的案例 JSON 文件。仓库未附带示例案例或预生成的方案树。上方的规划模块文档介绍了如何设置 `PYTHONPATH` 并运行 `python -m kitplan`。

## 项目资料

- [总体进度表](90%20Overall%20Schedule/Schedule.xlsx) · [会议材料](91%20Meetings/) · [问题与解答](92%20Q&A/)
- [研究灵感](93%20Inspirations/) · [资源共享](94%20Resource%20Sharing/) · [项目文档](98%20Documents/) · [参考文献](99%20References/)

## 项目成员

陈炳赫、黄语佳、李俊铖、田璐铭、杨鸿儒
