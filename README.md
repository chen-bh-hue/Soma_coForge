# Soma-coForge · Multi-Arm Assembly

**English** | [中文](README_CN.md)　·　[Project briefing](91%20Meetings/12-24-SRT大组会/)　[English PPTX](91%20Meetings/12-24-SRT%E5%A4%A7%E7%BB%84%E4%BC%9A/Multi-Arm-Assembly-EN.pptx) · [中文 PPTX](91%20Meetings/12-24-SRT%E5%A4%A7%E7%BB%84%E4%BC%9A/%E5%A4%9A%E6%9C%BA%E6%A2%B0%E8%87%82%E5%8D%8F%E5%90%8C-%E9%99%88%E7%82%B3%E8%B5%AB.pptx)

At Tsinghua University’s LEAD Lab, the Robotic Arm Swarm Collaboration Group studies how low-cost mobile manipulators can pick irregular parts from a mixed bin, transport them together and assemble them at several stations in parallel. Our goal is to integrate manufacturing, transport and construction in high-mix, low-volume settings where parts obscure one another, arrive in an unknown order and can slip after grasping.

We use the **seven Soma Cube pieces** as a testbed. Two mirror-image pieces can look identical from above. The robots must decide whether to take another look, which station can use the piece and how to keep it aligned during a handoff while leaving room for later placements.

## From bin to workstation

| Research area | Question | Approach |
| --- | --- | --- |
| Active 3D perception | What shape is hidden from view? | Project RGB instance masks onto the depth map to isolate and classify each point cloud. When several shapes fit the observation, weigh expected information gain against motion cost and combine views to estimate the part class and 6D pose. |
| Grasping and whole-body control | Will the part slip or rotate after the gripper reaches its target? | Represent the segment between the fingertips by its midpoint, direction and length. Model support, friction and collisions to predict part motion. We are studying how model predictive control (MPC) can coordinate grippers while each base and arm tracks its target. |
| Adaptive assembly planning | Which station can use an accessible part now? | Enumerate feasible sequences offline and select the next placement as parts arrive. We model bin occlusions and assembly dependencies as partial orders to study how matching accessible parts to stations can reduce waiting and arm idle time. |

## Experimental progress

The December 24 project briefing reports the following results from separate experiments.

| Experiment | Result |
| --- | --- |
| 3D perception | AprilTag-assisted capture covered 60 poses for each of seven piece classes. Mean projection intersection over union (IoU) was 0.861. We also generated 4,662 synthetic samples with one or more pieces. |
| Hardware measurements | Dual-camera localization accuracy was 0.18 mm / 0.10°. The RMS AprilTag reprojection error after distortion correction was 0.18 pixels. We plan to train a multilayer perceptron (MLP) on these measurements to correct differences between commanded and executed motion. |
| Contact dynamics | We collected 4,700 MuJoCo trajectories across 47 object models, covering free motion, collisions and manipulation with one or two grippers. |
| Short-term motion prediction | PointNet + GRU uses point clouds and 20 frames of history to predict the next five frames. Across 147,739 simulated test windows, position error was 1.219 mm and rotation-vector error was 0.01135 rad. |

![Simulated motion prediction for a two-gripper Soma piece handoff](03%20Control%20workspace/armmodel/framework_1/prediction_gifs/05_two_gripper_relay_v1/soma-006-relay-04.gif)

*Simulated handoff between two grippers. Browse more [motion prediction examples](03%20Control%20workspace/armmodel/framework_1/prediction_gifs/).*

**Limitations and next steps**　Short-term prediction error does not measure physical assembly accuracy. The SourceModel-Residual model diverged during long rollouts. We plan to improve long-term predictions, train an execution-error compensation model and test perception, control and multi-station scheduling together in simulation and on hardware.

## Code and data

| Task | Starting points |
| --- | --- |
| Explore pieces and observations | [Piece labels](02%20Perception%20workspace/data/piece-map/) · [JetArm RGB-D samples](02%20Perception%20workspace/data/raw/README.md) · [Geometry and classification](02%20Perception%20workspace/tools/soma/README.md) · [Shape completion and active viewpoints](02%20Perception%20workspace/ljc_research/2026-12-09-形状补全与主动视角/README.md) |
| Calibrate cameras and solve grasp poses | [Camera and AprilTag tools](03%20Control%20workspace/jetArm_ctl/) · [JetArm calibration and grasping](02%20Perception%20workspace/tools/arm_kinematics/README.md) · [Base and arm kinematics](03%20Control%20workspace/armmodel/README.md) |
| Train motion predictors | [MuJoCo simulation](03%20Control%20workspace/armmodel/mujoco_simu/README.md) · [PointNet + GRU baseline](03%20Control%20workspace/armmodel/train/README.md) · [Contact modeling and inertia estimation](03%20Control%20workspace/armmodel/framework_1/README.md) |
| Plan assembly and allocate work | [Soma_kitplan](01%20Planning%20workspace/Soma_kitplan/README.md) stores sequences in a prefix tree and selects a station and placement for each incoming piece. The control module handles joint trajectories. [LEADFrame](01%20Planning%20workspace/LEADFrame/) covers hierarchical multi-agent modeling. |

**Before running the planner**, install Python 3.10 or later and prepare a case JSON file describing the 27 target cells. The repository does not include example cases or precomputed plan trees. The planning guide above explains how to set `PYTHONPATH` and run `python -m kitplan`.

## Project resources

- [Schedule](90%20Overall%20Schedule/Schedule.xlsx) · [Meeting materials](91%20Meetings/) · [Q&A](92%20Q&A/)
- [Ideas](93%20Inspirations/) · [Shared resources](94%20Resource%20Sharing/) · [Project documents](98%20Documents/) · [References](99%20References/)

## Team

Chen Binghe, Huang Yujia, Li Juncheng, Tian Luming, Yang Hongru
