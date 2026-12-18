# Soma-coForge

English | [中文](README_CN.md)

Soma-coForge is a research project by the Robotic Arm Swarm Collaboration Group at LEAD Lab, Tsinghua University. We use the seven pieces of the Soma Cube to study how low-cost robotic arms can work together on complex assembly tasks that span fabrication, transportation, and construction.

The arms must distinguish mirror-image pieces, choose where to place each piece as it arrives, and grasp and place it accurately. The arrival order is unknown in advance. We also study how action-conditioned world models can help multiple arms coordinate their decisions.

## Where to start

| Task | Resources |
| --- | --- |
| Plan an assembly | [Soma_kitplan](01%20Planning%20workspace/Soma_kitplan/README.md) enumerates assembly sequences offline and stores them in a prefix tree. As pieces arrive, the online planner selects the next placement. Joint trajectories are outside its scope. |
| Identify a piece | Use the [geometry and classification tools](02%20Perception%20workspace/tools/soma/README.md) to explore the seven piece types and evaluate 2.5D classification. The [JetArm RGB-D samples](02%20Perception%20workspace/data/raw/README.md) cover pieces lying flat. |
| Work with JetArm | The [kinematics guide](02%20Perception%20workspace/tools/arm_kinematics/README.md) covers forward and inverse kinematics, calibration, and grasp sequences. The [camera tools](03%20Control%20workspace/jetArm_ctl/) include live preview and AprilTag detection. |
| Predict piece motion | Start with the [MuJoCo simulation](03%20Control%20workspace/armmodel/mujoco_simu/README.md) and the [PointNet + GRU baseline](03%20Control%20workspace/armmodel/train/README.md). The baseline uses point clouds and 20 frames of state history to predict the next five frames. See [framework_1](03%20Control%20workspace/armmodel/framework_1/README.md) for contact modeling and inertia estimation experiments. |

**Before running the planner**, install Python 3.10 or later and prepare a case JSON file describing the 27 target cells. The repository does not include example cases or precomputed plan trees. The planning guide above explains how to set `PYTHONPATH` and run `python -m kitplan`.

## Project resources

- [Schedule](90%20Overall%20Schedule/Schedule.xlsx) · [Meeting materials](91%20Meetings/) · [Q&A](92%20Q&A/)
- [Ideas](93%20Inspirations/) · [Shared resources](94%20Resource%20Sharing/) · [Project documents](98%20Documents/) · [References](99%20References/)

## Team

Chen Binghe, Huang Yujia, Li Juncheng, Tian Luming, Yang Hongru
