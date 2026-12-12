# 文献叠 · 抓取与视觉（21 篇 · 2026-11-20）

> 本文件 = PDF 清单与重下命令。对应综述（同目录）：[文献调研-抓取与视觉-2026-11-20.md](文献调研-抓取与视觉-2026-11-20.md)；教学覆盖：[教学进度-抓取与视觉.md](教学进度-抓取与视觉.md)。
> **本目录的 PDF 不入 git**（`.gitignore` 有 `*.pdf`）——换机器需按下方命令重下。
> 命名：`<块><序号>_<arXiv编号>[_official].pdf`。带 `_official` = 正式发表版（会议/期刊排版）；不带 = arXiv 副本。
> 2026-11-25 起本叠独立成目录（原先平铺在 `../` 下）；总索引见 [../README.md](../README.md)。

## 版本情况

- **8 篇正式版**：A06（CoRL 2020 / PMLR）、A11（RSS 2017）、B05 / B06（CVPR 2019）、B07（CoRL 2022 / PMLR）、B08 / B09（CVPR 2024）、B02（IEEE IROS 2024，你校内下载）。
- **其余为 arXiv 副本**：出版方 PDF 在付费墙后（IEEE Xplore 对本机返回 418、Springer/SAGE 无订阅），OpenAlex 也查不到公开的出版方 PDF。
- B02 同时有 `B02_2410.09293_official_ieee.pdf` 与 `B02_2410.09293_arxiv.pdf` 两份，可自己对照排版/数字差异。
- A03（ICCV 2019）的 CVF 公开链接失效（404），暂用 arXiv 版。

## 清单

| 编号 | 题名（简） | 年 | 文件 | 页 | 在调研里干什么 |
|---|---|---|---|---|---|
| A01 | Automatic Grasp Pose Generation for Parallel Jaw Grippers | 2021 | `A01_2104.11660.pdf` | 14 | **A1/A2 骨架**：撒点→两点候选→行程/朝向/摩擦/碰撞四判据→聚类 |
| A02 | Grasp Pose Detection in Point Clouds | 2017 | `A02_1706.09911.pdf` | 17 | 对照：学习式检测（含经典 93% 口径） |
| A03 | 6-DOF GraspNet | 2019 | `A03_1905.10520.pdf` | 11 | 对照：VAE 采样 + 评估器精修 |
| A04 | Contact-GraspNet | 2021 | `A04_2103.14127.pdf` | 7 | 对照：接触点表示、4-DoF 降维 |
| A05 | AnyGrasp | 2022 | `A05_2212.08333.pdf` | 16 | 对照：稠密候选的算力上限 |
| A06 | Volumetric Grasping Network (VGN) | 2021 | `A06_2101.01132_official.pdf` | 10 | 对照：**隐式碰撞**（我们 A2 不走的路线） |
| A07 | Collision-Aware Target-Driven Grasping (CARP) | 2021 | `A07_2104.00776.pdf` | 7 | 碰撞代价作独立评分项 |
| A08 | Constrained Generative Sampling (VCGS) | 2023 | `A08_2302.10745.pdf` | 7 | 约束采样，类比「只能顶面进入」 |
| A09 | PONG（⏳ 仅预印本） | 2023 | `A09_2309.16930.pdf` | 10 | 力闭合概率（A3 的鲁棒性项） |
| A10 | Hybrid Physical Metric (FGC) | 2022 | `A10_2206.11141.pdf` | 7 | **A3 评分卡定义**：力闭合+平坦度+重心+碰撞 |
| A11 | Dex-Net 2.0 | 2017 | `A11_1703.09312_official.pdf` | 10 | 解析抓取质量指标（GQ-CNN 可跳过） |
| B01 | Hand-Eye Calibration (Horaud & Dornaika) | 1995 | `B01_2311.12655.pdf` | 13 | **B2 理论基线**：AX=XB 两形式与稳定性对比 |
| B02 | EasyHeC++ | 2024 | `B02_2410.09293_official_ieee.pdf` | 8 | B2 对照 + **棋盘格口径**（4×5 / 5cm / 10 位姿） |
| B03 | RegHEC（⏳ 仅预印本） | 2023 | `B03_2304.14092.pdf` | 17 | B2 退路：不用棋盘格的点云配准 |
| B04 | Textureless Objects 6D Pose (Multi-View) | 2022 | `B04_2210.11554.pdf` | 8 | **B1 唯一对症**：无纹理、多视角 |
| B05 | DenseFusion | 2019 | `B05_1901.04780_official.pdf` | 10 | 对照：RGB-D 融合（要训练） |
| B06 | PVNet | 2018 | `B06_1812.11788_official.pdf` | 10 | 对照：关键点投票 + PnP |
| B07 | MegaPose | 2022 | `B07_2212.06870_official.pdf` | 11 | 零样本基线（CAD+GPU） |
| B08 | SAM-6D | 2023 | `B08_2311.15707_official.pdf` | 11 | 零样本基线（CAD+GPU） |
| B09 | FoundationPose | 2023 | `B09_2312.08344_official.pdf` | 12 | **上 GPU 后的首选基线** |
| B10 | BOP Benchmark | 2018 | `B10_1808.08319.pdf` | 16 | **B3 误差口径**：ADD/ADD-S、位姿歧义 |

合计 21 篇 / 22 个文件 / 约 155 MB。

## 只读 5 篇的话

1. **A01**（2104.11660）—— T06 可以直接照着做的完整离线流程。
2. **A10**（2206.11141）—— 评分卡的四项怎么定义。
3. **B02**（EasyHeC++）—— 手眼标定的对手基线，顺便抄它的棋盘格参数。
4. **B01**（Horaud）—— 手眼为什么该用 `calibrateHandEye`，以及三种解的稳定性差异。
5. **B04**（2210.11554）—— 无纹理 + 小物体这个难点的唯一正解方向。

## 重下命令（换机器/误删）

```bash
# 单篇（arXiv 副本）
curl -L -o A01_2104.11660.pdf https://arxiv.org/pdf/2104.11660
# 正式版（公开的 8 篇）
curl -L -o A06_2101.01132_official.pdf https://proceedings.mlr.press/v155/breyer21a/breyer21a.pdf
curl -L -o B07_2212.06870_official.pdf https://proceedings.mlr.press/v205/labbe23a/labbe23a.pdf
curl -L -o A11_1703.09312_official.pdf http://www.roboticsproceedings.org/rss13/p58.pdf
# CVPR 2019/2024 走 openaccess.thecvf.com（见调研文件 §6.1 记录）
```
