# 文献叠 · 小样本 RGB-D 分类与位姿评测（19 篇 · 2026-11-25）

> 本文件 = PDF 清单与重下命令。教学：[备课卡-课1-评测协议.md](备课卡-课1-评测协议.md) · [备课卡-课2-学习选型.md](备课卡-课2-学习选型.md)（总卡）· [备课卡-课2-0-训练与推理基础.md](备课卡-课2-0-训练与推理基础.md) · [备课卡-课2a-数据口径.md](备课卡-课2a-数据口径.md) · [备课卡-课2b-特征与骨干.md](备课卡-课2b-特征与骨干.md) · [备课卡-课2c-多实例.md](备课卡-课2c-多实例.md) · [备课卡-课2d-输出与联合训练.md](备课卡-课2d-输出与联合训练.md) · [教学进度](教学进度-6.1-学习选型.md)。对应综述（同目录）：[文献调研-小样本RGB-D分类与位姿评测-2026-11-25.md](文献调研-小样本RGB-D分类与位姿评测-2026-11-25.md)。
> **不入 git**（`.gitignore` 的 `*.pdf`）；换机器按本文末尾命令重下。
> 命名：`<组><序号>_<arXiv编号>_<短名>[_official].pdf`；组 = `P`（α 评测协议）/ `L`（λ 学习选型）/ `G`（γ 手性）。

## 版本情况

- **正式版 14 份**：P03（CVPRW 2024 / CVF）、P05（ACCV 2012 / Springer 抽页）、**P07（ECCVW 2016 / 作者存档）**、P06（RSS 2018）、L01 / L03（TMLR camera-ready）、L04（CVPR 2019）、L05（ICCVW 2023 / CVF）、L06（CVPR 2024）、**L08（ICCV 2017 / CVF）**、G01（ICCV 2025 / CVF）、G02（CVPR 2024 / CVF）、G03（ICLR 2025 排版）、G04（3DV 2026 排版）。
- **arXiv 副本 5 份**：P01（ECCV 2018，Springer 付费）、P02（ECCVW 2020，Springer 付费）、P04（BOP 2024 报告，尚无正式版）、L02（PVP，仅预印本 ⏳）、L07（T-LESS，WACV 2017，IEEE 付费）。
- **P05 的来历**：Springer 只提供整本 LNCS 7724 论文集（860 页），已抽印刷页 **548–562** 存成单篇（15 页）。
- **P07 / L08 是引文回溯补入的**（2026-11-26）：P07 是 VSD/MSSD/MSPD 的定义源头，L08 是多实例（Mask R-CNN）的直接候选；两者都是「奠基 + 强相关」，见综述 §5.6。

## 清单

| 编号 | 题名（简） | 年 | 文件 | 页 | 在调研里干什么 |
|---|---|---|---:|---|
| P01 | BOP: Benchmark for 6D Object Pose Estimation | 2018 | `P01_1808.08319_BOP2018.pdf` | 16 | 三个误差函数与统一格式的定义溯源 |
| P02 | BOP Challenge 2020 | 2020 | `P02_2009.07378_BOP2020.pdf` | 18 | **主口径**：AR 网格、≥10% 可见门、对称集识别 |
| P03 | BOP Challenge 2023 | 2024 | `P03_2403.09799_BOP2023_official.pdf` | 10 | 2D AP、unseen 任务、多实例聚合 |
| P04 | BOP Challenge 2024 | 2025 | `P04_2504.02812_BOP2024.pdf` | 10 | 6D detection AP（只 MSSD/MSPD） |
| P05 | Model Based Training … Texture-Less 3D Objects | 2012 | `P05_ACCV2012_Hinterstoisser.pdf` | 15 | ADD 式(1) 与最近邻变体式(2) 的原文出处 |
| P06 | PoseCNN（ADD-S 之名） | 2018 | `P06_1711.00199_PoseCNN_official.pdf` | 10 | 对称物体的最近邻误差 |
| P07 | On Evaluation of 6D Object Pose Estimation | 2016 | `P07_ECCVW2016_Hodan_evaluation.pdf` | 14 | **VSD / MSSD / MSPD 的原始定义** |
| L01 | DINOv2 | 2024 | `L01_2304.07193_DINOv2.pdf` | 32 | 冻结 vs 微调（86.5 → 88.5） |
| L02 | PVP（⏳ 预印本） | 2023 | `L02_2304.13639_PVP.pdf` | 11 | 少样本参数高效微调（16-shot 82.55 / 79.78 / 81.73） |
| L03 | How to train your ViT? | 2022 | `L03_2106.10270_ViT.pdf` | 16 | 小数据必须迁移；Pet37 ≈3000 图 |
| L04 | DenseFusion | 2019 | `L04_1901.04780_DenseFusion_official.pdf` | 10 | RGB-D 双塔逐像素融合（ADD 86.2 / 94.3） |
| L05 | CNOS | 2023 | `L05_2307.11067_CNOS_official.pdf` | 7 | 零训练分割 + 模板匹配；cls token 不认姿态 |
| L06 | SAM-6D | 2024 | `L06_2311.15707_SAM6D_official.pdf` | 11 | 分割 + 逐实例配准（4.37 s/帧） |
| L07 | T-LESS | 2017 | `L07_1701.05498_TLESS.pdf` | 9 | 无纹理工业件的协议参照 |
| L08 | Mask R-CNN | 2017 | `L08_1703.06870_MaskRCNN_official.pdf` | 9 | 实例分割基石；L4 多实例的直接候选 |
| G01 | χ: Chirality Disentanglement | 2025 | `G01_2508.05505_chi.pdf` | 11 | **不引入**：逐顶点标量、符号不可校准 |
| G02 | Diff3F | 2024 | `G02_2311.17024_Diff3F_official.pdf` | 11 | χ 的特征基座；对镜像无感 |
| G03 | E(3)-equivariant models cannot learn chirality | 2025 | `G03_2402.15864_E3chirality.pdf` | 35 | 理论边界（旋转不变 ⇒ 丢手性） |
| G04 | Symmetry Informative/Agnostic Feature Disentanglement | 2026 | `G04_2601.14804_3DV2026.pdf` | 15 | χ 的后继（同限制） |

合计 **19 篇 / 19 个文件 / ≈139 MB**。与上一叠重叠 3 篇（BOP 2018 / DenseFusion / SAM-6D），各存一份、不共用。

## 只读 6 篇的话

1. **P07**（Hodaň 2016）—— VSD/MSSD/MSPD 的原始定义，课 1 的地基。
2. **P02**（BOP 2020）—— AR 网格、10% 门、对称集识别，工程口径。
3. **P04**（BOP 2024）—— 我们的多实例场景最贴 6D detection，看它为什么不带 VSD。
4. **L03**（ViT）—— 为什么 20 帧/类不能从零训。
5. **L08**（Mask R-CNN）—— 多实例方案（L4）的直接候选。
6. **G01**（χ）—— 手性特征学习的现状与它解决不了的问题。

## 补录记录

- 2026-11-25：P05 由用户经校内 Springer 下载（整本 LNCS 7724 抽页，印刷页 548–562）。
- 2026-11-26：引文回溯补入 **P07**（作者存档：`cmp.felk.cvut.cz/~hodanto2/data/hodan2016evaluation.pdf`，DOI `10.1007/978-3-319-49409-8_52`）与 **L08**（CVF 正式版，arXiv 1703.06870）。

## 重下命令（换机器 / 误删）

```bash
# arXiv 副本（P01 P02 P04 L01–L03 L07 G03 G04）
for id in 1808.08319 2009.07378 2504.02812 2304.07193 2304.13639 \
          2106.10270 1701.05498 2402.15864 2601.14804; do
  curl -L -o "arxiv_$id.pdf" "https://arxiv.org/pdf/$id"; sleep 3
done
# 正式版（公开链接）
curl -L -o P03_2403.09799_BOP2023_official.pdf \
  "https://openaccess.thecvf.com/content/CVPR2024W/CV4MR/papers/Hodan_BOP_Challenge_2023_on_Detection_Segmentation_and_Pose_Estimation_of_CVPRW_2024_paper.pdf"
curl -L -o P06_1711.00199_PoseCNN_official.pdf "http://www.roboticsproceedings.org/rss14/p19.pdf"
curl -L -o P07_ECCVW2016_Hodan_evaluation.pdf \
  "http://cmp.felk.cvut.cz/~hodanto2/data/hodan2016evaluation.pdf"
curl -L -o L05_2307.11067_CNOS_official.pdf \
  "https://openaccess.thecvf.com/content/ICCV2023W/R6D/papers/Nguyen_CNOS_A_Strong_Baseline_for_CAD-Based_Novel_Object_Segmentation_ICCVW_2023_paper.pdf"
curl -L -o L08_1703.06870_MaskRCNN_official.pdf \
  "https://openaccess.thecvf.com/content_ICCV_2017/papers/He_Mask_R-CNN_ICCV_2017_paper.pdf"
curl -L -o G02_2311.17024_Diff3F_official.pdf \
  "https://openaccess.thecvf.com/content/CVPR2024/papers/Dutt_Diffusion_3D_Features_Diff3F_Decorating_Untextured_Shapes_with_Distilled_Semantic_CVPR_2024_paper.pdf"
curl -L -o G01_2508.05505_chi.pdf \
  "https://openaccess.thecvf.com/content/ICCV2025/papers/Wang_kh_Symmetry_Understanding_of_3D_Shapes_via_Chirality_Disentanglement_ICCV_2025_paper.pdf"
# L04 / L06 从上一叠复制正式版
cp "../抓取与视觉-2026-11-20/B05_1901.04780_official.pdf" L04_1901.04780_DenseFusion_official.pdf
cp "../抓取与视觉-2026-11-20/B08_2311.15707_SAM6D_official.pdf" L06_2311.15707_SAM6D_official.pdf
```
