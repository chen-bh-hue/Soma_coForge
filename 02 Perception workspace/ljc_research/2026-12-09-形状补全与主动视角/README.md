# 形状补全与主动视角 · PDF 清单（2026-12-09）

> 用途：第三轮文献调研（A1 形状补全 / A2 主动视角 / C1 点云预训练）的 PDF 叠。综述与 A1 备课卡同目录。
> 读者：开课前 agent、用户。更新时机：增删 PDF 时。
> 全部 PDF 被 `.gitignore` 的 `*.pdf` 排除，换机器按下方命令重下。

## 本叠文档

| 文件 | 内容 |
|---|---|
| [文献调研-形状补全与主动视角-2026-12-09.md](文献调研-形状补全与主动视角-2026-12-09.md) | 综述：结论 / 判定表 / 谱系 / 讲稿提纲 / 复核记录 |
| [备课卡-A1-形状补全与多假设.md](备课卡-A1-形状补全与多假设.md) | A1 开课用的一页卡（2026-12-11 已用过） |
| [备课卡-A2-主动视角.md](备课卡-A2-主动视角.md) | A2 开课用的一页卡（2026-12-11） |
| [教学进度-形状补全与主动视角.md](教学进度-形状补全与主动视角.md) | 课次台账：A1 已结、A2 未开 |
| [原理-形状补全与主动视角](../../reference/原理/原理-形状补全与主动视角.md) | A1 结课原理档（原理 / 落点 / 核心函数地图） |
| `README.md`（本文件） | PDF 清单与重下命令 |

## 清单（14 篇，133.5 MB）

| 编号 | 文件 | 题名 | 发表 | 标识 |
|---|---|---|---|---|
| A1_01 | `A1_01_1808.00671_PCN.pdf` | PCN: Point Completion Network | 3DV 2018 | arXiv 1808.00671 |
| A1_02 | `A1_02_2106.16237_IMLE_multimodal.pdf` | Multimodal Shape Completion via IMLE | CVPRW 2022 | arXiv 2106.16237 |
| A1_03 | `A1_03_ShapeFormer_CVPR2022.pdf` | ShapeFormer: Transformer-based Shape Completion via Sparse Representation | CVPR 2022 | arXiv 2201.10326 |
| A1_04 | `A1_04_PVD_ICCV2021.pdf` | 3D Shape Generation and Completion through Point-Voxel Diffusion | ICCV 2021 | arXiv 2104.03670 |
| A1_05 | `A1_05_DeCo_CVPR2021.pdf` | Denoise and Contrast for Category Agnostic Shape Completion | CVPR 2021 | arXiv 2103.16671 |
| A1_06 | `A1_06_VAPCNet.pdf` | VAPCNet: Viewpoint-Aware 3D Point Cloud Completion | ICCV 2023 | CVF（无 arXiv） |
| A1_07 | `A1_07_GeomAlign.pdf` | Geometric Alignment and Prior Modulation for View-Guided Point Cloud Completion on Unseen Categories | ICCV 2025 | CVF（无 arXiv） |
| A1_08 | `A1_08_Text2ImgDiff.pdf` | Point-Cloud Completion with Pretrained Text-to-image Diffusion Models | ⏳ 待核 | arXiv 2306.10533 |
| A2_01 | `A2_01_1406.5670_3DShapeNets.pdf` | 3D ShapeNets: A Deep Representation for Volumetric Shapes | CVPR 2015 | arXiv 1406.5670 |
| A2_02 | `A2_02_PredictiveVisuoTactile_TRO2025.pdf` | Predictive Visuo-Tactile Interactive Perception Framework for Object Properties Inference | IEEE T-RO 2025 | IEEE 10847911 |
| C1_01 | `C1_01_2203.06604_PointMAE.pdf` | Masked Autoencoders for Point Cloud Self-supervised Learning | ECCV 2022（⏳ 待核 comment） | arXiv 2203.06604 |
| C1_02 | `C1_02_2111.14819_PointBERT.pdf` | Point-BERT: Pre-training 3D Point Cloud Transformers with Masked Point Modeling | CVPR 2022 | arXiv 2111.14819 |
| C1_03 | `C1_03_2212.05171_ULIP.pdf` | ULIP: Learning a Unified Representation of Language, Images, and Point Clouds for 3D Understanding | CVPR 2023 | arXiv 2212.05171 |
| C1_04 | `C1_04_JEPA_LeCun2022.pdf` | A Path Towards Autonomous Machine Intelligence | 预印本 2022（非同行评议） | LeCun, v0.9.2 |

## 来源

- **A1_03–A1_08、A2_02、C1_04**：公共仓库 `Soma_coForge` 的 `02 Perception workspace/Latex_Article/References/`，逐个下载后按组重命名（原文件名见 git 历史/仓库）。
- **A1_01、A1_02、A2_01、C1_01–C1_03**：arXiv 直接下载。

## 重下命令

```bash
cd docs/research/形状补全与主动视角-2026-12-09
# arXiv
curl -L -o A1_01_1808.00671_PCN.pdf https://arxiv.org/pdf/1808.00671
curl -L -o A1_02_2106.16237_IMLE_multimodal.pdf https://arxiv.org/pdf/2106.16237
curl -L -o A2_01_1406.5670_3DShapeNets.pdf https://arxiv.org/pdf/1406.5670
curl -L -o C1_01_2203.06604_PointMAE.pdf https://arxiv.org/pdf/2203.06604
curl -L -o C1_02_2111.14819_PointBERT.pdf https://arxiv.org/pdf/2111.14819
curl -L -o C1_03_2212.05171_ULIP.pdf https://arxiv.org/pdf/2212.05171
# 公共仓库（只读；URL 需编码中文与空格）
curl -L -o A1_03_ShapeFormer_CVPR2022.pdf "https://raw.githubusercontent.com/chen-bh-hue/Soma_coForge/main/02%20Perception%20workspace/Latex_Article/References/ShapeFormer%20Transformer-based%20Shape%20Completion%20via%20Sparse%20Representatio.pdf"
```

## 候选取舍（本批）

| 查询方向 | 候选 | 入选 | 剔除理由 |
|---|---|---|---|
| 形状补全奠基 / 多假设 | 6 | 5（PCN、IMLE、ShapeFormer、PVD、DeCo） | 其余为同族变体，等 A1 判定再补 |
| 视角感知 / 未见类别补全 | 4 | 2（VAPCNet、GeomAlign） | 与「泛化」直接相关，先各留 1 篇代表 |
| 借预训练 2D 扩散 | 2 | 1（Text2ImgDiff） | 另一篇是同期变体 |
| 主动视角 / NBV | 5 | 2（ShapeNets、Predictive Visuo-Tactile） | 其余偏视觉伺服，不是形状识别 |
| 点云预训练骨干 | 5 | 3（Point-MAE、Point-BERT、ULIP） | 其余为下游任务无关的微调变体 |

> ⏳ 完整检索式与候选总数在 A1 开课前补（skill 要求 N → M 可复核）。
