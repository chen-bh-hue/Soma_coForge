# 岩石薄片识别系统：模型架构说明

本文档描述提交版实际部署的两套网络，以及它们在推理流水线中的衔接方式。内容依据当前包内权重、`config.json` 与推理代码整理，不以训练脚本中的可选分支为准。

系统由两个独立模型组成：

| 角色 | 模型 | 权重 | 任务 |
|------|------|------|------|
| 主模型 | Mask2Former（Swin-Tiny 骨干，180 queries） | `out_mask2former_q180_v2/checkpoint-4930` | 岩石颗粒实例分割 |
| 辅助模型 | 经典 U-Net | `语义识别/best.pth` | 岩石 / 背景二值语义分割，用于过滤误检实例 |

主模型回答“图中有几颗岩石、每颗在哪里”；辅助模型回答“哪些像素属于岩石”。二者串联后，落在语义背景上比例过高的实例会被丢弃。

```text
输入 RGB 图像
    │
    ├─► Mask2Former 实例分割 ──► 实例掩码栈 / 实例 ID 图
    │         │
    │         └─ 分块、合并、连通域拆分、面积过滤
    │
    └─► U-Net 语义分割 ──► 岩石前景二值掩码
              │
              ▼
        按实例与语义背景的重叠比例过滤
              │
              ▼
        最终实例结果 + 可视化 / 面积统计
```

---

## 1. 主模型：Mask2Former 实例分割

### 1.1 定位与来源

- 实现：Hugging Face `Mask2FormerForUniversalSegmentation`
- 预训练起点：`facebook/mask2former-swin-tiny-coco-instance`
- 微调任务：岩石颗粒实例分割，类别从 COCO 80 类改为 2 类
- 查询数：由 COCO 默认 100 扩展为 **180**，以覆盖单张薄片中更密集的颗粒
- 当前权重步数：`checkpoint-4930`
- 参数量：约 **47.47M**（加载后可训练参数 47,444,093；权重文件约 181 MB，FP32）

类别映射：

| ID | 名称 |
|----|------|
| 0 | `background` |
| 1 | `rock` |

分类头实际输出 3 维：`background`、`rock`、以及 Mask2Former 的 **no-object** 空类。

### 1.2 总体结构

Mask2Former 把实例分割写成“固定数量查询的集合预测”。网络不先做框回归，而是让 180 个可学习 query 各自预测：

1. 该 query 属于哪一类（岩石 / 背景 / 空）
2. 该 query 对应的一张像素级掩码

整体分为四段：

```text
RGB 图像 (H×W×3)
        │
        ▼
┌───────────────────────────┐
│ 1. Swin-Tiny 骨干         │  多尺度特征 C2–C5
└─────────────┬─────────────┘
              ▼
┌───────────────────────────┐
│ 2. 像素解码器             │  MSDeformAttn 编码器 + FPN
│    Pixel Decoder          │  输出 1/4 分辨率 mask features
└─────────────┬─────────────┘
              ▼
┌───────────────────────────┐
│ 3. Transformer 解码器     │  180 queries，掩码注意力
│    Masked Attention       │  10 层，轮询 3 个尺度
└─────────────┬─────────────┘
              ▼
┌───────────────────────────┐
│ 4. 预测头                 │  类别 logits + 掩码 logits
└───────────────────────────┘
```

对应模块：

```text
Mask2FormerForUniversalSegmentation
├── model.pixel_level_module
│   ├── encoder = SwinBackbone
│   └── decoder = Mask2FormerPixelDecoder
├── model.transformer_module
│   ├── position_embedder          正弦位置编码
│   ├── queries_embedder           (180, 256)  query 位置嵌入
│   ├── queries_features           (180, 256)  query 内容嵌入
│   ├── input_projections          多尺度特征投影
│   ├── decoder                    10 层 masked-attention decoder
│   └── level_embed                (3, 256)    尺度嵌入
├── class_predictor                Linear(256 → 3)
└── criterion                      匈牙利匹配 + 分类/掩码损失（仅训练）
```

参数量按模块划分（推理加载后）：

| 模块 | 参数量 |
|------|--------|
| Swin-Tiny 骨干 | 27.52M |
| Transformer 解码器 | 14.50M |
| 像素解码器 | 5.42M |
| 分类头 | 771 |
| **合计** | **约 47.44M** |

### 1.3 输入预处理

`Mask2FormerImageProcessor` 默认配置：

| 项目 | 值 |
|------|----|
| 缩放尺寸 | 512 × 512 |
| 重采样 | bilinear（`resample=2`） |
| 像素缩放 | `/255` |
| 归一化均值 | `[0.485, 0.456, 0.406]` |
| 归一化方差 | `[0.229, 0.224, 0.225]` |
| 对齐 | pad 到 `size_divisor=32` |
| `do_reduce_labels` | `false` |

推理时先按 EXIF 转正并转为 RGB，再送入 processor。后处理会把掩码还原到原图尺寸 `target_sizes=[(orig_h, orig_w)]`。

以 512×512 输入为例，骨干各阶段空间尺寸为：

| 阶段 | 步长 | 空间尺寸 | 通道 |
|------|------|----------|------|
| Patch embed | 4 | 128 × 128 | 96 |
| Stage 1 / C2 | 4 | 128 × 128 | 96 |
| Stage 2 / C3 | 8 | 64 × 64 | 192 |
| Stage 3 / C4 | 16 | 32 × 32 | 384 |
| Stage 4 / C5 | 32 | 16 × 16 | 768 |

### 1.4 骨干：Swin-Tiny

配置来自 `config.json` 的 `backbone_config`：

| 超参 | 值 |
|------|----|
| `model_type` | `swin` |
| `embed_dim` | 96 |
| `depths` | `[2, 2, 6, 2]` |
| `num_heads` | `[3, 6, 12, 24]` |
| `window_size` | 7 |
| `patch_size` | 4 |
| `mlp_ratio` | 4.0 |
| `qkv_bias` | true |
| `drop_path_rate` | 0.3 |
| `hidden_act` | GELU |
| `encoder_stride` | 32 |
| 输出特征 | `stage1`–`stage4` |

Swin 的基本计算单元是窗口多头自注意力（W-MSA）与移位窗口注意力（SW-MSA）交替堆叠。每个 block 的结构为：

```text
x → LN → W-MSA / SW-MSA → 残差
  → LN → MLP(Linear → GELU → Linear) → 残差
```

阶段之间用 Patch Merging 把空间分辨率减半、通道加倍：

```text
96 → 192 → 384 → 768
```

Patch embedding 权重形状为 `(96, 3, 4, 4)`，即把 4×4 RGB patch 投影到 96 维。

说明：`backbone_config` 里仍保留 ImageNet-1K 的 1000 类 `id2label`，这是 Swin 分类预训练配置的残留字段。实例分割真正使用的是外层 Mask2Former 的 `background` / `rock` 标签，不走这 1000 类分类头。

### 1.5 像素解码器：多尺度可变形注意力 + FPN

像素解码器把骨干四尺度特征整理成：

- 供 Transformer 解码器使用的 3 个尺度特征（对应 stride 8 / 16 / 32）
- 一张 stride=4、通道 256 的高分辨率 **mask features**，供最终掩码点乘

关键超参：

| 超参 | 值 | 含义 |
|------|----|------|
| `hidden_dim` / `feature_size` | 256 | 解码器通道 |
| `mask_feature_size` | 256 | 掩码特征通道 |
| `common_stride` | 4 | 掩码特征相对原图的步长 |
| `feature_strides` | `[4, 8, 16, 32]` | 骨干四尺度步长 |
| `encoder_layers` | 6 | 像素解码器中的可变形注意力层数 |
| `encoder_feedforward_dim` | 1024 | 像素解码器 FFN 隐层 |
| `num_attention_heads` | 8 | 注意力头数 |

通道对齐：

| 输入特征 | 投影 |
|----------|------|
| C5，768 通道 | `1×1 conv + GroupNorm` → 256 |
| C4，384 通道 | `1×1 conv + GroupNorm` → 256 |
| C3，192 通道 | `1×1 conv + GroupNorm` → 256 |
| C2，96 通道 | `adapter_1`：`1×1 conv + GroupNorm` → 256 |

低分辨率三尺度先进入 6 层 Multi-Scale Deformable Attention 编码器。每层包含：

- 可变形自注意力：`value_proj`、`sampling_offsets`、`attention_weights`、`output_proj`
- FFN：`256 → 1024 → 256`
- LayerNorm

从权重形状可还原采样设置：

- `attention_weights`: `(96, 256)` → `8 heads × 3 levels × 4 points`
- `sampling_offsets`: `(192, 256)` → `8 heads × 3 levels × 4 points × 2` 坐标

随后按 FPN 方式自顶向下融合，并与最高分辨率 C2 特征结合，得到 `1/4` 分辨率、256 通道的 mask features。`level_embed` 形状为 `(3, 256)`，对应送入 Transformer 解码器的 3 个尺度。

### 1.6 Transformer 解码器：180 个掩码查询

这是 Mask2Former 相对 MaskFormer / DETR 的核心改动：交叉注意力不再看整张特征图，而是被当前 query 的预测掩码限制在前景区域内，即 **masked attention**。

| 超参 | 值 |
|------|----|
| `num_queries` | **180** |
| `decoder_layers` | 10 |
| `hidden_dim` | 256 |
| `num_attention_heads` | 8 |
| `dim_feedforward` | 2048 |
| `dropout` | 0.0 |
| `pre_norm` | false |
| `activation_function` | ReLU |

查询表示为两组可学习嵌入，形状均为 `(180, 256)`：

- `queries_features`：query 内容
- `queries_embedder`：query 位置

每一层解码器按固定顺序执行：

```text
query
  → Masked Cross-Attention   （只在当前预测掩码为前景的位置读取图像特征）
  → Self-Attention           （180 个 query 之间交换信息）
  → FFN 256 → 2048 → 256
```

10 层解码器会轮询 3 个特征尺度。每层结束后，`mask_predictor` 用当前 query 生成中间掩码，供下一层 masked attention 使用；最后一层输出最终掩码。

`mask_predictor.mask_embedder` 是 3 层 MLP：

```text
Linear(256→256) → ReLU
Linear(256→256) → ReLU
Linear(256→256)
```

最终掩码由 query 的 mask embedding 与像素解码器的 mask features 做点积得到：

```text
mask_logits[q] = einsum(mask_embed[q], mask_features)
```

因此每个 query 输出：

- `class_queries_logits`：`(180, 3)`
- `masks_queries_logits`：`(180, H/4, W/4)`，再上采样到目标尺寸

### 1.7 训练目标（权重内保留的损失配置）

提交包主要用于推理，但 checkpoint 的 `config.json` 仍保存了训练损失超参：

| 超参 | 值 | 作用 |
|------|----|------|
| `class_weight` | 2.0 | 分类损失权重 |
| `mask_weight` | 5.0 | 掩码 BCE / CE 权重 |
| `dice_weight` | 5.0 | Dice 损失权重 |
| `no_object_weight` | 0.1 | 空 query 的分类权重 |
| `train_num_points` | 12544 | 掩码点采样数 |
| `oversample_ratio` | 3.0 | 点采样过采样比 |
| `importance_sample_ratio` | 0.75 | 重要性采样比例 |
| `use_auxiliary_loss` | true | 对中间解码层也计算辅助损失 |

训练时用匈牙利匹配把 180 个 query 与 GT 实例做一对一分配；未匹配 query 学习预测 no-object。代码默认从 COCO 实例分割权重加载，并用 `ignore_mismatched_sizes=True` 适配新的类别数和 180 queries。

训练脚本中的默认可选项（完整开发版，提交包未附数据）：

- 输入 512×512
- AdamW，学习率 `1e-5`，weight decay `0.05`
- batch size 2，默认 10 epoch

### 1.8 实例分割推理与后处理

单块图像的前向过程：

1. Processor 将图像变为 512×512 并归一化
2. Mask2Former 输出 180 组类别与掩码
3. `post_process_instance_segmentation` 按 `threshold=0.58` 保留高置信实例，并还原到原图尺寸
4. 若某张掩码含多个不连通域，按连通域拆成多个实例（`split_disjoint=true`）
5. 若 `vis_min_area_ratio>0`，去掉面积占比低于该阈值的碎块

命令行演示默认 `vis_min_area_ratio=0.002`，即去掉面积不足整图 0.2% 的实例。Web 表单默认是 `0.0015`。

大图不直接整图缩小，而是走分块路由：

| 条件 | 路径 |
|------|------|
| `max(宽, 高) > 1024` | 标准分块，默认 tile=1024 |
| `768 ≤ max(宽, 高) ≤ 1024` | 自适应分块，块边长约取长边的 2/3 |
| 更小图像 | 默认整图推理 |
| Web 默认 | 强制分块 |

分块后处理：

1. 各 tile 独立推理，掩码映射回原图坐标
2. IoU ≥ `merge_iou`（默认 0.2）的重叠实例用并查集合并
3. 内含比例 ≥ 0.9 的被包裹小掩码删除
4. 融合后仍不连通的掩码再按连通域拆开
5. 最后做面积过滤

示例：`demo_2424.png` 为 776×778，走自适应分块，tile=518、stride=260，共 4 块。

---

## 2. 辅助模型：经典 U-Net 语义分割

### 2.1 定位

该网络只做 **岩石前景 / 背景** 二分类，不区分单颗岩石。它的输出被用来判断 Mask2Former 的某个实例是否主要落在非岩石区域。

提交包实际加载的 `best.pth` 与经典 U-Net 权重完全匹配：

- state dict 共 118 个张量
- **不含** `att1`–`att4` 注意力门
- `out_conv.weight` 形状为 `(1, 64, 1, 1)`，单通道输出
- 参数量 **31,049,427**（约 31.05M）
- 权重文件约 373 MB，因为 checkpoint 同时保存了 optimizer 状态

代码里还实现了 Attention U-Net，训练脚本默认也写 `attention_unet`。但当前 `best.pth` **没有** 保存 `arch` 字段，加载逻辑在缺省时回退到 `unet`，并且权重只能被经典 U-Net 严格载入。因此部署架构是经典 U-Net，不是 Attention U-Net。

同目录下的 Mask R-CNN 实例分割代码未接入本提交版主流程。

### 2.2 网络结构

输入：`(B, 3, 384, 384)`  
输出：`(B, 1, 384, 384)` logits

基本单元 `DoubleConv`：

```text
Conv2d(k=3, pad=1, bias=False) → BatchNorm2d → ReLU
Conv2d(k=3, pad=1, bias=False) → BatchNorm2d → ReLU
```

编码器每级后接 `MaxPool2d(2)`，解码器用 `ConvTranspose2d(k=2, s=2)` 上采样，并与同尺度编码器特征在通道维拼接。

```text
输入 3×384×384
    │
    ▼
down1  DoubleConv 3→64        384×384×64
    │ pool
down2  DoubleConv 64→128      192×192×128
    │ pool
down3  DoubleConv 128→256      96×96×256
    │ pool
down4  DoubleConv 256→512      48×48×512
    │ pool
bottleneck DoubleConv 512→1024 24×24×1024
    │
    ├─ up4: 1024→512，拼接 down4，DoubleConv 1024→512     48×48
    ├─ up3: 512→256， 拼接 down3，DoubleConv 512→256      96×96
    ├─ up2: 256→128， 拼接 down2，DoubleConv 256→128     192×192
    └─ up1: 128→64，  拼接 down1，DoubleConv 128→64      384×384
    │
    ▼
out_conv  1×1 Conv 64→1
```

各子模块参数量：

| 模块 | 参数量 |
|------|--------|
| down1 | 39,106 |
| down2 | 222,210 |
| down3 | 886,786 |
| down4 | 3,543,042 |
| bottleneck | 14,163,970 |
| up4 + conv4 | 9,179,650 |
| up3 + conv3 | 2,296,066 |
| up2 + conv2 | 574,594 |
| up1 + conv1 | 143,938 |
| out_conv | 65 |
| **合计** | **31,049,427** |

瓶颈层和最深层解码卷积占了大部分参数，这是标准 U-Net 通道翻倍设计的结果。

### 2.3 训练配置与当前权重指标

`best.pth` 记录：

| 项目 | 值 |
|------|----|
| epoch | 29 |
| best_val_loss | 0.2599 |
| 末轮 val Dice | 0.8886 |
| 末轮 val IoU | 0.8026 |
| 末轮 train Dice | 0.8908 |
| 末轮 train IoU | 0.8060 |

训练脚本默认设置：

| 项目 | 值 |
|------|----|
| 输入尺寸 | 384 × 384 |
| 损失 | `0.5 * BCEWithLogits + 0.5 * Dice` |
| 优化器 | AdamW，lr=`1e-3`，weight decay=`1e-4` |
| 调度 | CosineAnnealingLR，`eta_min=1e-6` |
| batch size | 4 |
| 验证比例 | 0.2 |
| 早停耐心 | 12 |

数据增强包括水平/垂直翻转、90° 旋转、亮度对比度扰动和轻微高斯噪声。图像按 `/255` 归一化，**不使用** ImageNet 均值方差。这与 Mask2Former 的预处理不同。

代码还支持 3 通道辅助头（边界 + 距离变换），但当前 `out_conv` 为 1 通道，说明部署权重没有启用该辅助头。

### 2.4 语义推理

默认流程：

1. BGR 读图，转 RGB
2. 双线性缩放到 384×384
3. 前向得到 logits，sigmoid 成概率图
4. 默认开启水平翻转 TTA：原图与翻转图的 logits 平均
5. 概率图双线性放大回原图尺寸
6. 阈值 0.5 得到二值掩码
7. 形态学 refine：3×3 开运算 1 次，闭运算 2 次

输出约定：`uint8`，`255=岩石`，`0=背景`。

---

## 3. 两模型如何组成完整系统

### 3.1 语义过滤规则

对 Mask2Former 输出的每个实例：

```text
ratio_bg = 该实例落在语义背景上的像素数 / 该实例总像素数
若 ratio_bg ≥ drop_ratio（默认 0.2），则丢弃该实例
```

也就是说，一颗“实例”如果有 20% 以上面积被语义模型判成背景，就视为误检。过滤后重新编号，并生成 slope 可视化与面积统计。

### 3.2 默认推理超参对照

| 项目 | Mask2Former | U-Net 语义模型 |
|------|-------------|----------------|
| 输入尺寸 | 512 × 512 | 384 × 384 |
| 归一化 | ImageNet mean/std | 仅 `/255` |
| 输出 | 最多 180 个实例掩码 | 1 张前景概率图 |
| 主阈值 | 实例分数 0.58 | 像素概率 0.5 |
| 设备优先级 | CUDA → MPS → CPU | 同左 |

### 3.3 入口

| 入口 | 作用 |
|------|------|
| `rock_predict_main.py predict` | 统一预测；可加 `--with_semantic` 一步完成过滤 |
| `rock_mask2former.py predict` | 整图实例分割 |
| `rock_mask2former_tiled.py predict` | 分块实例分割 |
| `filter_instances_by_semantic.py` | 实例结果 + 语义过滤 |
| `rock_web/app.py` | Web 上传、推理、可视化 |

---

## 4. 输入输出约定

### 4.1 Mask2Former

- 输入：常见 RGB 图像（jpg / png 等）
- 中间输出：实例掩码栈，形状约为 `(K, H, W)`
- 标签图：单通道，`0=背景`，`1..K=实例 ID`
- 可视化：轮廓 + 斜线填充的 `*_slope.png`

### 4.2 U-Net

- 输入：与实例分割相同的原图
- 输出：与原图同尺寸的二值语义掩码 `*_semantic_cnn.png`

### 4.3 过滤后

- `*_filtered_slope.png`
- `*_filter_report.json`：每个实例的面积、落在语义背景上的比例、是否丢弃

---

## 5. 架构要点小结

1. **主模型是 query-based 实例分割网络**，不是传统“先检测框再分割”的 Mask R-CNN。180 个 query 同时给出类别和掩码。
2. **骨干是 Swin-Tiny**，用窗口注意力提取 4 个尺度特征；像素解码器用 6 层多尺度可变形注意力和 FPN 生成 1/4 分辨率掩码特征。
3. **解码器 10 层 masked attention**，让每个 query 聚焦自己当前预测的岩石区域，适合颗粒彼此相邻的薄片图像。
4. **180 queries** 是相对 COCO 100 queries 的任务适配，用来提高单图多颗粒场景的容量。
5. **语义模型是经典 U-Net（31.05M）**，负责岩石/背景分离；当前部署权重不是 Attention U-Net。
6. **最终结果是两级系统**：Mask2Former 负责“分成单颗”，U-Net 负责“确认是岩石”。
