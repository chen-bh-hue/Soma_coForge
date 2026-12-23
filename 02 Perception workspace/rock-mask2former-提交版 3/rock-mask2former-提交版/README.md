# 岩石薄片实例分割系统（提交版）

基于 **Mask2Former** 的岩石颗粒实例分割，配合 **U-Net 语义分割** 过滤非岩石区域，并提供 **Web 可视化** 界面。

本包为 `second` 项目的**最简可运行版本**，已内置模型权重与语义识别模块，解压即可使用。

> **Windows 用户请阅读 [README-Windows.md](README-Windows.md)**（含 CMD/PowerShell 命令与 `run_demo.bat` 说明）。

---

## 目录结构

```text
rock-mask2former-提交版/
├── README.md                          # 本说明（Mac / Linux 为主）
├── README-Windows.md                  # Windows 专用说明
├── requirements.txt                   # Python 依赖
├── run_demo.sh                        # 一键演示（Mac / Linux）
├── run_demo.bat                       # 一键演示（Windows）
├── rock_predict_main.py               # 统一预测入口（整图/分块自动路由）
├── rock_mask2former.py                # Mask2Former 核心
├── rock_mask2former_tiled.py          # 大图分块预测
├── filter_instances_by_semantic.py    # 语义 CNN 过滤
├── out_mask2former_q180_v2/
│   └── checkpoint-4930/               # 实例分割模型（180 queries）
├── 语义识别/
│   ├── best.pth                       # 语义分割 CNN 权重
│   └── src/                           # 语义推理代码
├── pictures/                          # 示例输入图
│   ├── demo_2424.png
│   └── demo_107.jpg
├── predict_vis/                       # 预测输出（运行后生成）
└── rock_web/
    ├── app.py                         # Web 服务
    └── run_lan_server.sh              # 启动脚本
```

---

## 环境要求

- **操作系统**：macOS / Linux / Windows（WSL 亦可）
- **Python**：3.10 或以上
- **硬件**：
  - 推荐 NVIDIA GPU（CUDA）或 Apple Silicon（MPS）
  - 仅 CPU 也可运行，速度较慢
- **磁盘**：约 600 MB（已含模型）

---

## 安装步骤

```bash
# 1. 进入项目目录
cd rock-mask2former-提交版

# 2. 创建并激活虚拟环境（任选其一）
python3 -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate           # Windows

# 3. 安装依赖
pip install -r requirements.txt
```

> **Mac 用户**：若使用 M 系列芯片，请先安装支持 MPS 的 PyTorch，详见 [pytorch.org](https://pytorch.org)。

---

## 快速演示（命令行）

```bash
# 一键跑示例图（实例分割 + 语义过滤）
bash run_demo.sh

# 或指定自己的图片
bash run_demo.sh /path/to/your_image.jpg
```

### 分步命令

**1. 实例分割预测**

```bash
python rock_predict_main.py predict \
  --image pictures/demo_2424.png \
  --checkpoint out_mask2former_q180_v2/checkpoint-4930 \
  --vis_min_area_ratio 0.002
```

输出：`predict_vis/*_slope.png`（斜线填充可视化）、`*_instance_label.png`、`*_predict_report.json`

> 默认 **`--vis_min_area_ratio 0.002`**：去掉面积不足整图 0.2% 的碎块，与 `second` 开发版中 2424 等图的常用设置一致。

**2. 语义过滤（去除非岩石实例）**

```bash
python filter_instances_by_semantic.py \
  --image pictures/demo_2424.png \
  --checkpoint out_mask2former_q180_v2/checkpoint-4930 \
  --vis_min_area_ratio 0.002 \
  --out_dir predict_vis/instance_semantic_filtered
```

输出：`*_filtered_slope.png`、`*_semantic_cnn.png`、`*_filter_report.json`

**3. 一步完成（预测 + 语义过滤）**

```bash
python rock_predict_main.py predict \
  --image pictures/demo_2424.png \
  --vis_min_area_ratio 0.002 \
  --with_semantic \
  --drop_ratio 0.2
```

---

## Web 可视化

```bash
# 本机访问
python -m uvicorn rock_web.app:app --host 127.0.0.1 --port 8765

# 或使用启动脚本（局域网可访问）
bash rock_web/run_lan_server.sh
```

浏览器打开：**http://127.0.0.1:8765/rock1.0**

功能：上传岩石薄片图片 → 自动实例分割 → 可选语义过滤 → 在线查看斜线填充结果与面积统计。

---

## 技术说明

| 模块 | 方法 | 说明 |
|------|------|------|
| 实例分割 | Mask2Former（180 queries） | 检测并分割每颗岩石颗粒 |
| 语义过滤 | U-Net CNN | 区分岩石/背景，过滤误检 |
| 大图处理 | 自动分块（tile） | 长边 ≥768px 时自动分块推理并合并 |

默认模型：`out_mask2former_q180_v2/checkpoint-4930`（在 COCO 预训练 Mask2Former 基础上，用岩石数据集微调，并将 query 数扩展至 180）。

---

## 常见问题

**Q: 提示找不到 CUDA？**  
A: 程序会自动回退到 MPS（Mac）或 CPU，无需手动配置。

**Q: 首次运行较慢？**  
A: Hugging Face Transformers 首次加载模型需数秒，属正常现象。

**Q: 语义过滤报错找不到 语义识别？**  
A: 本包已内置 `语义识别/` 目录，请确保解压完整，不要单独移动子文件夹。

---

## 未包含内容（有意精简）

以下内容未打包以控制体积，不影响预测与 Web 演示：

- 训练数据集（`my_first_project_mask2former/`，约 2 GB+）
- 历史实验输出（`second/predict_vis/` 大量旧结果）
- 旧版模型 checkpoint（`out_mask2former_new`、`out_mask2former_q180`）
- 训练脚本与中间 checkpoint（optimizer 等，单个体积 500 MB+）

如需重新训练模型，请使用完整开发目录 `second`。

---

## 作者 / 提交说明

- 项目来源：Desktop/second（完整开发版）
- 提交版打包日期：2026-06-28
- 默认 checkpoint：out_mask2former_q180_v2/checkpoint-4930
