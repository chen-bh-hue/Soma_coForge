# Windows 使用说明

本文档面向 **Windows 10 / 11** 用户。项目核心为 Python 程序，可在 Windows 上正常运行；包内的 `.sh` 脚本为 macOS/Linux 设计，**Windows 请按本文操作，勿直接双击 `.sh` 文件**。

通用说明见 [README.md](README.md)。

---

## 环境要求

- Windows 10 或 11（64 位）
- **Python 3.10 或以上**（安装时勾选 **“Add Python to PATH”**）
  - 下载：https://www.python.org/downloads/
- 推荐 **NVIDIA 显卡 + CUDA**（可选，无 GPU 可用 CPU，速度较慢）
- 磁盘空间：约 600 MB（已含模型）

---

## 一、安装

### 1. 解压项目

将 `rock-mask2former-提交版.zip` 解压到任意目录，例如：

```text
D:\rock-mask2former-提交版\
```

> 路径中尽量避免中文或空格。若必须使用中文路径，请保持文件夹 `语义识别` 与项目一起解压，不要单独移动。

### 2. 打开命令行并进入项目目录

**方式 A：资源管理器**

1. 进入解压后的 `rock-mask2former-提交版` 文件夹  
2. 地址栏输入 `cmd` 回车（或按住 Shift 右键 → “在此处打开 PowerShell 窗口”）

**方式 B：手动 cd**

```cmd
cd /d D:\rock-mask2former-提交版
```

（请将路径改成你的实际解压位置。）

### 3. 创建虚拟环境

**命令提示符（CMD）或 PowerShell：**

```cmd
python -m venv .venv
```

若提示找不到 `python`，可尝试：

```cmd
py -3.10 -m venv .venv
```

### 4. 激活虚拟环境

**CMD：**

```cmd
.venv\Scripts\activate.bat
```

**PowerShell：**

```powershell
.venv\Scripts\Activate.ps1
```

若 PowerShell 提示“无法加载脚本”，可先执行（当前用户一次性设置）：

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

激活成功后，命令行前会出现 `(.venv)`。

### 5. 安装依赖

```cmd
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**有 NVIDIA 显卡时**，若上述安装的 PyTorch 无法使用 GPU，可到 [pytorch.org](https://pytorch.org) 选择 **Windows + CUDA**，复制官方给出的 `pip install torch ...` 命令执行后再安装其余依赖：

```cmd
pip install transformers accelerate safetensors opencv-python-headless scipy matplotlib fastapi "uvicorn[standard]" python-multipart tqdm
```

---

## 二、快速演示

### 方式 1：双击或命令行运行批处理（推荐）

```cmd
run_demo.bat
```

或指定自己的图片：

```cmd
run_demo.bat D:\your_image.jpg
```

### 方式 2：手动执行 Python 命令

确保已 `cd` 到项目目录且虚拟环境已激活。

**步骤 1 — 实例分割：**

```cmd
python rock_predict_main.py predict --image pictures/demo_2424.png --checkpoint out_mask2former_q180_v2/checkpoint-4930 --vis_min_area_ratio 0.002
```

> 默认 **`--vis_min_area_ratio 0.002`**：去掉面积不足整图 0.2% 的碎块（与开发版常用设置一致）。

**步骤 2 — 语义过滤：**

```cmd
python filter_instances_by_semantic.py --image pictures/demo_2424.png --checkpoint out_mask2former_q180_v2/checkpoint-4930 --vis_min_area_ratio 0.002 --out_dir predict_vis/instance_semantic_filtered
```

**一步完成（预测 + 语义过滤）：**

```cmd
python rock_predict_main.py predict --image pictures/demo_2424.png --vis_min_area_ratio 0.002 --with_semantic --drop_ratio 0.2
```

结果在 `predict_vis\` 文件夹中，可用资源管理器直接打开查看 `*_slope.png`、`*_filtered_slope.png` 等。

---

## 三、Web 可视化

在项目目录、虚拟环境已激活的情况下：

```cmd
python -m uvicorn rock_web.app:app --host 127.0.0.1 --port 8765
```

浏览器访问：**http://127.0.0.1:8765/rock1.0**

上传图片即可在线查看实例分割与语义过滤结果。

> 本机防火墙若弹出提示，请选择“允许访问”。  
> 包内 `rock_web\run_lan_server.sh` 为 Mac/Linux 脚本，Windows 请使用上面的 `python -m uvicorn ...` 命令。

---

## 四、与 Mac 版的差异

| 项目 | Mac / Linux | Windows |
|------|-------------|---------|
| 虚拟环境激活 | `source .venv/bin/activate` | `.venv\Scripts\activate.bat` |
| 一键演示 | `bash run_demo.sh` | `run_demo.bat` |
| Python 命令 | 常用 `python3` | 常用 `python` 或 `py` |
| Web 启动脚本 | `bash rock_web/run_lan_server.sh` | 见上文 uvicorn 命令 |
| GPU 加速 | Apple M 系列用 MPS | NVIDIA 用 CUDA |

---

## 五、常见问题（Windows）

**Q: 提示 `'python' 不是内部或外部命令`？**  
A: 重新安装 Python 并勾选 “Add Python to PATH”，或使用 `py -3.10` 代替 `python`。

**Q: `pip install` 很慢或失败？**  
A: 可换国内镜像，例如：  
`pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple`

**Q: 没有 GPU / CUDA 能用吗？**  
A: 可以。程序会自动使用 CPU，首次加载模型稍慢，推理时间会较长。

**Q: 杀毒软件拦截？**  
A: PyTorch、大型 `.pth` / `.safetensors` 权重文件可能被误报，请将项目目录加入信任/白名单。

**Q: 中文文件夹 `语义识别` 报错？**  
A: 确保解压完整；若仍有问题，可将整个项目移到纯英文路径（如 `D:\rock-submit\`）后重试。

**Q: 能否用 Git Bash 跑 `.sh`？**  
A: 可以，但非必须。直接使用本文的 `.bat` 或 Python 命令更简单。

---

## 六、提交说明

- 项目来源：完整开发版 `second`
- 默认模型：`out_mask2former_q180_v2\checkpoint-4930`
- 打包日期：2026-06-28

如有问题请联系提交同学。
