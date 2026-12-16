# MuJoCo 刚体运动预测训练

训练入口读取 `datasets/training_windows_v1`。每条样本包含 200 Hz 的 20 帧历史、未来 5 帧标签和物块点云。原有训练、验证和测试划分直接从训练数据索引读取。

| 文件 | 用途 |
| --- | --- |
| [model.py](model.py) | 可替换的 PyTorch 基线。同一个点云编码器处理目标与环境物块，GRU 编码状态历史，输出 `[B, 5, 18]` |
| [fit.py](fit.py) | 训练、验证、断点续训和独立评估 |
| [evaluate.py](evaluate.py) | 批量评测历史运行，并把训练历程与评测报告写回各自目录 |
| [config.json](config.json) | 设备、采样窗口数、网络宽度、优化器和训练轮数 |
| [train.ipynb](train.ipynb) | 交互式检查数据、训练、绘图和评估 |

## 启动

已装好 PyTorch 和 Jupyter 时，可在工程根目录直接运行：

~~~powershell
python -m train.fit --smoke
python -m jupyterlab train/train.ipynb
~~~

也可以从工程根目录创建项目级虚拟环境。若要使用 CUDA，可先在该环境安装与本机驱动相匹配的 PyTorch。

~~~powershell
python -m venv train/.venv
& ./train/.venv/Scripts/python.exe -m pip install -r train/requirements.txt
& ./train/.venv/Scripts/python.exe -m jupyterlab train/train.ipynb
~~~

Notebook 默认运行冒烟训练。将其中的 `SMOKE` 改为 `False` 使用正式配置，或在命令行直接运行：

~~~powershell
python -m train.fit --config train/config.json
~~~

每轮按单独的种子从训练划分抽取窗口，默认每轮 65,536 个。验证使用固定的 8,192 个窗口。原始 PCD 每份 8,192 点，基线默认从其固定、已打乱的顺序取前 1,024 点。环境和夹爪的缺失槽位按各自掩码处理。

训练只从训练集估计标签的分量尺度，再计算 Smooth L1 损失。模型的直接输出是标准化增量，乘检查点内的 `target_scale` 还原物理单位。验证另记录未来 5、10、15、20 和 25 ms 的各分量误差。位置误差使用 mm，姿态误差使用旋转向量差的范数（rad）。

## 保存、续训和评估

每次运行在 `train/runs` 下保存配置、软件版本和设备记录、`metrics.json`、最佳验证模型 `best.pt` 和最近的 `last.pt`。检查点包含模型、优化器、调度器、标签尺度和训练数据索引校验值。

~~~powershell
python -m train.fit --resume train/runs/<运行目录>/last.pt
python -m train.fit --evaluate train/runs/<运行目录>/best.pt --split validation
python -m train.fit --evaluate train/runs/<运行目录>/best.pt --split test
~~~

续训使用运行目录中保存的配置。测试集评估单独触发，用于训练结束后报告结果。`--eval-windows` 可限制评估窗口数，`--eval-device cpu` 可在没有 CUDA 时读取同一检查点。

## 批量评测历史运行

从工程根目录运行以下命令。默认遍历 `train/runs`，对每次运行的 `best.pt` 和 `last.pt` 评测完整的验证集和测试集。同一份权重和解码尺度会复用预测结果，报告仍分别保存在对应目录。

~~~powershell
python -m train.evaluate
python -m train.evaluate --run train/runs/<运行目录> --checkpoint best --split test
~~~

- `metrics.json` 和 `training_history.csv` 保存逐轮学习率、损失、窗口数和验证误差。脚本可从检查点补齐缺失的训练历程。
- `evaluation/<检查点>_<划分>.json` 保存评测窗口数、5–25 ms 的误差和检查点及数据索引校验值。
- `--limit 2048` 可做快速抽样评测，抽样结果使用独立文件名。`--device cpu` 可切换设备。

每次评测也会在对应的 `evaluation/` 生成英文图表，格式为矢量 PDF 和 600 dpi PNG：

- `training_history` 为逐轮训练损失和验证集位置误差。
- `forecast_error` 为 5–25 ms 六项运动误差的多面板图。
- `forecast_summary_table` 为最长时距的三线表，同时列出验证与测试窗口数。

`captions.md` 提供英文图注，`forecast_source_data.csv` 保存绘图数值。运行 `python -m train.evaluate --plots-only` 可从现有 JSON 重绘图表。抽样评测的图表单独保存在对应的 `evaluation/sample_<窗口数>/`。

跨模型比较时使用报告中相同预测时距的物理单位误差。各模型的标准化损失使用其自身训练得到的标签尺度。

替换模型时保留 `DynamicsModel` 的输入和输出契约即可复用训练循环。完整数据字段、掩码和坐标系见 [训练数据读取与对齐](../mujoco_simu/dataset_input.md)。
