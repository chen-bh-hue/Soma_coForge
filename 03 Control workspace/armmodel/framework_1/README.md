# framework_1

当前实现见 [模型架构与推理说明](ARCHITECTURE.md)，包含 Residual 数据流图、模型分支及可运行示例。

V2 方案见 [技术方案](../train/docs/physics_alns_v2.md)。从 armmodel 根目录执行以下命令。

| 模块 | 功能 |
|---|---|
| oracle、rotation_audit、rotation_replay、mujoco_replay | 动量审计、峰值定位、姿态回放 |
| prepare_labels、data | 按物块坐标对齐逐指及环境冲量与惯量 |
| physics、contact_head、contact_solver | 可微积分、接触锥及固定候选联合修正 |
| property_encoder、identify_data、evaluate_property_encoder、evaluate_identification | 已测冲量下的惯量辨识、密度变化数据和属性评测 |
| check_symmetry、check_cones、contact_diagnostics | 对称性、接触锥、逐来源冲量及事件检查 |
| model、train、adaptive | 对照模型、训练与自适应参数搜索 |
| rigidformer_adapter、train_rigidformer、fetch_rigidformer | RigidFormer 作者组件适配、训练与源码固定版本获取 |
| alns_v2、run_alns_v2、summarize_alns | 分块破坏修复、三种调度与全局更新对照、配对统计 |
| latency | 单窗口 CPU 和 GPU 同步延迟测量 |
| evaluate、figures、summarize | 全测试集评测、图表和汇总 |
| branch_data、train_actions、evaluate_actions | 同初态动作分支与条件预测 |
| render_dataset、render_wrist、visibility | 腕相机渲染、样例和可见率 |
| vision_model、vision_geometry、vision_cache | 视觉状态估计、局部点集编码和缓存 |
| train_vision、evaluate_vision | 视觉模型训练与绝对误差评测 |
| experiments、finish、final_reports、schedule_comparison、repeat_seeds、identify_experiment、geometry_experiment | 顺序实验任务 |

常用命令

```powershell
python -m framework_1.check_physics
python -m framework_1.oracle --per-batch 1
python -m framework_1.mujoco_replay
python -m framework_1.prepare_labels
python -m framework_1.train --mode constrained --adaptive
python -m framework_1.train --mode closed_loop
python -m framework_1.train_rigidformer
python -m framework_1.evaluate --run constrained_adaptive
python -m framework_1.train_vision --geometry
python -m framework_1.check_symmetry
python -m framework_1.contact_diagnostics --run constrained
python -m framework_1.identify_data
python -m framework_1.evaluate_property_encoder
python -m framework_1.run_alns_v2
python -m framework_1.summarize_alns
python -m framework_1.latency --run residual
python -m framework_1.summarize
```

数据缓存位于 labels、vision、vision_cache、branches。模型和历史保存在 runs，审计与图表保存在 reports。阶段记录见 [进度](PROGRESS.md)，指标汇总见 [实验结果](RESULTS.md)。

模块说明见 [数据与审计](docs/data_and_audit.md)、[物理层与模型](docs/physics_and_models.md)、[训练与评测](docs/training_and_evaluation.md)、[局部视觉](docs/vision.md)。

受控密度数据位于 identification_data。辨识器需要历史测量冲量、姿态和速度，线速度差需扣除重力影响。缺乏激励时可观测标记为假，模型回退到学习的属性估计。原始轨迹的属性按物体固定，不能据此证明未知质量的可辨识性。

分块搜索的结果见 [ALNS 对照](ALNS_RESULTS.md)。原始单源接触头将环境合并为一个来源，联合修正采用固定候选和有限迭代，尚不保证真实几何非穿透与接触互补。视觉训练使用短序列 RGB-D、相机位姿和夹爪本体状态，遮挡下状态估计仍有明显误差。

RigidFormer 适配使用作者的解码器、锚点池化和刚体投影，结合本工程历史编码和状态输出头。Windows 上采用 PyTorch SDPA。它是适配对照，尚未复现论文完整训练管线。源码版本与 MIT 许可见 vendor/rigidformer_authors。论文见 [RigidFormer](https://arxiv.org/abs/2605.09196)。

## 轨迹 GIF

双击 [离线浏览页](trajectory_gifs/index.html) 查看原始采集轨迹。第 06 组 6 条，其余每批 5 条，共 51 条，覆盖 47 个物块。manifest.json 记录每张 GIF 对应的原始文件和划分。运行 `python -m framework_1.trajectory_gifs` 可补生成缺失的 GIF，依赖 Pillow 和 Windows Arial 字体。回放按存档 qpos 和 qvel 取样，颜色和轨迹线为显示标注。跟随镜头下远离目标的夹爪可能移出画面。每次循环末尾停留 0.5 秒。

## 测试集预测对照
[离线浏览](prediction_gifs/index.html) · [总览图](prediction_gifs/preview.png)。运行 `python -m framework_1.compare_gifs` 后运行 `python -m framework_1.compare_gallery`。更换权重后请使用新输出目录，以免复用旧图。每条同名 NPZ 保存完整窗口的 anchor_time、time（秒）、truth、prediction（世界位置米及 wxyz 四元数）、mm、deg。固定种子 25，按批次和资产选样。输入真实历史与完整几何，预测未来 25 ms，非递归长时外推。青色预测轮廓透过遮挡显示，夹爪和环境取自记录。

## 长时递推
[离线回放](rollout_gifs/index.html) · [分时距统计](rollout_gifs/horizons.csv)。依次执行 `python -m framework_1.rollout`、`python -m framework_1.render_rollout` 和 `python -m framework_1.rollout_report`。沿用 prediction_gifs 清单。物块历史仅用 0–19 帧，首帧加速度沿用打包数据的零值。随后每 5 ms 取第一步输出，按当前预测姿态转回世界系并累加位姿、线角速度和加速度。夹爪和环境仅使用至预测起点的实测历史，按预测坐标重算。静态点云、惯量和重力保留。NPZ 中 state 和 truth_state 为世界系 19 维状态，elapsed 为相对最后观测的秒数。图中镜头随距离拉远，标记半径仅用于显示。
