# 训练与评测

在 `armmodel` 根目录运行。`train` 固定抽样 32768 个训练窗口、4096 个验证窗口，默认训练 20 轮。`evaluate` 默认遍历全部测试窗口，`--paired` 额外保存轨迹级 25 ms 位置误差。各运行的 `best.pt`、`last.pt`、`history.json` 和 `test.json` 位于 `runs`。

`alns_v2` 先执行 200 步预热，再比较每轮 100 步全局更新和 20 步候选修复。候选包含无扰动、接触通道扰动和历史块回退。按来源轨迹隔离调度留出集，记录接受、奖励、概率及耗时。`run_alns_v2` 使用三个种子运行全局、随机、循环和自适应对照。`summarize_alns` 输出轨迹配对重采样区间和曲线。被拒绝候选的梯度步消耗计入预算。

`contact_diagnostics` 在固定测试抽样上计算逐来源冲量误差、接触 F1 和首个有效 5 ms 分箱的时间误差。阈值默认为 1e-5 N·s。`check_symmetry`、`check_cones` 和 `check_physics` 提供数值检查。`latency` 测量批量为 1 的同步前向，`latency_concurrent` 加入独立视觉流。两者均排除采集和传输耗时。

`evaluate_physics_baselines` 比较自由刚体与实测冲量中点积分。后者使用未来真值，仅用于检查积分误差。图表与指标生成方式见根目录 README。
