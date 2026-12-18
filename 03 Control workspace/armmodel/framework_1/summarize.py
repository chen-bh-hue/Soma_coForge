"""Summarize completed experiments from saved test reports."""
import json
from framework_1.oracle import ROOT


def main():
    root=ROOT/"framework_1"
    lines=["# 实验汇总","","测试指标按预测时距计算。位置单位 mm，角度单位 rad。","",
           "| 模型 | 测试窗口 | 25 ms 位置 | 25 ms 旋转 | 25 ms 线速度 | 25 ms 角速度 | 训练秒数 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for folder in sorted((root/"runs").iterdir()):
        test=folder/"test.json"
        history=folder/"history.json"
        if not test.exists() or not history.exists():
            continue
        result=json.loads(test.read_text())
        if "errors_si" not in result or len(result["errors_si"][-1]) != 6:
            continue
        metrics=result["errors_si"][-1]
        history_data=json.loads(history.read_text())
        seconds=sum(entry.get("seconds",0) for entry in history_data)
        lines.append(f"| {folder.name} | {result['windows']} | {metrics[0]*1000:.3f} | {metrics[1]:.4f} | {metrics[2]:.4f} | {metrics[3]:.4f} | {seconds:.1f} |")
    lines+=["","线速度单位 m/s，角速度单位 rad/s。训练时间包含验证和算子搜索。",
            "模型采用相同的固定训练窗口抽样。各场景误差见运行目录中的 test.json。","",
            "视觉和动作分支使用独立的测试样本与输入条件，结果见各自目录。"]
    import numpy as np
    lines+=["## 跨种子对照","","| 训练方式 | 种子数 | 25 ms 位置均值 mm | 标准差 mm |",
            "|---|---:|---:|---:|"]
    for name in ("constrained","constrained_adaptive"):
        folders=[root/"runs"/name]+[root/"runs"/(name+"_seed"+str(seed)) for seed in (43,44)]
        values=[]
        for folder in folders:
            if (folder/"test.json").exists():
                result=json.loads((folder/"test.json").read_text())
                values.append(result["errors_si"][-1][0]*1000)
        if values:
            lines.append(f"| {name} | {len(values)} | {np.mean(values):.3f} | {np.std(values):.3f} |")
    (root/"RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()

