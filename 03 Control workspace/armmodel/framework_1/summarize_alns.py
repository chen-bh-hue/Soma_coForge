"""Summarize matched blockwise search, paired by test trajectory."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from framework_1.oracle import ROOT


def main():
    root=ROOT/"framework_1"
    lines=["# 分块搜索对照","","每种方法使用相同预热和 720 次更新预算。候选拒绝时不提交其更新。",
           "测试指标为 25 ms 位置误差。配对区间按轨迹等权重重采样。","",
           "| 种子 | 方法 | 测试误差 mm | 搜索秒数 | 接受率 | 相对全局差值 mm，95% 区间 |",
           "|---:|---|---:|---:|---:|---|"]
    rng=np.random.default_rng(42)
    fig,axes=plt.subplots(1,2,figsize=(9,3.5),layout="constrained")
    plotted=False
    for seed in (42,43,44):
        folders={mode:root/"runs"/f"alns_v2_{mode}_seed{seed}" for mode in ("global","random","cyclic","adaptive")}
        if not (folders["global"]/"test.json").exists():
            continue
        base=json.loads((folders["global"]/"test.json").read_text()).get("by_episode_25ms_position_m",{})
        for mode,folder in folders.items():
            if not (folder/"test.json").exists():
                continue
            test=json.loads((folder/"test.json").read_text())
            history=json.loads((folder/"alns_history.json").read_text())
            current=test.get("by_episode_25ms_position_m",{})
            common=sorted(set(base)&set(current))
            interval="—"
            if common:
                delta=np.array([current[k]["mean"]-base[k]["mean"] for k in common])*1000
                samples=rng.choice(delta,(2000,len(delta)),replace=True).mean(1)
                lo,hi=np.percentile(samples,[2.5,97.5])
                interval=f"{delta.mean():.3f} [{lo:.3f}, {hi:.3f}]"
            accept=np.mean([row["accepted"] for row in history]) if mode!="global" else 1.
            seconds=sum(row["seconds"] for row in history)
            lines.append(f"| {seed} | {mode} | {test['errors_si'][-1][0]*1000:.3f} | {seconds:.1f} | {accept:.2f} | {interval} |")
            if seed==42:
                scores=[row["score"] for row in history]
                axes[0].plot(np.arange(1,len(scores)+1)*120,scores,marker="o",label=mode)
                axes[1].plot(np.cumsum([row["seconds"] for row in history]),scores,marker="o",label=mode)
                plotted=True
    (root/"ALNS_RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    if plotted:
        axes[0].set(xlabel="Gradient updates attempted",ylabel="Normalized scheduling score")
        axes[1].set(xlabel="Elapsed search time (s)",ylabel="Normalized scheduling score")
        for ax in axes:
            ax.grid(alpha=.25)
            ax.legend(fontsize=8)
        fig.savefig(root/"reports/alns_search.pdf")
        fig.savefig(root/"reports/alns_search.png",dpi=300)


if __name__=="__main__":
    main()
