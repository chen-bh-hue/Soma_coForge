"""Plot matched validation curves and test forecast errors."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from framework_1.oracle import ROOT


def main():
    root=ROOT/"framework_1"
    plt.rcParams.update({"font.family":"serif","font.size":9,"axes.spines.top":False,
                         "axes.spines.right":False,"pdf.fonttype":42})
    fig,axes=plt.subplots(1,2,figsize=(9,3.7),layout="constrained")
    names=("direct","residual","physical","constrained","constrained_adaptive","coupled",
           "closed_loop","contact_supervised","rigidformer_adapter")
    labels=("Direct","Residual","Impulse","Constrained","Adaptive","Coupled",
            "Closed loop","Contact supervised","RigidFormer adapter")
    colors=("#0072B2","#D55E00","#009E73","#CC79A7","#E69F00","#56B4E9","#882255","#44AA99","#333333")
    for name,label,color in zip(names,labels,colors):
        folder=root/"runs"/name
        if not (folder/"test.json").exists():
            continue
        history=json.loads((folder/"history.json").read_text())
        test=json.loads((folder/"test.json").read_text())
        axes[0].plot([x["epoch"] for x in history],[x["validation"] for x in history],label=label,color=color)
        axes[1].plot(np.arange(1,6)*5,np.asarray(test["errors_si"])[:,0]*1000,marker="o",ms=3,label=label,color=color)
    axes[0].set(xlabel="Epoch",ylabel="Validation objective")
    axes[1].set(xlabel="Forecast horizon (ms)",ylabel="Position error (mm)")
    for label,ax in zip(("(a)","(b)"),axes):
        ax.grid(axis="y",alpha=.2)
        ax.text(-.12,1.03,label,transform=ax.transAxes,fontweight="bold")
    axes[1].legend(fontsize=6.5,frameon=False,loc="best",ncol=2)
    fig.savefig(root/"reports/comparison.pdf")
    fig.savefig(root/"reports/comparison.png",dpi=300)


if __name__=="__main__":
    main()

