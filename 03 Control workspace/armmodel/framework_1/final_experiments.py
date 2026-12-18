"""Run the staged visual experiment and final diagnostics."""
import subprocess
import sys
from framework_1.oracle import ROOT


def main():
    tasks=[("train","--mode","contact_supervised"),
           ("evaluate","--run","contact_supervised","--paired"),
           ("train_vision_probabilistic",), ("evaluate_physics_baselines",)]
    tasks += [("contact_diagnostics","--run",name) for name in
              ("constrained","constrained_adaptive","coupled","contact_supervised")]
    tasks += [("latency","--run",name) for name in ("residual","closed_loop","rigidformer_adapter")]
    tasks += [("latency_concurrent",),("summarize",),("summarize_alns",),("figures",)]
    for task in tasks:
        subprocess.run([sys.executable,"-m","framework_1."+task[0],*task[1:]],cwd=ROOT,check=True)


if __name__=="__main__":
    main()
