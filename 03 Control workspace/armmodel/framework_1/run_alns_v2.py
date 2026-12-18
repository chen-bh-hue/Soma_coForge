"""Run and evaluate the matched blockwise search across three seeds."""
import subprocess
import sys
from framework_1.oracle import ROOT


def main():
    for seed in (42,43,44):
        subprocess.run([sys.executable,"-m","framework_1.alns_v2","--seed",str(seed)],cwd=ROOT,check=True)
        for mode in ("global","random","cyclic","adaptive"):
            name=f"alns_v2_{mode}_seed{seed}"
            subprocess.run([sys.executable,"-m","framework_1.evaluate","--run",name,"--paired"],cwd=ROOT,check=True)


if __name__=="__main__":
    main()
