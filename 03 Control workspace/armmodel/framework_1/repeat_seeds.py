"""Repeat the constrained and adaptive comparison across training seeds."""
import subprocess
import sys
import time
from framework_1.oracle import ROOT


def main():
    while not (ROOT/"framework_1/runs/constrained_cyclic/test.json").exists():
        time.sleep(15)
    for seed in (43,44):
        for adaptive in (False,True):
            args=["framework_1.train","--mode","constrained","--seed",str(seed)]
            if adaptive:
                args.append("--adaptive")
            subprocess.run([sys.executable,"-m",*args],cwd=ROOT,check=True)
            name="constrained"+("_adaptive" if adaptive else "")+"_seed"+str(seed)
            subprocess.run([sys.executable,"-m","framework_1.evaluate","--run",name],cwd=ROOT,check=True)


if __name__=="__main__":
    main()
