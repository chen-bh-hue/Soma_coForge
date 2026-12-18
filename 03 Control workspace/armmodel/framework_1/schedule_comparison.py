"""Evaluate random and cyclic operator selection at matched search budgets."""
import subprocess
import sys
import time
from framework_1.oracle import ROOT


def main():
    while not (ROOT/"framework_1/reports/comparison.pdf").exists():
        time.sleep(15)
    for schedule in ("random","cyclic"):
        for args in (("framework_1.train","--mode","constrained","--adaptive","--schedule",schedule),
                     ("framework_1.evaluate","--run","constrained_"+schedule)):
            subprocess.run([sys.executable,"-m",*args],cwd=ROOT,check=True)
    subprocess.run([sys.executable,"-m","framework_1.figures"],cwd=ROOT,check=True)


if __name__=="__main__":
    main()
