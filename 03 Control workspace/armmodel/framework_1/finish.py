"""Complete coupled-contact and visual experiments after existing runs."""
from pathlib import Path
import subprocess
import sys
import time
from framework_1.oracle import ROOT


def main():
    base=ROOT/"framework_1"
    while not (base/"runs/constrained_adaptive/test.json").exists():
        time.sleep(15)
    def run(*args):
        subprocess.run([sys.executable,"-m",*args],cwd=ROOT,check=True)
    run("framework_1.train","--mode","coupled")
    run("framework_1.evaluate","--run","coupled")
    while sum(1 for _ in (base/"vision").rglob("*.npz"))<4700:
        time.sleep(15)
    run("framework_1.train_vision")


if __name__=="__main__":
    main()
