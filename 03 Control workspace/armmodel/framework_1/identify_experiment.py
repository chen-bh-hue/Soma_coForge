"""Train the unknown-inertia model after the matched comparisons."""
import subprocess
import sys
import time
from framework_1.oracle import ROOT


def main():
    while not (ROOT/"framework_1/runs/constrained_adaptive_seed44/test.json").exists():
        time.sleep(15)
    for args in (("framework_1.train","--mode","identified"),
                 ("framework_1.evaluate","--run","identified")):
        subprocess.run([sys.executable,"-m",*args],cwd=ROOT,check=True)


if __name__=="__main__":
    main()
