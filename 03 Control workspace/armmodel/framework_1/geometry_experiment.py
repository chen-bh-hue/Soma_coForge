"""Train the visual geometry comparison after identification."""
import subprocess
import sys
import time
from framework_1.oracle import ROOT


def main():
    while not (ROOT/"framework_1/runs/identified/test.json").exists():
        time.sleep(15)
    subprocess.run([sys.executable,"-m","framework_1.train_vision","--geometry"],cwd=ROOT,check=True)


if __name__=="__main__":
    main()
