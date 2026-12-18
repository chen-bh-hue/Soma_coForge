"""Run the residual baseline after the main experiments and produce figures."""
import time
import subprocess
import sys
from framework_1.oracle import ROOT


def main():
    base=ROOT/"framework_1"
    while not (base/"runs/vision/test.json").exists() or len(__import__("json").loads((base/"runs/vision/history.json").read_text()))<20:
        time.sleep(15)
    for arguments in (("framework_1.train","--mode","residual"),
                      ("framework_1.evaluate","--run","residual"),
                      ("framework_1.figures",)):
        subprocess.run([sys.executable,"-m",*arguments],cwd=ROOT,check=True)


if __name__=="__main__":
    main()
