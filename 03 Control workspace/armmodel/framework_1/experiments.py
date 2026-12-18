"""Run remaining matched experiments and held-out evaluation in order."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run([sys.executable,"-m",*args],cwd=ROOT,check=True)


def main():
    history=ROOT/"framework_1/runs/physical/history.json"
    deadline=time.monotonic()+3600
    while not history.exists() or len(json.loads(history.read_text()))<20:
        if time.monotonic()>deadline:
            raise TimeoutError("Physical training did not finish")
        time.sleep(10)
    run("framework_1.train","--mode","constrained")
    run("framework_1.train","--mode","constrained","--adaptive")
    for name in ("direct","physical","constrained","constrained_adaptive"):
        run("framework_1.evaluate","--run",name)


if __name__=="__main__":
    main()
