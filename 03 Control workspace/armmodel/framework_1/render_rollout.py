"""Render complete long-horizon comparisons with a shared MuJoCo camera."""
import json
import numpy as np
from framework_1.rollout import OUT
from framework_1.compare_gifs import render
def main():
    for i,row in enumerate(json.loads((OUT/'manifest.json').read_text('utf8'))):
        path=OUT/row['gif']
        with np.load(path.with_suffix('.npz')) as d:
            render(row,path,d['prediction'],d['truth'],recursive=True)
        print(i+1,path.name,flush=True)
if __name__=='__main__':main()
