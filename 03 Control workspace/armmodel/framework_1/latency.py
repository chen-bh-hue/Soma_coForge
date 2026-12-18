"""Measure single-window model latency with synchronized GPU execution."""
import argparse
import json
import time
import platform
import numpy as np
import torch
from framework_1.data import SourceDataset
from framework_1.model import SourceModel
from framework_1.train import collate
from framework_1.oracle import ROOT


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",default="residual")
    parser.add_argument("--repetitions",type=int,default=300)
    args=parser.parse_args()
    folder=ROOT/"framework_1/runs"/args.run
    checkpoint=torch.load(folder/"best.pt",map_location="cpu",weights_only=False)
    sample=collate([SourceDataset("test")[1000]])
    results={}
    for name in ("cpu","cuda"):
        if name=="cuda" and not torch.cuda.is_available():
            continue
        torch.set_num_threads(1)
        if checkpoint["config"]["mode"]=="rigidformer_adapter":
            from framework_1.rigidformer_adapter import RigidFormerAdapter
            model=RigidFormerAdapter().to(name)
        else:
            model=SourceModel(checkpoint["config"]["mode"]).to(name)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        batch={k:v.to(name) for k,v in sample.items()}
        times=[]
        with torch.no_grad():
            for i in range(args.repetitions+50):
                if name=="cuda":
                    torch.cuda.synchronize()
                start=time.perf_counter()
                model(batch)
                if name=="cuda":
                    torch.cuda.synchronize()
                if i>=50:
                    times.append((time.perf_counter()-start)*1000)
        results[name]=dict(mean_ms=float(np.mean(times)),p50_ms=float(np.percentile(times,50)),
                           p95_ms=float(np.percentile(times,95)),p99_ms=float(np.percentile(times,99)),
                           over_4ms_fraction=float(np.mean(np.array(times)>4)),
                           deadline_miss_fraction=float(np.mean(np.array(times)>5)))
    results["measurement"]={"batch_size":1,"warmup":50,"repetitions":args.repetitions,
        "torch":torch.__version__,"platform":platform.platform(),
        "gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "scope":"Preloaded input and model; excludes loading, transfer, and concurrent vision."}
    (folder/"latency.json").write_text(json.dumps(results,indent=2))
    print(results)


if __name__=="__main__":
    main()
