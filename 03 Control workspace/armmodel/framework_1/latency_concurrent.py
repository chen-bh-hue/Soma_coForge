"""Measure dynamics latency with a 30 Hz visual workload on a separate CUDA stream."""
import json
import time
import numpy as np
import torch
from framework_1.model import SourceModel
from framework_1.train import collate
from framework_1.data import SourceDataset
from framework_1.vision_model import VisualModel
from framework_1.vision_cache import CachedVisual
from framework_1.oracle import ROOT


def main():
    folder=ROOT/"framework_1/reports"
    if not torch.cuda.is_available():
        (folder/"concurrent_latency.json").write_text(json.dumps({"available":False}))
        return
    torch.set_num_threads(1)
    device=torch.device("cuda")
    checkpoint=torch.load(ROOT/"framework_1/runs/residual/best.pt",map_location=device,weights_only=False)
    model=SourceModel(checkpoint["config"]["mode"]).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    vision=VisualModel().to(device).eval()
    vision.load_state_dict(torch.load(ROOT/"framework_1/runs/vision/best.pt",map_location=device,weights_only=True))
    sample={k:v.to(device) for k,v in collate([SourceDataset("test")[1000]]).items()}
    visual={k:v[None].to(device) for k,v in CachedVisual("test",2048,42)[0].items()}
    stream=torch.cuda.Stream()
    times=[]
    with torch.no_grad():
        for i in range(350):
            torch.cuda.synchronize()
            start=time.perf_counter()
            if i%6==0:
                with torch.cuda.stream(stream):
                    vision(visual)
            model(sample)
            torch.cuda.current_stream().synchronize()
            if i>=50:
                times.append((time.perf_counter()-start)*1000)
    torch.cuda.synchronize()
    result=dict(available=True,gpu=torch.cuda.get_device_name(),iterations=len(times),
        p50_ms=float(np.percentile(times,50)),p95_ms=float(np.percentile(times,95)),
        p99_ms=float(np.percentile(times,99)),over_4ms_fraction=float(np.mean(np.array(times)>4)),
        deadline_miss_fraction=float(np.mean(np.array(times)>5)),
        scope="Preloaded batch 1, visual inference every 6 dynamics calls; excludes acquisition and transfer.")
    (folder/"concurrent_latency.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    main()
