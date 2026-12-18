"""Evaluate free rigid motion and measured-impulse integration."""
import json
import time
import torch
from torch.utils.data import DataLoader
from framework_1.model import SourceModel
from framework_1.evaluate import GroupedDataset,grouped_collate
from framework_1.oracle import ROOT


def main():
    torch.set_num_threads(2)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=SourceModel("physical").to(device).eval()
    totals=torch.zeros(2,5,6,device=device)
    groups={}
    count=0
    start=time.perf_counter()
    with torch.no_grad():
        for batch,names in DataLoader(GroupedDataset("test"),batch_size=128,collate_fn=grouped_collate):
            batch={k:v.to(device) for k,v in batch.items()}
            impulse=batch["source_impulse"]
            predictions=[model.rollout(batch,torch.zeros_like(impulse)),model.rollout(batch,impulse)]
            errors=torch.stack([(p-batch["target"]).reshape(-1,5,6,3).norm(dim=-1) for p in predictions])
            totals+=errors.sum(1)
            for group in set(n[0] for n in names):
                ids=[i for i,n in enumerate(names) if n[0]==group]
                if group not in groups:
                    groups[group]=[torch.zeros_like(totals),0]
                groups[group][0]+=errors[:,ids].sum(1)
                groups[group][1]+=len(ids)
            count+=len(names)
    result=dict(windows=count,seconds=time.perf_counter()-start,
        note="Measured impulses use midpoint timing and omit drag; this is an oracle diagnostic, not a deployable predictor.",
        models={})
    for i,name in enumerate(("free_rigid","measured_impulse")):
        result["models"][name]=dict(errors_si=(totals[i]/count).cpu().tolist(),
            by_batch={k:dict(windows=n,errors_si=(v[i]/n).cpu().tolist()) for k,(v,n) in groups.items()})
    (ROOT/"framework_1/reports/physics_baselines.json").write_text(json.dumps(result,indent=2))
    print({k:v["errors_si"][-1][0] for k,v in result["models"].items()},flush=True)


if __name__=="__main__":
    main()
