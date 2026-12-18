"""Evaluate a saved model on the held-out test windows."""
from bisect import bisect_right
from collections import defaultdict
import argparse
import json
import time
import torch
from torch.utils.data import DataLoader
from framework_1.data import SourceDataset
from framework_1.train import collate, subset
from framework_1.model import SourceModel
from framework_1.oracle import ROOT


class GroupedDataset(SourceDataset):
    def __getitem__(self,index):
        sample=super().__getitem__(index)
        ep=self.base.episodes[bisect_right(self.base._ends,index)]
        sample["group"]=ep["batch_id"]
        sample["episode"]=ep["episode_id"]
        return sample


def grouped_collate(items):
    return collate(items),[(item["group"],item["episode"]) for item in items]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",required=True)
    parser.add_argument("--windows",type=int,default=0)
    parser.add_argument("--paired",action="store_true",help="Save per-trajectory 25 ms position error")
    args=parser.parse_args()
    folder=ROOT/"framework_1/runs"/args.run
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    checkpoint=torch.load(folder/"best.pt",map_location=device,weights_only=False)
    model=SourceModel(checkpoint["config"]["mode"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    dataset=GroupedDataset("test")
    if args.windows:
        import numpy as np
        from torch.utils.data import Subset
        ids=np.random.default_rng(44).choice(len(dataset),min(args.windows,len(dataset)),replace=False)
        dataset=Subset(dataset,ids.tolist())
    loader=DataLoader(dataset,batch_size=128,collate_fn=grouped_collate)
    totals=torch.zeros(5,6,device=device)
    groups=defaultdict(lambda: [torch.zeros(5,6,device=device),0])
    count=0
    episodes=defaultdict(lambda: [0.,0])
    start=time.perf_counter()
    with torch.no_grad():
        for batch,names in loader:
            batch={k:v.to(device) for k,v in batch.items()}
            prediction,_=model(batch)
            errors=(prediction-batch["target"]).reshape(-1,5,6,3).norm(dim=-1)
            totals+=errors.sum(0)
            batches=[name[0] for name in names]
            for name in set(batches):
                selected=[i for i,n in enumerate(batches) if n==name]
                groups[name][0]+=errors[selected].sum(0)
                groups[name][1]+=len(selected)
            if args.paired:
                for (_,episode),value in zip(names,errors[:,-1,0].cpu().tolist()):
                    episodes[episode][0]+=value
                    episodes[episode][1]+=1
            count+=len(prediction)
    result=dict(windows=count,errors_si=(totals/count).cpu().tolist(),
                seconds=time.perf_counter()-start,checkpoint_epoch=checkpoint["epoch"],
                by_batch={name:dict(windows=n,errors_si=(value/n).cpu().tolist())
                          for name,(value,n) in groups.items()})
    if args.paired:
        result["by_episode_25ms_position_m"]={name:dict(mean=value/n,windows=n)
                                              for name,(value,n) in episodes.items()}
    (folder/"test.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(args.run,count,result["errors_si"][-1],flush=True)


if __name__=="__main__":
    main()
