"""Train and evaluate the RigidFormer component adaptation on matched windows."""
import argparse
import json
import time
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from framework_1.rigidformer_adapter import RigidFormerAdapter
from framework_1.train import subset,collate
from framework_1.evaluate import GroupedDataset,grouped_collate
from framework_1.oracle import ROOT


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--epochs",type=int,default=20)
    parser.add_argument("--windows",type=int,default=32768)
    parser.add_argument("--validation",type=int,default=4096)
    args=parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folder=ROOT/"framework_1/runs/rigidformer_adapter"
    folder.mkdir(exist_ok=True,parents=True)
    model=RigidFormerAdapter().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
    scale=torch.tensor([.02]*3+[.05]*3+[.5]*3+[1.]*3+[30.]*3+[1000.]*3,device=device)
    loaders=[DataLoader(subset(split,n,seed),batch_size=128,shuffle=(split=="train"),collate_fn=collate)
             for split,n,seed in (("train",args.windows,42),("validation",args.validation,43))]
    best=float("inf")
    history=[]
    for epoch in range(args.epochs):
        start=time.perf_counter()
        record={"epoch":epoch+1}
        for name,loader in zip(("train","validation"),loaders):
            training=name=="train"
            model.train(training)
            total=0.
            count=0
            with torch.set_grad_enabled(training):
                for batch in loader:
                    batch={k:v.to(device) for k,v in batch.items()}
                    prediction=model(batch)
                    loss=F.smooth_l1_loss(prediction/scale,batch["target"]/scale)
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                        optimizer.step()
                    total+=float(loss.detach())*len(prediction)
                    count+=len(prediction)
            record[name]=total/count
        record["seconds"]=time.perf_counter()-start
        history.append(record)
        state=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch+1,
                   config=dict(mode="rigidformer_adapter",seed=42,**vars(args)))
        torch.save(state,folder/"last.pt")
        if record["validation"]<best:
            best=record["validation"]
            torch.save(state,folder/"best.pt")
        (folder/"history.json").write_text(json.dumps(history,indent=2))
        print(epoch+1,record,flush=True)
    checkpoint=torch.load(folder/"best.pt",map_location=device,weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    totals=torch.zeros(5,6,device=device)
    groups={}
    episodes={}
    count=0
    start=time.perf_counter()
    with torch.no_grad():
        for batch,names in DataLoader(GroupedDataset("test"),batch_size=128,collate_fn=grouped_collate):
            batch={k:v.to(device) for k,v in batch.items()}
            prediction=model(batch)
            errors=(prediction-batch["target"]).reshape(-1,5,6,3).norm(dim=-1)
            totals+=errors.sum(0)
            for group in set(n[0] for n in names):
                ids=[i for i,n in enumerate(names) if n[0]==group]
                if group not in groups:
                    groups[group]=[torch.zeros(5,6,device=device),0]
                groups[group][0]+=errors[ids].sum(0)
                groups[group][1]+=len(ids)
            for (_,episode),value in zip(names,errors[:,-1,0].cpu().tolist()):
                if episode not in episodes:episodes[episode]=[0.,0]
                episodes[episode][0]+=value
                episodes[episode][1]+=1
            count+=len(prediction)
    result=dict(windows=count,errors_si=(totals/count).cpu().tolist(),seconds=time.perf_counter()-start,
                checkpoint_epoch=checkpoint["epoch"],
                by_batch={k:dict(windows=n,errors_si=(v/n).cpu().tolist()) for k,(v,n) in groups.items()},
                by_episode_25ms_position_m={k:dict(mean=v/n,windows=n) for k,(v,n) in episodes.items()})
    (folder/"test.json").write_text(json.dumps(result,indent=2))
    print("test",count,result["errors_si"][-1],flush=True)


if __name__=="__main__":
    main()
