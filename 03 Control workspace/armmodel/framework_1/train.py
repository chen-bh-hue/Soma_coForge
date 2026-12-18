"""Train matched direct and impulse-integrated models on fixed window subsets."""
import argparse
from pathlib import Path
import json
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from framework_1.data import SourceDataset
from framework_1.model import SourceModel
from framework_1.oracle import ROOT


KEYS=("object_history","object_points","gripper_history","gripper_present","environment_history",
      "environment_points","environment_point_mask","environment_present","gravity","mass","inertia",
      "source_impulse","target")


def collate(items):
    return {k:torch.from_numpy(np.stack([x[k][::8] if k.endswith("_points") else x[k] for x in items]))
            for k in KEYS}


def subset(split, limit, seed):
    dataset=SourceDataset(split)
    rng=np.random.default_rng(seed)
    indices=rng.choice(len(dataset),min(limit,len(dataset)),replace=False)
    return Subset(dataset,indices.tolist())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--epochs",type=int,default=20)
    parser.add_argument("--windows",type=int,default=32768)
    parser.add_argument("--validation",type=int,default=4096)
    parser.add_argument("--batch",type=int,default=128)
    parser.add_argument("--mode",choices=("direct","physical","constrained","coupled","residual","identified","closed_loop","contact_supervised"),required=True)
    parser.add_argument("--adaptive",action="store_true")
    parser.add_argument("--schedule",choices=("random","cyclic","adaptive"),default="adaptive")
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train=subset("train",args.windows,42)
    val=subset("validation",args.validation,43)
    loaders=[DataLoader(ds,batch_size=args.batch,shuffle=(i==0),collate_fn=collate)
             for i,ds in enumerate((train,val))]
    scale=torch.tensor(np.repeat([.02,.05,.5,1.,30.,1000.],3),dtype=torch.float32,device=device)
    model=SourceModel(args.mode).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
    folder=ROOT/"framework_1/runs"/(args.mode+("_"+args.schedule if args.adaptive else ""))
    if args.seed!=42:
        folder=folder.with_name(folder.name+"_seed"+str(args.seed))
    folder.mkdir(parents=True,exist_ok=True)
    from framework_1.adaptive import AdaptiveSearch
    search=AdaptiveSearch(seed=args.seed,strategy=args.schedule)
    history=[]
    best=float("inf")
    for epoch in range(args.epochs):
        start=time.perf_counter()
        record={"epoch":epoch+1}
        for phase,loader in zip(("train","validation"),loaders):
            training=phase=="train"
            model.train(training)
            total=0.
            count=0
            metrics=torch.zeros(5,6,device=device)
            with torch.set_grad_enabled(training):
                for batch in loader:
                    batch={k:v.to(device) for k,v in batch.items()}
                    predicted,impulse=model(batch)
                    loss=F.smooth_l1_loss(predicted/scale,batch["target"]/scale)
                    loss=loss+.2*F.smooth_l1_loss(impulse/impulse.new_tensor([.01]*3+[.0005]*3),
                                                  batch["source_impulse"]/impulse.new_tensor([.01]*3+[.0005]*3))
                    if args.mode in ("contact_supervised","closed_loop"):
                        logits=(model.last_gate_logits if args.mode=="closed_loop" else
                                model.contact_head.contact_logits.transpose(1,2))
                        labels=(batch["source_impulse"][...,:3].norm(dim=-1)>1e-5).float()
                        valid=torch.cat((batch["gripper_present"][:,-1].repeat_interleave(2,dim=-1),
                                         batch["environment_present"][:,-1,None]),dim=-1)[:,None].expand_as(labels)
                        positives=(labels*valid).sum()
                        weight=((valid.sum()-positives)/positives.clamp_min(1)).clamp(1,20)
                        bce=F.binary_cross_entropy_with_logits(logits,labels,pos_weight=weight,reduction="none")
                        loss=loss+.1*(bce*valid).sum()/valid.sum().clamp_min(1)
                    if args.mode=="identified":
                        mass,inertia=model.estimated_properties
                        loss=loss+.1*F.smooth_l1_loss(mass/.1,batch["mass"]/.1)
                        loss=loss+.1*F.smooth_l1_loss(inertia/.0001,batch["inertia"]/.0001)
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                        optimizer.step()
                    total+=float(loss.detach())*len(predicted)
                    count+=len(predicted)
                    metrics+=(predicted.detach()-batch["target"]).reshape(-1,5,6,3).norm(dim=-1).sum(0)
            record[phase]=total/count
            if not training:
                record["validation_errors_si"]=(metrics/count).cpu().tolist()
        if args.adaptive:
            def device_batch(batch):
                return {k:v.to(device) for k,v in batch.items()}
            repair=[]
            for batch in loaders[0]:
                repair.append(device_batch(batch))
                if len(repair)==20:
                    break
            acceptance=DataLoader(subset("train",256,987),batch_size=args.batch,collate_fn=collate)
            scores=[device_batch(batch) for batch in acceptance]
            record["operator"]=search.step(model,optimizer,repair,scores,scale)
            (folder/"operators.json").write_text(json.dumps(search.history,indent=2))
        record["seconds"]=time.perf_counter()-start
        history.append(record)
        state={"model":model.state_dict(),"optimizer":optimizer.state_dict(),"epoch":epoch+1,
               "config":vars(args),"history":history}
        torch.save(state,folder/"last.pt")
        if record["validation"]<best:
            best=record["validation"]
            torch.save(state,folder/"best.pt")
        (folder/"history.json").write_text(json.dumps(history,indent=2),encoding="utf8")
        print(args.mode,epoch+1,record["train"],record["validation"],flush=True)


if __name__=="__main__":
    main()
