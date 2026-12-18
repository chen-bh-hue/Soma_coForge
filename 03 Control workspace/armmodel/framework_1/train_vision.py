"""Train visual state estimation and physically integrated future motion."""
import argparse
import json
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,Subset
from framework_1.vision_model import VisualDataset,VisualModel
from framework_1.oracle import ROOT
from framework_1.vision_cache import CachedVisual


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--windows",type=int,default=8192)
    parser.add_argument("--epochs",type=int,default=20)
    parser.add_argument("--geometry",action="store_true")
    args=parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng=np.random.default_rng(42)
    loaders={}
    for split in ("train","validation","test"):
        limit=args.windows if split=="train" else min(args.windows,2048)
        ds=CachedVisual(split,limit,42)
        loaders[split]=DataLoader(ds,batch_size=32,shuffle=split=="train")
    model=VisualModel(args.geometry).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
    folder=ROOT/"framework_1/runs"/("vision_geometry" if args.geometry else "vision")
    folder.mkdir(parents=True,exist_ok=True)
    history=[]
    best=float("inf")
    for epoch in range(args.epochs):
        record={}
        for split in ("train","validation"):
            model.train(split=="train")
            losses=[]
            with torch.set_grad_enabled(split=="train"):
                for batch in loaders[split]:
                    batch={k:v.to(device) for k,v in batch.items()}
                    state,future=model(batch)
                    truth=batch["state"]
                    rotation_loss=1-(state[:,3:7]*truth[:,3:7]).sum(-1).square()
                    loss=(F.smooth_l1_loss(state[:,:3]*10,truth[:,:3]*10)+rotation_loss.mean()
                          +F.smooth_l1_loss(state[:,7:]/3,truth[:,7:]/3)
                          +F.smooth_l1_loss(future*10,batch["target"]*10))
                    if split=="train":
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                        optimizer.step()
                    losses.append(float(loss.detach()))
            record[split]=float(np.mean(losses))
        history.append(record)
        if record["validation"]<best:
            best=record["validation"]
            torch.save(model.state_dict(),folder/"best.pt")
        (folder/"history.json").write_text(json.dumps(history,indent=2))
        print(epoch+1,record,flush=True)
    model.load_state_dict(torch.load(folder/"best.pt",weights_only=True))
    model.eval()
    errors=[]
    absolute=[]
    with torch.no_grad():
        for batch in loaders["test"]:
            batch={k:v.to(device) for k,v in batch.items()}
            state,future=model(batch)
            absolute.append((state[:,None,:3]+future[:,:,:3]-batch["state"][:,None,:3]-batch["target"][:,:,:3]).norm(dim=-1).mean(0).cpu().tolist())
            errors.append([float((state[:,:3]-batch["state"][:,:3]).norm(dim=-1).mean()),
                           float((future[:,:,:3]-batch["target"][:,:,:3]).norm(dim=-1).mean())])
    (folder/"test.json").write_text(json.dumps(dict(position_errors_m=np.mean(errors,axis=0).tolist(),future_absolute_position_m=np.mean(absolute,axis=0).tolist()),indent=2))


if __name__=="__main__":
    main()
