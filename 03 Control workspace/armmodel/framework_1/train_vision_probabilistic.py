"""Train segmentation, frozen dynamics, then joint visual prediction."""
import json
import time
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from framework_1.vision_model import VisualModel
from framework_1.vision_probabilistic import MaskVisual,ProbabilisticVisual
from framework_1.oracle import ROOT


def objective(model,batch,stage):
    state,future,mask,log_sigma=model(batch)
    truth=batch["state"]
    rotation=1-(state[:,3:7]*truth[:,3:7]).sum(-1).square()
    current=(F.smooth_l1_loss(state[:,:3]*10,truth[:,:3]*10)+rotation.mean()
             +F.smooth_l1_loss(state[:,7:]/3,truth[:,7:]/3))
    prediction=F.smooth_l1_loss(future*10,batch["target"]*10)
    labels=batch["mask"]
    probability=mask.sigmoid()
    dice=1-(2*(probability*labels).sum((1,2,3))+1)/(probability.sum((1,2,3))+labels.sum((1,2,3))+1)
    segmentation=F.binary_cross_entropy_with_logits(mask,labels)+dice.mean()
    estimated=torch.cat((state[:,None,:3],state[:,None,:3]+future[:,:,:3]),dim=1)
    actual=torch.cat((truth[:,None,:3],truth[:,None,:3]+batch["target"][:,:,:3]),dim=1)
    nll=(.5*((estimated-actual).detach()*torch.exp(-log_sigma)).square()+log_sigma).mean()
    if stage=="perception":
        loss=current+segmentation+.05*nll
    elif stage=="dynamics":
        loss=prediction+.05*nll
    else:
        loss=current+prediction+segmentation+.05*nll
    return loss,(state,future,mask,log_sigma)


def configure(model,stage):
    for name,p in model.named_parameters():
        dynamics=name.startswith(("future.","properties."))
        if stage=="perception":
            p.requires_grad_(not dynamics)
        elif stage=="dynamics":
            p.requires_grad_(dynamics or name.startswith("uncertainty."))
        else:
            p.requires_grad_(True)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders={split:DataLoader(MaskVisual(split,n),batch_size=32,shuffle=split=="train")
             for split,n in (("train",8192),("validation",2048),("test",2048))}
    model=ProbabilisticVisual().to(device)
    prior=torch.load(ROOT/"framework_1/runs/vision/best.pt",map_location=device,weights_only=True)
    model.load_state_dict(prior,strict=False)
    folder=ROOT/"framework_1/runs/vision_probabilistic"
    folder.mkdir(exist_ok=True,parents=True)
    history=[]
    best=float("inf")
    for stage,epochs in (("perception",4),("dynamics",4),("joint",12)):
        configure(model,stage)
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0003)
        for epoch in range(epochs):
            start=time.perf_counter()
            record=dict(stage=stage,epoch=epoch+1)
            for split in ("train","validation"):
                training=split=="train"
                model.train(training)
                total=0.
                n=0
                with torch.set_grad_enabled(training):
                    for batch in loaders[split]:
                        batch={k:v.to(device) for k,v in batch.items()}
                        loss,_=objective(model,batch,stage)
                        if training:
                            opt.zero_grad(set_to_none=True)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                            opt.step()
                        total+=float(loss.detach())*len(batch["state"])
                        n+=len(batch["state"])
                record[split]=total/n
            record["seconds"]=time.perf_counter()-start
            history.append(record)
            torch.save(model.state_dict(),folder/"last.pt")
            if stage=="joint" and record["validation"]<best:
                best=record["validation"]
                torch.save(model.state_dict(),folder/"best.pt")
            (folder/"history.json").write_text(json.dumps(history,indent=2))
            print(stage,epoch+1,record["validation"],flush=True)
    model.load_state_dict(torch.load(folder/"best.pt",weights_only=True))
    model.eval()
    errors=torch.zeros(6,device=device)
    coverage=torch.zeros(6,device=device)
    iou=torch.zeros((),device=device)
    count=0
    by_visibility={name:[0.,0.,0] for name in ("visible","hidden")}
    with torch.no_grad():
        for batch in loaders["test"]:
            batch={k:v.to(device) for k,v in batch.items()}
            state,future,mask,log_sigma=model(batch)
            pred=torch.cat((state[:,None,:3],state[:,None,:3]+future[:,:,:3]),dim=1)
            truth=torch.cat((batch["state"][:,None,:3],
                             batch["state"][:,None,:3]+batch["target"][:,:,:3]),dim=1)
            distance=(pred-truth).norm(dim=-1)
            errors+=distance.sum(0)
            coverage+=(((pred-truth).abs()<=1.645*log_sigma.exp()).float().mean(-1)).sum(0)
            p=mask[:,-1]>0
            t=batch["mask"][:,-1]>0
            overlap=((p&t).sum((1,2))+1)/((p|t).sum((1,2))+1)
            iou+=overlap.sum()
            visible=t.flatten(1).any(1)
            for name,sel in (("visible",visible),("hidden",~visible)):
                by_visibility[name][0]+=float(distance[sel,0].sum())
                by_visibility[name][1]+=float(distance[sel,-1].sum())
                by_visibility[name][2]+=int(sel.sum())
            count+=len(state)
    result=dict(windows=count,position_m=(errors/count).cpu().tolist(),
        marginal_90pct_coverage=(coverage/count).cpu().tolist(),mean_mask_iou=float(iou/count),
        visibility={k:dict(windows=n,current_m=a/max(n,1),future_25ms_m=b/max(n,1))
                    for k,(a,b,n) in by_visibility.items()})
    (folder/"test.json").write_text(json.dumps(result,indent=2))
    print(result,flush=True)


if __name__=="__main__":
    main()
