"""Train the action-conditioned model on controlled simulation branches."""
import json
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from torch.nn import functional as F
from framework_1.data import SourceDataset
from framework_1.model import SourceModel
from framework_1.train import collate
from framework_1.oracle import ROOT


class Branches(Dataset):
    def __init__(self,split):
        self.base=SourceDataset(split)
        self.branch=np.load(ROOT/"framework_1/branches"/(split+".npz"))

    def __len__(self):
        return len(self.branch["indices"])

    def __getitem__(self,index):
        sample=self.base[int(self.branch["indices"][index])]
        sample["plan"]=self.branch["plans"][index]
        target=self.branch["targets"][index]
        velocity=target[:,6:12]
        acceleration=np.diff(np.concatenate((np.zeros((1,6),np.float32),velocity)),axis=0)/.005
        sample["target"]=np.concatenate((target,acceleration-sample["object_history"][-1,13:19]),axis=-1)
        return sample


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=SourceModel("action").to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
    loaders={s:DataLoader(Branches(s),batch_size=32,shuffle=s=="train",
                           collate_fn=lambda items: {**collate(items),"plan":torch.from_numpy(np.stack([x["plan"] for x in items]))})
             for s in ("train","validation","test")}
    scale=torch.tensor(np.repeat([.02,.05,.5,1.,30.,1000.],3),device=device)
    folder=ROOT/"framework_1/runs/action"
    folder.mkdir(parents=True,exist_ok=True)
    best=float("inf")
    history=[]
    for epoch in range(100):
        result={}
        for split in ("train","validation"):
            model.train(split=="train")
            losses=[]
            with torch.set_grad_enabled(split=="train"):
                for batch in loaders[split]:
                    batch={k:v.to(device) for k,v in batch.items()}
                    prediction,_=model(batch)
                    loss=F.smooth_l1_loss(prediction/scale,batch["target"]/scale)
                    if split=="train":
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                        optimizer.step()
                    losses.append(float(loss.detach()))
            result[split]=float(np.mean(losses))
        history.append(result)
        if result["validation"]<best:
            best=result["validation"]
            torch.save(model.state_dict(),folder/"best.pt")
    model.load_state_dict(torch.load(folder/"best.pt",weights_only=True))
    model.eval()
    errors=[]
    with torch.no_grad():
        for batch in loaders["test"]:
            batch={k:v.to(device) for k,v in batch.items()}
            prediction,_=model(batch)
            errors.append((prediction-batch["target"]).abs().mean().item())
    (folder/"history.json").write_text(json.dumps(history,indent=2))
    (folder/"test.json").write_text(json.dumps(dict(mean_absolute_component_error=float(np.mean(errors))),indent=2))


if __name__=="__main__":
    main()
