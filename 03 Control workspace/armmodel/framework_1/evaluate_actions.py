"""Evaluate causal action branches with separate physical units."""
import json
import torch
from torch.utils.data import DataLoader
from framework_1.train_actions import Branches
from framework_1.train import collate
from framework_1.model import SourceModel
from framework_1.oracle import ROOT


def pack(items):
    return {**collate(items),"plan":torch.from_numpy(__import__("numpy").stack([x["plan"] for x in items]))}


def main():
    torch.set_num_threads(2)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folder=ROOT/"framework_1/runs/action"
    model=SourceModel("action").to(device)
    model.load_state_dict(torch.load(folder/"best.pt",map_location=device,weights_only=True))
    model.eval()
    total=torch.zeros(5,6,device=device)
    count=0
    with torch.no_grad():
        for batch in DataLoader(Branches("test"),batch_size=32,collate_fn=pack):
            batch={k:v.to(device) for k,v in batch.items()}
            prediction,_=model(batch)
            truth=batch["target"]
            # Acceleration estimates are available from adjacent velocity increments.
            total[:,:4]+=(prediction[:,:,:12]-truth[:,:,:12]).reshape(-1,5,4,3).norm(dim=-1).sum(0)
            count+=len(prediction)
    result=dict(windows=count,metrics=["position_m","rotation_vector_rad","velocity_m_s","angular_velocity_rad_s"],
                errors_si= (total[:,:4]/count).cpu().tolist())
    (folder/"test.json").write_text(json.dumps(result,indent=2))
    print(result["errors_si"][-1])


if __name__=="__main__":
    main()
