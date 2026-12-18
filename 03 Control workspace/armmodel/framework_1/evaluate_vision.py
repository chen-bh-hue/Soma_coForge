"""Evaluate visual state and absolute future position on the fixed test subset."""
import json
import torch
from torch.utils.data import DataLoader
from framework_1.vision_cache import CachedVisual
from framework_1.vision_model import VisualModel
from framework_1.oracle import ROOT


def main():
    torch.set_num_threads(2)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folder=ROOT/"framework_1/runs/vision"
    model=VisualModel().to(device)
    model.load_state_dict(torch.load(folder/"best.pt",map_location=device,weights_only=True))
    model.eval()
    current=torch.zeros(3,device=device)
    future=torch.zeros(5,device=device)
    n=0
    with torch.no_grad():
        for batch in DataLoader(CachedVisual("test",2048,42),batch_size=32):
            batch={k:v.to(device) for k,v in batch.items()}
            state,delta=model(batch)
            truth=batch["state"]
            angle=2*torch.acos((state[:,3:7]*truth[:,3:7]).sum(-1).abs().clamp(max=1))
            current+=torch.stack(((state[:,:3]-truth[:,:3]).norm(dim=-1).sum(),angle.sum(),
                                  (state[:,7:10]-truth[:,7:10]).norm(dim=-1).sum()))
            future+=((state[:,None,:3]+delta[:,:,:3])-(truth[:,None,:3]+batch["target"][:,:,:3])).norm(dim=-1).sum(0)
            n+=len(state)
    result=dict(windows=n,current_position_m=float(current[0]/n),current_rotation_rad=float(current[1]/n),
                current_velocity_m_s=float(current[2]/n),future_absolute_position_m=(future/n).cpu().tolist())
    (folder/"absolute_test.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    main()
