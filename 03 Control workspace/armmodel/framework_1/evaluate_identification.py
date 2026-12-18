"""Measure estimated property error for the unknown-inertia run."""
import json
import torch
from torch.utils.data import DataLoader
from framework_1.model import SourceModel
from framework_1.train import collate, subset
from framework_1.oracle import ROOT


def main():
    torch.set_num_threads(1)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folder=ROOT/"framework_1/runs/identified"
    checkpoint=torch.load(folder/"best.pt",map_location=device,weights_only=False)
    model=SourceModel("identified").to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    errors=torch.zeros(2,device=device)
    count=0
    with torch.no_grad():
        for batch in DataLoader(subset("test",4096,44),batch_size=128,collate_fn=collate):
            batch={k:v.to(device) for k,v in batch.items()}
            model(batch)
            mass,inertia=model.estimated_properties
            errors[0]+=((mass-batch["mass"]).abs()/batch["mass"]).sum()
            errors[1]+=((inertia-batch["inertia"]).flatten(1).norm(dim=1)/
                        batch["inertia"].flatten(1).norm(dim=1)).sum()
            count+=len(mass)
    result=dict(windows=count,mean_relative_mass_error=float(errors[0]/count),
                mean_relative_inertia_error=float(errors[1]/count),
                note="Original trajectories have fixed properties per asset; see identification_data for controlled variations.")
    (folder/"property_test.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    main()
