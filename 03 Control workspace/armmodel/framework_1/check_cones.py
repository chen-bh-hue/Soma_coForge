"""Check predicted local friction cones on held-out data."""
import json
import torch
from torch.utils.data import DataLoader
from framework_1.model import SourceModel
from framework_1.train import collate, subset
from framework_1.oracle import ROOT


def main():
    torch.set_num_threads(1)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folder=ROOT/"framework_1/runs/constrained"
    checkpoint=torch.load(folder/"best.pt",map_location=device,weights_only=False)
    model=SourceModel("constrained").to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    maximum=torch.zeros(3,device=device)
    def check(module,inputs,output):
        wrench,n,arm,mu=module.forward(inputs[0],return_geometry=True)
        j=wrench[...,:3]
        normal=(j*n).sum(-1,keepdim=True)
        tangent=(j-normal*n).norm(dim=-1,keepdim=True)
        maximum[0]=torch.maximum(maximum[0],(-normal).clamp_min(0).max())
        maximum[1]=torch.maximum(maximum[1],(tangent-mu*normal).clamp_min(0).max())
        raw=module.output(inputs[0]).reshape(*inputs[0].shape[:-1],5,14)
        twist=.01*torch.nn.functional.softplus(raw[...,8:9])
        local=wrench[...,3:]-torch.cross(arm,j,dim=-1)
        torsion=(local*n).sum(-1,keepdim=True).abs()
        excess=((tangent/mu.clamp_min(1e-8)).square()+(torsion/twist.clamp_min(1e-8)).square()).sqrt()-normal
        maximum[2]=torch.maximum(maximum[2],excess.clamp_min(0).max())
    handle=model.contact_head.register_forward_hook(check)
    count=0
    with torch.no_grad():
        for batch in DataLoader(subset("test",4096,44),batch_size=128,collate_fn=collate):
            batch={k:v.to(device) for k,v in batch.items()}
            model(batch)
            count+=len(batch["target"])
    handle.remove()
    result=dict(windows=count,max_negative_normal_Ns=float(maximum[0]),
                max_friction_excess_Ns=float(maximum[1]),max_combined_cone_excess_Ns=float(maximum[2]),
                scope="Predicted local equivalent contact patches; excludes true geometric penetration and complementarity.")
    (folder/"cone_test.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    main()
