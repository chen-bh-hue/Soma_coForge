"""Evaluate differentiable identification on the controlled density data."""
import json
import numpy as np
import torch
from framework_1.property_encoder import identify_properties
from framework_1.oracle import ROOT


def main():
    torch.set_num_threads(1)
    folder=ROOT/"framework_1/identification_data"
    result={}
    for split in ("train","validation","test"):
        with np.load(folder/(split+".npz")) as d:
            tensors=[torch.from_numpy(d[k][:,:21] if k in ("rotation","velocity") else d[k][:,:20]).double() for k in
                     ("rotation","velocity","impulse","angular_impulse")]
            mass,inertia,valid=identify_properties(*tensors,ridge=1e-18)
            truth_mass=torch.from_numpy(d["mass"]).double()
            truth_inertia=torch.from_numpy(d["inertia"]).double()
            result[split]=dict(examples=len(mass),observable_fraction=float(valid.double().mean()),
                relative_mass_error=float(((mass[:,0]-truth_mass).abs()/truth_mass).mean()),
                relative_inertia_error=float(((inertia-truth_inertia).flatten(1).norm(dim=1)/
                                             truth_inertia.flatten(1).norm(dim=1)).mean()))
    (folder/"differentiable_audit.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    main()

