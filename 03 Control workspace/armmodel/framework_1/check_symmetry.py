"""Regression tests for source permutations and rigid-body integration."""
import torch
from framework_1.physics import integrate, rotation_increment
from framework_1.model import SourceModel
from framework_1.train import collate
from framework_1.data import SourceDataset


def main():
    torch.manual_seed(8)
    torch.set_num_threads(1)
    dtype=torch.float64
    count=12
    q=rotation_increment(torch.randn(count,3,dtype=dtype))
    r=rotation_increment(torch.randn(count,3,dtype=dtype))
    inertia=torch.diag(torch.tensor([.02,.03,.04],dtype=dtype)).expand(count,3,3)
    p,v,L,g,j,k=[torch.randn(count,3,dtype=dtype) for _ in range(6)]
    mass=torch.full((count,1),2.,dtype=dtype)
    rotate=lambda x:(q@x[...,None])[...,0]
    a=integrate(p,r,v,L,mass,inertia,g,j,k,.0025*j)
    b=integrate(rotate(p),q@r,rotate(v),rotate(L),mass,inertia,
                rotate(g),rotate(j),rotate(k),.0025*rotate(j))
    for actual,expected in zip(b,(rotate(a[0]),q@a[1],rotate(a[2]),rotate(a[3]),rotate(a[4]))):
        torch.testing.assert_close(actual,expected,atol=1e-10,rtol=1e-10)
    ds=SourceDataset("test")
    sample=collate([ds[i*100] for i in range(8)])
    swapped={k:v.clone() for k,v in sample.items()}
    swapped["gripper_history"]=sample["gripper_history"].flip(2)
    swapped["gripper_present"]=sample["gripper_present"].flip(2)
    model=SourceModel("constrained").eval()
    with torch.no_grad():
        state,impulse=model(sample)
        state2,impulse2=model(swapped)
    torch.testing.assert_close(state,state2,atol=2e-5,rtol=2e-5)
    torch.testing.assert_close(impulse2,impulse[:,:,[2,3,0,1,4]],atol=1e-7,rtol=1e-5)
    empty={k:v.clone() for k,v in sample.items()}
    empty["gripper_present"].zero_()
    empty["environment_present"].zero_()
    with torch.no_grad():
        _,impulse=model(empty)
    assert torch.count_nonzero(impulse)==0
    print("Rotation, source permutation and absent-source checks passed")


if __name__=="__main__":
    main()
