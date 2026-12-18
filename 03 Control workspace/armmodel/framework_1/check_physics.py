"""Numerical checks for the physical layers."""
import torch
from framework_1.physics import contact_impulse,integrate,rotation_increment
from framework_1.contact_solver import correct


def main():
    torch.manual_seed(42)
    dtype=torch.float64
    vector=torch.randn(32,3,dtype=dtype,requires_grad=True)
    rotation=rotation_increment(vector)
    identity=torch.eye(3,dtype=dtype).expand_as(rotation)
    assert torch.allclose(rotation.transpose(-1,-2)@rotation,identity,atol=1e-10)
    assert torch.allclose(torch.linalg.det(rotation),torch.ones(32,dtype=dtype),atol=1e-10)
    normal=torch.nn.functional.normalize(torch.randn_like(vector),dim=-1)
    one=torch.ones(32,1,dtype=dtype)
    impulse,torque=contact_impulse(normal,one,one,vector,one,one*.6,one*.004)
    jn=(impulse*normal).sum(-1,keepdim=True)
    cone=((impulse-jn*normal).norm(dim=-1,keepdim=True)/.6).square()+(torque.norm(dim=-1,keepdim=True)/.004).square()
    assert torch.all(cone<=jn.square()+1e-10)
    zero=torch.zeros_like(vector)
    pos,r,vel,_,omega=integrate(zero,identity,zero,zero,one,identity,zero,zero,zero,zero)
    assert torch.allclose(pos,zero) and torch.allclose(vel,zero)
    source=torch.tensor([[[0.,0.,1.],[0.,0.,0.]]],dtype=dtype)
    n=torch.tensor([[[0.,0.,1.],[0.,0.,1.]]],dtype=dtype)
    arm=torch.zeros_like(source)
    fixed=correct(source,n,arm,torch.ones(1,2,1,dtype=dtype)*.5,
                  torch.tensor([[0.,0.,-1.]],dtype=dtype),torch.zeros(1,3,dtype=dtype),
                  torch.zeros_like(source),torch.ones(1,1,dtype=dtype),identity[:1],
                  torch.ones(1,2,1,dtype=dtype))
    assert torch.isfinite(fixed).all() and (fixed*n).sum()>=0
    (rotation.sum()+impulse.sum()+torque.sum()).backward()
    assert torch.isfinite(vector.grad).all()
    print("Physical layer checks passed")


if __name__=="__main__":
    main()

