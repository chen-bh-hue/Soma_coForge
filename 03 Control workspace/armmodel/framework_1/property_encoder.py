"""Differentiable identification from observed motion and measured external impulses."""
import torch


def identify_properties(rotation, velocity, impulse, angular_impulse, ridge=1e-10):
    """Inputs are [B,T+1,3,3], [B,T+1,6], and two [B,T,3] tensors.

    Frames and wrenches share one inertial frame. Gravity must be removed from
    the linear velocity difference, or supplied as an equivalent impulse.
    """
    dv=velocity[:,1:,:3]-velocity[:,:-1,:3]
    energy=dv.square().sum((1,2))
    mass=(dv*impulse).sum((1,2))/energy.clamp_min(ridge)
    basis=rotation.new_zeros(6,3,3)
    basis[0,0,0]=basis[1,1,1]=basis[2,2,2]=1
    basis[3,0,1]=basis[3,1,0]=1
    basis[4,0,2]=basis[4,2,0]=1
    basis[5,1,2]=basis[5,2,1]=1
    world=torch.einsum("btij,kjl,btvl->btkiv",rotation,basis,rotation)
    momentum=torch.einsum("btkij,btj->btki",world,velocity[...,3:])
    design=(momentum[:,1:]-momentum[:,:-1]).permute(0,1,3,2).reshape(len(rotation),-1,6)
    y=angular_impulse.reshape(len(rotation),-1,1)
    transpose=design.transpose(-1,-2)
    gram=transpose@design
    regularizer=(gram.diagonal(dim1=-2,dim2=-1).amax(-1)*torch.finfo(gram.dtype).eps).clamp_min(ridge)
    coefficients=torch.linalg.solve(gram+regularizer[:,None,None]*torch.eye(6,device=gram.device,dtype=gram.dtype),transpose@y)[...,0]
    raw=torch.einsum("bk,kij->bij",coefficients,basis)
    # Shift the second moment into the positive semidefinite cone.
    identity=torch.eye(3,device=raw.device,dtype=raw.dtype)
    second=.5*raw.diagonal(dim1=-2,dim2=-1).sum(-1)[:,None,None]*identity-raw
    minimum=torch.linalg.eigvalsh(second)[:,0]
    second=second+(1e-12-minimum).clamp_min(0)[:,None,None]*identity
    inertia=second.diagonal(dim1=-2,dim2=-1).sum(-1)[:,None,None]*identity-second
    singular=torch.linalg.svdvals(design)
    observable=(energy>ridge)&(singular[:,-1]>ridge**.5)
    return mass.clamp_min(1e-8)[:,None],inertia,observable
