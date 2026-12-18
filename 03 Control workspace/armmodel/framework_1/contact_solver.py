"""Fixed-geometry contact correction for a small set of candidate patches."""
import torch


def correct(impulse, normal, arm, friction, velocity, omega, boundary_velocity, mass, inertia, active, steps=3):
    """Projected normal-velocity correction. Geometry is frozen during each iteration."""
    inverse_inertia=torch.linalg.inv(inertia)
    for _ in range(steps):
        angular=(inverse_inertia@torch.cross(arm,impulse,dim=-1).sum(1)[...,None])[...,0]
        linear=impulse.sum(1)/mass
        relative=velocity[:,None]+linear[:,None]+torch.cross(omega[:,None]+angular[:,None],arm,dim=-1)-boundary_velocity
        vn=(relative*normal).sum(-1,keepdim=True)
        cross=torch.cross(arm,normal,dim=-1)
        effective=1/mass[:,None]+(cross*(inverse_inertia[:,None]@cross[...,None])[...,0]).sum(-1,keepdim=True)
        jn=(impulse*normal).sum(-1,keepdim=True)
        next_normal=(jn-vn/effective.clamp_min(1e-6)/impulse.shape[1]).clamp_min(0)
        tangent=impulse-jn*normal
        limit=friction*next_normal
        tangent=tangent*torch.minimum(torch.ones_like(limit),limit/tangent.norm(dim=-1,keepdim=True).clamp_min(1e-9))
        impulse=(next_normal*normal+tangent)*active
    return impulse
