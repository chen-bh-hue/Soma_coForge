"""Differentiable local contact constraints and rigid-body state update in SI."""
import torch


def contact_impulse(normal, gate, normal_logit, tangent, torsion, friction, twist_friction):
    tangent = tangent - (tangent * normal).sum(-1, keepdim=True) * normal
    torsion = torsion * (twist_friction > 0)
    candidate = torch.cat((tangent, torsion), dim=-1)
    fraction = candidate / candidate.norm(dim=-1, keepdim=True).clamp_min(1)
    compression = gate * torch.nn.functional.softplus(normal_logit)
    impulse = compression * (normal + friction * fraction[..., :3])
    torque = compression * twist_friction * fraction[..., 3:] * normal
    return impulse, torque


def rotation_increment(vector):
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero,-z,y,z,zero,-x,-y,x,zero), dim=-1)
    skew = skew.reshape(*vector.shape[:-1], 3, 3)
    angle = vector.norm(dim=-1)[..., None, None]
    identity = torch.eye(3, device=vector.device, dtype=vector.dtype)
    return identity + torch.sinc(angle / torch.pi)*skew + .5*torch.sinc(angle/(2*torch.pi)).square()*(skew@skew)


def integrate(position, rotation, velocity, momentum, mass, inertia,
              gravity, impulse, angular_impulse, impulse_time_moment, dt=.005):
    """Use center-of-mass state and total applied impulse expressed in one inertial frame."""
    velocity_next = velocity + dt * gravity + impulse/mass
    position_next = position + dt*velocity + .5*dt**2*gravity + impulse_time_moment/mass
    momentum_next = momentum + angular_impulse
    world_inertia = rotation @ inertia @ rotation.transpose(-1,-2)
    omega_mid = torch.linalg.solve(world_inertia, (momentum+momentum_next)/2)
    rotation_next = rotation_increment(dt*omega_mid) @ rotation
    next_inertia = rotation_next @ inertia @ rotation_next.transpose(-1,-2)
    omega_next = torch.linalg.solve(next_inertia, momentum_next)
    return position_next, rotation_next, velocity_next, momentum_next, omega_next
