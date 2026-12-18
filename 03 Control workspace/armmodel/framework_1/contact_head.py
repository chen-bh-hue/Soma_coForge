"""Local contact parameterization for an approximate source contact patch."""
import torch
from torch import nn
from framework_1.physics import contact_impulse


class ContactHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.capture_logits=False
        self.output=nn.Linear(2*width,5*14)

    def forward(self, features, return_geometry=False):
        raw=self.output(features).reshape(*features.shape[:-1],5,14)
        if self.capture_logits:
            self.contact_logits=raw[...,6]
        normal=nn.functional.normalize(raw[...,:3],dim=-1,eps=1e-8)
        point=.1*torch.tanh(raw[...,3:6])
        gate=torch.sigmoid(raw[...,6:7])
        friction=nn.functional.softplus(raw[...,7:8])
        twist=.01*nn.functional.softplus(raw[...,8:9])
        impulse,torque=contact_impulse(normal,gate,raw[...,9:10]*.01,
                                       raw[...,10:13],raw[...,13:14],friction,twist)
        impulse=impulse*.02
        torque=torque*.02+torch.cross(point,impulse,dim=-1)
        wrench = torch.cat((impulse,torque),dim=-1)
        if return_geometry:
            return wrench, normal, point, friction
        return wrench
