"""Local point-cloud set abstraction for wrist RGB-D observations."""
import torch
from torch import nn


class LocalGeometry(nn.Module):
    def __init__(self):
        super().__init__()
        self.first=nn.Sequential(nn.Linear(6,48),nn.GELU(),nn.Linear(48,64),nn.GELU())
        self.second=nn.Sequential(nn.Linear(67,96),nn.GELU(),nn.Linear(96,128),nn.GELU())
        self.output=nn.Linear(128,128)

    def forward(self,image):
        # image has RGB and metric depth in camera coordinates.
        b,t,_,height,width=image.shape
        sampled=image[:,:,:,::4,::4]
        h,w=sampled.shape[-2:]
        v,u=torch.meshgrid(torch.arange(h,device=image.device),torch.arange(w,device=image.device),indexing="ij")
        depth=sampled[:,:,3]
        focal=height/(2*torch.tan(image.new_tensor(65.*torch.pi/360)))
        xyz=torch.stack(((u-(w-1)/2)*4*depth/focal,-(v-(h-1)/2)*4*depth/focal,-depth),dim=-1)
        xyz=xyz.reshape(b*t,-1,3)
        rgb=sampled[:,:,:3].permute(0,1,3,4,2).reshape(b*t,-1,3)
        centers=xyz[:,::max(1,xyz.shape[1]//64)][:,:64]
        neighbors=torch.cdist(centers,xyz).topk(min(16,xyz.shape[1]),largest=False).indices
        batch=torch.arange(b*t,device=image.device)[:,None,None]
        relative=xyz[batch,neighbors]-centers[:,:,None]
        features=self.first(torch.cat((relative,rgb[batch,neighbors]),dim=-1)).amax(2)
        second_centers=centers[:,::2]
        neighbors=torch.cdist(second_centers,centers).topk(min(8,centers.shape[1]),largest=False).indices
        relative=centers[batch,neighbors]-second_centers[:,:,None]
        features=self.second(torch.cat((relative,features[batch,neighbors]),dim=-1)).amax(2)
        return self.output(features.amax(1)).reshape(b,t,128)
