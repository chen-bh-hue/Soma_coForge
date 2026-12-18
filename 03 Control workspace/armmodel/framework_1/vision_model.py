"""Visual recurrent state estimation from rendered wrist observations."""
from functools import lru_cache
import json
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.utils.data import Dataset
from framework_1.oracle import ROOT


@lru_cache(maxsize=1)
def catalog():
    import csv
    with (ROOT/"datasets/catalog/episodes.csv").open(encoding="utf-8-sig") as f:
        return {row["episode_id"]:row["file"] for row in csv.DictReader(f)}


@lru_cache(maxsize=24)
def load_episode(episode,split):
    with np.load(ROOT/"framework_1/vision"/split/(episode+".npz")) as f:
        visual={k:f[k] for k in ("rgb","depth","camera_pose","source_frame")}
    with np.load(ROOT/catalog()[episode]) as f:
        truth={k:f[k] for k in ("block_pose","block_velocity","time")}
        for k in ("gripper_pose","opening"):
            if k in f:
                truth[k]=f[k]
    return visual,truth


class VisualDataset(Dataset):
    def __init__(self,split):
        self.split=split
        manifest=json.loads((ROOT/"datasets/training_windows_v1/training_index.json").read_text())
        self.items=[]
        for ep in manifest["splits"][split]["episodes"]:
            path=ROOT/"framework_1/vision"/split/(ep["episode_id"]+".npz")
            if path.exists():
                # Select frames with 95 ms history and 25 ms future available.
                with np.load(path) as f:
                    frames=f["source_frame"]
                for i in range(3,len(frames)):
                    self.items.append((ep["episode_id"],i))

    def __len__(self):
        return len(self.items)

    def __getitem__(self,index):
        episode,i=self.items[index]
        visual,truth=load_episode(episode,self.split)
        frame=int(visual["source_frame"][i])
        time=truth["time"]
        future=np.searchsorted(time,time[frame]+np.arange(1,6)*.005-1e-8)
        if future[-1]>=len(time):
            return self[(index+1)%len(self)]
        rgb=visual["rgb"][i-3:i+1,::4,::4].astype(np.float32)/255
        depth=visual["depth"][i-3:i+1,::4,::4].astype(np.float32)
        depth=np.clip(np.nan_to_num(depth,nan=0,posinf=0),0,3)
        image=np.concatenate((rgb,depth[...,None]),axis=-1).transpose(0,3,1,2).copy()
        camera=visual["camera_pose"][i-3:i+1].astype(np.float32)
        pose=truth["block_pose"][frame]
        velocity=truth["block_velocity"][frame]
        state=np.r_[pose[:3],pose[3:],velocity].astype(np.float32)
        rotation=Rotation.from_quat(pose[3:],scalar_first=True)
        next_pose=truth["block_pose"][future]
        next_vel=truth["block_velocity"][future]
        rot=(Rotation.from_quat(next_pose[:,3:],scalar_first=True)*rotation.inv()).as_rotvec()
        target=np.concatenate((next_pose[:,:3]-pose[:3],rot,next_vel-velocity),axis=1).astype(np.float32)
        proprio=np.zeros((4,2,8),np.float32)
        if "gripper_pose" in truth:
            p=truth["gripper_pose"][visual["source_frame"][i-3:i+1]]
            if p.ndim==2:p=p[:,None]
            proprio[:,:p.shape[1],:7]=p
            opening=truth["opening"][visual["source_frame"][i-3:i+1]]
            if opening.ndim==1:opening=opening[:,None]
            proprio[:,:p.shape[1],7]=opening
        return dict(image=image,camera=camera,proprio=proprio,state=state,target=target)


class VisualModel(nn.Module):
    def __init__(self,geometry=False):
        super().__init__()
        if geometry:
            from framework_1.vision_geometry import LocalGeometry
            self.geometry=LocalGeometry()
        self.image=nn.Sequential(nn.Conv2d(4,32,5,2,2),nn.GELU(),
            nn.Conv2d(32,48,3,2,1),nn.GELU(),nn.Conv2d(48,64,3,2,1),nn.GELU(),
            nn.AdaptiveAvgPool2d((3,4)),nn.Flatten(),nn.Linear(64*12,128),nn.GELU())
        self.memory=nn.GRU(128+12+16,128,batch_first=True)
        self.state=nn.Linear(128,13)
        self.future=nn.Linear(128,5*6)
        self.properties=nn.Linear(128,4)

    def encode(self,batch):
        image=batch["image"]
        b,t=image.shape[:2]
        features=self.image(image.flatten(0,1)).reshape(b,t,-1)
        if hasattr(self,"geometry"):
            features=features+self.geometry(image)
        _,hidden=self.memory(torch.cat((features,batch["camera"],batch["proprio"].flatten(2)),dim=-1))
        return hidden[0]

    def decode(self,hidden):
        b=len(hidden)
        state=self.state(hidden)
        state=torch.cat((state[:,:3],nn.functional.normalize(state[:,3:7],dim=-1),state[:,7:]),dim=-1)
        from framework_1.physics import integrate
        q=state[:,3:7]
        w,x,y,z=q.unbind(-1)
        rotation=torch.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
                              2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                              2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),dim=-1).reshape(b,3,3)
        props=nn.functional.softplus(self.properties(hidden))
        mass=.1*props[:,:1]+1e-4
        second=torch.diag_embed(props[:,1:]*1e-4+1e-7)
        inertia=second.diagonal(dim1=-2,dim2=-1).sum(-1)[:,None,None]*torch.eye(3,device=q.device)-second
        position=state[:,:3]
        initial_position=position
        velocity=state[:,7:10]
        initial_velocity=velocity
        omega=state[:,10:13]
        initial_omega=omega
        initial_rotation=rotation
        momentum=((rotation@inertia@rotation.transpose(-1,-2))@omega[...,None])[...,0]
        gravity=state.new_tensor([0.,0.,-9.81]).expand_as(position)
        wrench=self.future(hidden).reshape(b,5,6)*state.new_tensor([.01]*3+[.0005]*3)
        results=[]
        for step in range(5):
            j,k=wrench[:,step,:3],wrench[:,step,3:]
            position,rotation,velocity,momentum,omega=integrate(
                position,rotation,velocity,momentum,mass,inertia,gravity,j,k,.0025*j)
            relative=rotation@initial_rotation.transpose(-1,-2)
            rv=torch.stack((relative[:,2,1]-relative[:,1,2],relative[:,0,2]-relative[:,2,0],
                            relative[:,1,0]-relative[:,0,1]),dim=-1)/2
            angle=torch.atan2(rv.norm(dim=-1),(relative.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2)
            rv=rv/torch.sinc(angle/torch.pi).clamp_min(1e-5)[:,None]
            results.append(torch.cat((position-initial_position,rv,velocity-initial_velocity,omega-initial_omega),dim=-1))
        return state,torch.stack(results,dim=1)

    def forward(self,batch):
        return self.decode(self.encode(batch))
