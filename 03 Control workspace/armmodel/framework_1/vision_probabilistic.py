"""Visual masks, recurrent state estimation and position uncertainty."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset
from framework_1.vision_cache import CachedVisual
from framework_1.vision_model import VisualDataset,VisualModel,catalog
from framework_1.oracle import ROOT


class MaskVisual(Dataset):
    def __init__(self,split,limit,seed=42):
        self.base=CachedVisual(split,limit,seed)
        folder=ROOT/"framework_1/vision_cache"/f"{split}_{limit}_{seed}"
        path=folder/"target_mask.npy"
        if not path.exists():
            source=VisualDataset(split)
            indices=np.sort(np.random.default_rng(seed).choice(len(source),min(limit,len(source)),replace=False))
            temporary=folder/"target_mask.tmp.npy"
            masks=np.lib.format.open_memmap(temporary,mode="w+",dtype=np.uint8,shape=(len(indices),4,60,80))
            last=None
            for j,idx in enumerate(indices):
                idx=int(idx)
                while True:
                    episode,i=source.items[idx]
                    if episode!=last:
                        with np.load(ROOT/"framework_1/vision"/split/(episode+".npz")) as f:
                            mask=f["target_mask"][:,::4,::4]
                            frames=f["source_frame"]
                        with np.load(ROOT/catalog()[episode]) as f:
                            times=f["time"]
                        last=episode
                    frame=int(frames[i])
                    if times[frame]+.025<=times[-1]+1e-8:
                        break
                    idx=(idx+1)%len(source)
                masks[j]=mask[i-3:i+1]
            masks.flush()
            del masks
            temporary.replace(path)
        self.masks=np.load(path,mmap_mode="r")

    def __len__(self):
        return len(self.base)

    def __getitem__(self,index):
        return {**self.base[index],"mask":torch.from_numpy(np.array(self.masks[index],copy=True)).float()}


class ProbabilisticVisual(VisualModel):
    def __init__(self):
        super().__init__()
        self.segmentation=nn.Sequential(nn.Conv2d(64,32,3,padding=1),nn.GELU(),nn.Conv2d(32,1,1))
        self.uncertainty=nn.Linear(128,6*3)

    def forward(self,batch):
        image=batch["image"]
        b,t=image.shape[:2]
        local=self.image[:6](image.flatten(0,1))
        logits=F.interpolate(self.segmentation(local),size=image.shape[-2:],mode="bilinear",
                             align_corners=False).reshape(b,t,*image.shape[-2:])
        features=self.image[6:](local).reshape(b,t,-1)
        _,hidden=self.memory(torch.cat((features,batch["camera"],batch["proprio"].flatten(2)),dim=-1))
        hidden=hidden[0]
        state,future=self.decode(hidden)
        log_sigma=self.uncertainty(hidden).reshape(b,6,3).clamp(-7,0)
        return state,future,logits,log_sigma
