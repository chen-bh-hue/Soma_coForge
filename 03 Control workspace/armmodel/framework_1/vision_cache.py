"""Memory-mapped cache for fixed visual training subsets."""
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from framework_1.oracle import ROOT
from framework_1.vision_model import VisualDataset


class CachedVisual(Dataset):
    def __init__(self,split,limit,seed):
        folder=ROOT/"framework_1/vision_cache"/f"{split}_{limit}_{seed}"
        folder.mkdir(parents=True,exist_ok=True)
        marker=folder/"complete.json"
        if not marker.exists():
            source=VisualDataset(split)
            ids=np.random.default_rng(seed).choice(len(source),min(limit,len(source)),replace=False)
            ids.sort()
            arrays={}
            for i,index in enumerate(ids):
                sample=source[int(index)]
                if not arrays:
                    for key,value in sample.items():
                        arrays[key]=np.lib.format.open_memmap(folder/(key+".npy"),mode="w+",
                            dtype=value.dtype,shape=(len(ids),*value.shape))
                for key,value in sample.items():
                    arrays[key][i]=value
            for array in arrays.values():
                array.flush()
            marker.write_text(json.dumps({"count":len(ids),"keys":list(arrays)}))
        record=json.loads(marker.read_text())
        self.count=record["count"]
        self.arrays={key:np.load(folder/(key+".npy"),mmap_mode="r") for key in record["keys"]}

    def __len__(self):
        return self.count

    def __getitem__(self,index):
        return {key:torch.from_numpy(np.array(value[index],copy=True)) for key,value in self.arrays.items()}


