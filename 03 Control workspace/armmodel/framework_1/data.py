"""Aligned source labels in the current object frame."""
from bisect import bisect_right
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from mujoco_simu.learning_dataset import PredictionDataset
from framework_1.oracle import ROOT


class SourceDataset:
    def __init__(self, split):
        self.base = PredictionDataset(ROOT/"datasets/training_windows_v1",split)
        folder = ROOT/"framework_1/labels"
        self.impulse = np.load(folder/f"{split}_impulse.npy",mmap_mode="r")
        self.properties = np.load(folder/f"{split}_properties.npy",mmap_mode="r")

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        sample = self.base[index]
        ep = self.base.episodes[bisect_right(self.base._ends,index)]
        frame = ep["frame_start"]+sample["anchor_frame"]
        inv = Rotation.from_quat(sample["anchor_pose_world"][3:],scalar_first=True).inv()
        values = self.impulse[frame:frame+5]
        sample["source_impulse"] = inv.apply(values.reshape(-1,3)).reshape(5,5,6).astype("float32")
        prop = self.properties[frame].copy()
        axes = Rotation.from_quat(prop[4:8],scalar_first=True).as_matrix()
        sample["mass"] = prop[:1]
        sample["inertia"] = ((axes*prop[1:4])@axes.T).astype("float32")
        return sample
