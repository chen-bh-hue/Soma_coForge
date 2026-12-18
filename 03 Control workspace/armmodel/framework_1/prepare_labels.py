"""Prepare source-wise 5 ms impulse labels aligned with the existing windows."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from framework_1.oracle import ROOT, inertia


def main():
    output = ROOT/"framework_1/labels"
    output.mkdir(exist_ok=True)
    manifest = json.loads((ROOT/"datasets/training_windows_v1/training_index.json").read_text(encoding="utf8"))
    meshes = {p.name:p for p in (ROOT/"datasets").rglob("*.obj")}
    with (ROOT/"datasets/catalog/episodes.csv").open(encoding="utf-8-sig") as f:
        rows = {r["episode_id"]:r for r in csv.DictReader(f)}
    cache = {}
    for split, record in manifest["splits"].items():
        episodes = record["episodes"]
        size = max(e["frame_start"]+e["frame_count"] for e in episodes)
        labels = np.lib.format.open_memmap(output/f"{split}_impulse.npy",mode="w+",dtype="float32",shape=(size,5,6))
        properties = np.lib.format.open_memmap(output/f"{split}_properties.npy",mode="w+",dtype="float32",shape=(size,11))
        for ep in episodes:
            row = rows[ep["episode_id"]]
            with np.load(ROOT/row["file"]) as d:
                if row["asset_id"] not in cache:
                    cache[row["asset_id"]] = inertia(d,row,meshes)
                mass, principal, axes, center = cache[row["asset_id"]]
                dt = float(d["timestep"])
                steps = np.rint(d["time"]/dt).astype(int)
                stride = round(.005/dt)
                ids = np.flatnonzero((steps-steps[0])%stride==0)
                start = ep["frame_start"]
                count = ep["frame_count"]
                if len(ids)!=count:
                    raise ValueError(ep["episode_id"])
                properties[start:start+count] = np.r_[mass,principal,axes,center]
                if "contact_torque_about_com" not in d:
                    continue
                step = d["contact_step"]-steps[ids[0]]
                index = step//stride
                valid = (index>=0)&(index<count-1)
                source = np.full(len(step),4)
                if "contact_pad_id" in d:
                    pad = d["contact_pad_id"]
                    gripper = d["contact_gripper_id"] if "contact_gripper_id" in d else np.zeros(len(step),int)
                    if "contact_source" in d:
                        valid_grip = d["contact_source"]==0
                    else:
                        valid_grip = np.ones(len(step),bool)
                    grip = valid_grip & (pad>=0)&(gripper>=0)
                    source[grip] = 2*gripper[grip]+pad[grip]
                valid &= (source>=0)&(source<5)
                values = np.concatenate((d["contact_force"],d["contact_torque_about_com"]),axis=1)*dt
                np.add.at(labels,(start+index[valid],source[valid]),values[valid])
        labels.flush()
        properties.flush()
        print(split,size,flush=True)


if __name__=="__main__":
    main()


