"""Render asynchronous RGB-D observations from archived scene states."""
import argparse
import csv
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from framework_1.oracle import ROOT


def camera(parent,name,position,target):
    z=position-target
    z=z/np.linalg.norm(z)
    x=np.cross([0,1,0],z)
    x=x/np.linalg.norm(x)
    y=np.cross(z,x)
    vector=lambda v:" ".join(map(str,v))
    ET.SubElement(parent,"camera",name=name,pos=vector(position),xyaxes=vector(np.r_[x,y]),fovy="65")


def render(row,meshes,output):
    with np.load(ROOT/row["file"]) as raw:
        if "scene_xml" in raw:
            root=ET.fromstring(raw["scene_xml"].item())
        else:
            root=ET.parse(ROOT/row["model_mjcf"]).getroot()
        body=root.find(".//body[@name='gripper']")
        if body is None:
            camera(root.find("worldbody"),"wrist",np.array([0,-.55,.78]),np.array([0,0,.5]))
        else:
            camera(body,"wrist",np.array([.065,0,.025]),np.array([0,0,-.084]))
        assets={e.attrib["file"]:meshes[Path(e.attrib["file"]).name].read_bytes()
                for e in root.iter("mesh") if "file" in e.attrib}
        model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"),assets=assets)
        data=mujoco.MjData(model)
        target=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,"target")
        if target<0:
            target=model.body("block").id
        times=raw["time"]
        chosen=np.unique(np.minimum(np.searchsorted(times,np.arange(times[0],times[-1],1/30)),len(times)-1))
        rgb,depth,mask,poses=[],[],[],[]
        with mujoco.Renderer(model,height=240,width=320) as renderer:
            for i in chosen:
                data.qpos[:]=raw["qpos"][i]
                data.qvel[:]=raw["qvel"][i]
                mujoco.mj_forward(model,data)
                renderer.update_scene(data,camera="wrist")
                rgb.append(renderer.render().copy())
                renderer.enable_depth_rendering()
                depth.append(renderer.render().copy())
                renderer.disable_depth_rendering()
                renderer.enable_segmentation_rendering()
                segmentation=renderer.render()
                mask.append((segmentation[...,1]==int(mujoco.mjtObj.mjOBJ_GEOM)) &
                            (model.geom_bodyid[np.maximum(segmentation[...,0],0)]==target))
                renderer.disable_segmentation_rendering()
                cam=model.camera("wrist").id
                poses.append(np.r_[data.cam_xpos[cam],data.cam_xmat[cam]])
        temporary=output.with_suffix(".tmp.npz")
        np.savez_compressed(temporary,rgb=rgb,depth=depth,target_mask=mask,camera_pose=poses,
                            time=times[chosen],source_frame=chosen,fovy=65.)
        temporary.replace(output)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--limit",type=int,default=0)
    args=parser.parse_args()
    meshes={p.name:p for p in (ROOT/"datasets").rglob("*.obj")}
    with (ROOT/"datasets/catalog/episodes.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    for i,row in enumerate(rows[:args.limit or None]):
        folder=ROOT/"framework_1/vision"/row["split"]
        folder.mkdir(parents=True,exist_ok=True)
        output=folder/(row["episode_id"]+".npz")
        if not output.exists():
            render(row,meshes,output)
        if i%100==0:
            print(i+1,len(rows),flush=True)


if __name__=="__main__":
    main()
