"""Render a wrist RGB-D sample from archived MuJoCo states."""
import argparse
import csv
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from framework_1.oracle import ROOT


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--episode",default="box-001-cooperative-fixed_block-01")
    args=parser.parse_args()
    with (ROOT/"datasets/catalog/episodes.csv").open(encoding="utf-8-sig") as f:
        row=next(r for r in csv.DictReader(f) if r["episode_id"]==args.episode)
    meshes={p.name:p for p in (ROOT/"datasets").rglob("*.obj")}
    with np.load(ROOT/row["file"]) as d:
        root=ET.fromstring(d["scene_xml"].item())
        body=root.find(".//body[@name='gripper']")
        if body is None:
            raise ValueError("Episode has no gripper body")
        # Camera looks along its negative Z axis toward the finger workspace.
        pos=np.array([.065,0,.025])
        z=pos-np.array([0,0,-.084])
        z=z/np.linalg.norm(z)
        x=np.cross([0,1,0],z)
        x=x/np.linalg.norm(x)
        y=np.cross(z,x)
        vector=lambda v:" ".join(map(str,v))
        ET.SubElement(body,"camera",name="wrist",pos=vector(pos),xyaxes=vector(np.r_[x,y]),fovy="65")
        assets={e.attrib["file"]:meshes[e.attrib["file"].split("/")[-1]].read_bytes()
                for e in root.iter("mesh") if "file" in e.attrib}
        model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"),assets=assets)
        data=mujoco.MjData(model)
        frames=np.linspace(0,len(d["qpos"])-1,8,dtype=int)
        rgb,depth,poses=[],[],[]
        with mujoco.Renderer(model,height=240,width=320) as renderer:
            for frame in frames:
                data.qpos[:]=d["qpos"][frame]
                data.qvel[:]=d["qvel"][frame]
                mujoco.mj_forward(model,data)
                renderer.update_scene(data,camera="wrist")
                rgb.append(renderer.render().copy())
                renderer.enable_depth_rendering()
                depth.append(renderer.render().copy())
                renderer.disable_depth_rendering()
                cam=model.camera("wrist").id
                poses.append(np.r_[data.cam_xpos[cam],data.cam_xmat[cam]])
        out=ROOT/"framework_1/reports"/("wrist_"+args.episode+".npz")
        np.savez_compressed(out,rgb=rgb,depth=depth,camera_pose=poses,time=d["time"][frames],
                            fovy=65.,valid=np.isfinite(depth))
        print(out)


if __name__=="__main__":
    main()
