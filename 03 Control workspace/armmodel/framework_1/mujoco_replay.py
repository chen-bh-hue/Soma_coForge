"""Replay a collision window in MuJoCo with recorded external contact wrenches."""
import csv
import json
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from framework_1.oracle import ROOT


def main():
    with (ROOT/"datasets/catalog/episodes.csv").open(encoding="utf-8-sig") as f:
        row=next(r for r in csv.DictReader(f) if r["episode_id"]=="box-003-fixed_block-01")
    with np.load(ROOT/row["file"]) as d:
        xml=d["scene_xml"].item()
        meshes={p.name:p for p in (ROOT/"datasets").rglob("*.obj")}
        assets={e.attrib["file"]:meshes[e.attrib["file"].split("/")[-1]].read_bytes()
                for e in ET.fromstring(xml).iter("mesh") if "file" in e.attrib}
        model=mujoco.MjModel.from_xml_string(xml,assets=assets)
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        body=model.body("target").id
        dt=float(d["timestep"])
        stride=round(.005/dt)
        i=9
        data=mujoco.MjData(model)
        data.qpos[:]=d["qpos"][i]
        data.qvel[:]=d["qvel"][i]
        for k in range(i*stride,(i+1)*stride):
            mask=d["contact_step"]==k
            data.xfrc_applied[body,:3]=d["contact_force"][mask].sum(axis=0)+d["block_drag_force"][i]
            data.xfrc_applied[body,3:]=d["contact_torque_about_com"][mask].sum(axis=0)
            mujoco.mj_step(model,data)
        actual=Rotation.from_quat(d["block_pose"][i+1,3:],scalar_first=True)
        predicted=Rotation.from_quat(data.qpos[3:7],scalar_first=True)
        predicted_omega=predicted.apply(data.qvel[3:6])
        actual_omega=actual.apply(d["qvel"][i+1,3:6])
        frame=(predicted*Rotation.from_quat(d["principal_axes_quat_wxyz"],scalar_first=True)).as_matrix()
        replay_L=frame@(d["principal_inertia_kg_m2"]*(frame.T@predicted_omega))
        before=Rotation.from_quat(d["block_pose"][i,3:],scalar_first=True)*Rotation.from_quat(d["principal_axes_quat_wxyz"],scalar_first=True)
        initial_L=before.apply(d["principal_inertia_kg_m2"]*before.inv().apply(before.apply(d["qvel"][i,3:])))
        contact_K=d["contact_torque_about_com"][(d["contact_step"]>=i*stride)&(d["contact_step"]<(i+1)*stride)].sum(0)*dt
        result=dict(replayed_momentum_residual_Nms=float(np.linalg.norm(replay_L-initial_L-contact_K)),angular_velocity_error=float(np.linalg.norm(predicted_omega-actual_omega)),window_start_s=float(d["time"][i]),rotation_error_rad=float((predicted*actual.inv()).magnitude()),
                    velocity_error=float(np.linalg.norm(data.qvel-d["qvel"][i+1])),
                    integrator=int(model.opt.integrator),drag="held at recorded 200 Hz value")
        (ROOT/"framework_1/reports/mujoco_rotation_replay.json").write_text(json.dumps(result,indent=2))
        print(result)


if __name__=="__main__":
    main()


