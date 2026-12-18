"""Generate causal, controlled action branches from cooperative scene snapshots."""
import csv
import json
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from framework_1.oracle import ROOT
from mujoco_simu.flight_contact import _apply_gripper_command, _velocity


def main():
    output=ROOT/"framework_1/branches"
    output.mkdir(exist_ok=True)
    meshes={p.name:p for p in (ROOT/"datasets").rglob("*.obj")}
    with (ROOT/"datasets/catalog/episodes.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    rng=np.random.default_rng(42)
    manifest=json.loads((ROOT/"datasets/training_windows_v1/training_index.json").read_text())
    for split,record in manifest["splits"].items():
        episodes=[e for e in record["episodes"] if e["batch_id"]=="cooperative_differential_v1"]
        rng.shuffle(episodes)
        indices=[]
        targets=[]
        plans=[]
        for ep in episodes[:64 if split=="train" else 16]:
            row=next(r for r in rows if r["episode_id"]==ep["episode_id"])
            with np.load(ROOT/row["file"]) as raw:
                xml=raw["scene_xml"].item()
                assets={e.attrib["file"]:meshes[__import__("pathlib").Path(e.attrib["file"]).name].read_bytes()
                        for e in ET.fromstring(xml).iter("mesh") if "file" in e.attrib}
                model=mujoco.MjModel.from_xml_string(xml,assets=assets)
                dt=model.opt.timestep
                stride=round(.005/dt)
                frames=np.flatnonzero(np.rint(raw["time"]/dt).astype(int)%stride==0)
                anchor=int(rng.integers(20,len(frames)-5))
                frame=frames[anchor]
                origin=raw["block_pose"][frame,:3]
                base_rotation=Rotation.from_quat(raw["block_pose"][frame,3:],scalar_first=True)
                inv=base_rotation.inv()
                initial=raw["block_velocity"][frame]
                acceleration=raw["block_acceleration"][frame] if "block_acceleration" in raw else np.zeros(6)
                hands=[model.body(name).id for name in ("gripper","g2_gripper")]
                block=model.body("block").id
                motor_ids=[np.array([model.actuator(name).id for name in names]) for names in
                           (("left_motor","right_motor"),("g2_left_motor","g2_right_motor"))]
                for branch in range(3):
                    data=mujoco.MjData(model)
                    data.qpos[:]=raw["qpos"][frame]
                    data.qvel[:]=raw["qvel"][frame]
                    mujoco.mj_forward(model,data)
                    poses=[(data.xpos[b].copy(),Rotation.from_matrix(data.xmat[b].reshape(3,3))) for b in hands]
                    velocities=[_velocity(model,data,mujoco.mjtObj.mjOBJ_BODY,b) for b in hands]
                    opening=raw["opening"][frame].copy()
                    direction=base_rotation.apply([1.,0.,0.])
                    planned=np.zeros((5,2,11),np.float32)
                    states=[]
                    for sub in range(5*stride):
                        t=(sub+1)*dt
                        for g,b in enumerate(hands):
                            accel=direction*(60 if branch==1 and g==0 else -60 if branch==2 and g==1 else 0)
                            p=poses[g][0]+velocities[g][:3]*t+.5*accel*t*t
                            v=velocities[g][:3]+accel*t
                            rot=Rotation.from_rotvec(velocities[g][3:]*t)*poses[g][1]
                            width=float(np.clip(opening[g]+(.04*min(t/.01,1) if branch==2 and g==0 else 0),.001,.12))
                            _apply_gripper_command(model,data,b,motor_ids[g],p,v,accel,width,
                                                   orientation=rot,angular_velocity=velocities[g][3:],
                                                   open_width=float(raw["gripper_open_width"][g]))
                            if sub%stride==stride-1:
                                planned[sub//stride,g]=np.r_[inv.apply(p-origin),
                                    (inv*rot).as_quat(scalar_first=True),inv.apply(v),width]
                        mujoco.mj_step(model,data)
                        if sub%stride==stride-1:
                            mujoco.mj_forward(model,data)
                            r=Rotation.from_matrix(data.xmat[block].reshape(3,3))
                            vel=_velocity(model,data,mujoco.mjtObj.mjOBJ_BODY,block)
                            states.append((inv.apply(data.xpos[block]-origin),(inv*r).as_rotvec(),inv.apply(vel[:3]-initial[:3]),
                                           inv.apply(vel[3:]-initial[3:])))
                    state=np.asarray(states).reshape(5,12)
                    indices.append(ep["window_start"]+anchor-20)
                    plans.append(planned)
                    targets.append(state)
        np.savez_compressed(output/(split+".npz"),indices=indices,plans=plans,targets=targets)
        print(split,len(indices),flush=True)


if __name__=="__main__":
    main()
