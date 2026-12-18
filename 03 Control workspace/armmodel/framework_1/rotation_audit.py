"""Inspect the maximum angular momentum residual and replay orientation."""
import csv
import json
import numpy as np
from scipy.spatial.transform import Rotation
from framework_1.oracle import ROOT, inertia


def main():
    reports = json.loads((ROOT/"framework_1/reports/oracle_full.json").read_text())
    peak = max(reports, key=lambda row: row["angular_max"])
    with (ROOT/"datasets/catalog/episodes.csv").open(encoding="utf-8-sig") as stream:
        row = next(r for r in csv.DictReader(stream) if r["episode_id"] == peak["episode"])
    meshes = {p.name:p for p in (ROOT/"datasets").rglob("*.obj")}
    with np.load(ROOT/row["file"]) as d:
        mass, principal, axes, center = inertia(d,row,meshes)
        dt = d["timestep"].item()
        steps = np.rint(d["time"]/dt).astype(int)
        stride = round(.005/dt)
        ids = np.flatnonzero((steps-steps[0])%stride == 0)
        rotations = Rotation.from_quat(d["block_pose"][ids,3:],scalar_first=True)
        omega = d["block_velocity"][ids,3:]
        q = (rotations*Rotation.from_quat(axes,scalar_first=True)).as_matrix()
        inertia_world = (q*principal)@q.transpose(0,2,1)
        momentum = (inertia_world@omega[...,None])[...,0]
        contact = np.zeros((len(ids)-1,3))
        offset = d["contact_step"]-steps[ids[0]]
        mask = (offset>=0)&(offset<(len(ids)-1)*stride)
        np.add.at(contact,offset[mask]//stride,d["contact_torque_about_com"][mask]*dt)
        residual = np.diff(momentum,axis=0)-contact
        i = np.linalg.norm(residual,axis=1).argmax()
        replay = Rotation.from_rotvec(.005*(omega[:-1]+omega[1:])/2)*rotations[:-1]
        error = (replay*rotations[1:].inv()).magnitude()
        out = dict(episode=row["episode_id"],time_s=float(d["time"][ids[i]]),
                   residual_Nms=residual[i].tolist(),delta_L=np.diff(momentum,axis=0)[i].tolist(),
                   contact_K=contact[i].tolist(),orientation_error_rad=float(error[i]),
                   max_orientation_error_rad=float(error.max()),
                   peak_window=int(i),contact_rows=int(((offset>=i*stride)&(offset<(i+1)*stride)).sum()),
                   explanation="5 ms sampled angular momentum; midpoint orientation uses endpoint true angular velocities. Contact solver and discrete integration contribute to residual.")
        (ROOT/"framework_1/reports/peak_rotation.json").write_text(json.dumps(out,indent=2),encoding="utf8")
        print(out)


if __name__ == "__main__":
    main()
