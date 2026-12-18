"""Replay rotation with recorded substep angular impulses."""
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
        _, principal, axes, _ = inertia(d,row,meshes)
        dt = float(d["timestep"])
        stride = round(.005/dt)
        steps = np.rint(d["time"]/dt).astype(int)
        ids = np.flatnonzero((steps-steps[0])%stride == 0)
        rotations = Rotation.from_quat(d["block_pose"][ids,3:],scalar_first=True)
        omega = d["block_velocity"][ids,3:]
        body_axes = Rotation.from_quat(axes,scalar_first=True)
        principal_frame = (rotations*body_axes).as_matrix()
        iw = (principal_frame*principal)@principal_frame.transpose(0,2,1)
        initial_momentum = (iw@omega[...,None])[...,0]
        impulses = np.zeros(((len(ids)-1)*stride,3))
        offset = d["contact_step"]-steps[ids[0]]
        mask = (offset>=0)&(offset<len(impulses))
        np.add.at(impulses,offset[mask],d["contact_torque_about_com"][mask]*dt)
        current = rotations[:-1]
        momentum = initial_momentum[:-1].copy()
        for k in range(stride):
            momentum += impulses[k::stride]
            frame = (current*body_axes).as_matrix()
            angular_velocity = (frame@((frame.transpose(0,2,1)@momentum[...,None])/principal[:,None]))[...,0]
            current = Rotation.from_rotvec(angular_velocity*dt)*current
        errors = (current*rotations[1:].inv()).magnitude()
        index = int(errors.argmax())
        result = dict(episode=row["episode_id"],max_error_rad=float(errors[index]),
                      median_error_rad=float(np.median(errors)),worst_window=index,
                      worst_time_s=float(d["time"][ids[index]]),
                      method="Substep angular impulse, semi-implicit SO(3) update, reset at each observed 5 ms boundary")
        (ROOT/"framework_1/reports/substep_rotation.json").write_text(json.dumps(result,indent=2),encoding="utf8")
        print(result)


if __name__ == "__main__":
    main()

