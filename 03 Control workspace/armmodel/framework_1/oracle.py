"""Audit 200 Hz momentum and reconstruct motion from recorded contact forces."""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]


def inertia(data, row, meshes):
    if "scene_xml" in data:
        xml = str(data["scene_xml"].item())
        names = [element.attrib["file"] for element in ET.fromstring(xml).iter("mesh")
                 if "file" in element.attrib]
        assets = {}
        for name in names:
            preferred = [ROOT / row[key] for key in ("model_obj", "environment_mesh") if row[key]]
            path = next((path for path in preferred if path.name == Path(name).name and path.is_file()), None)
            if path is None:
                path = meshes[Path(name).name]
            assets[name] = path.read_bytes()
        model = mujoco.MjModel.from_xml_string(xml, assets=assets)
        body = model.body("target" if row["batch_id"] == "environment_collision_v1" else "block")
        return float(body.mass[0]), body.inertia.copy(), body.iquat.copy(), body.ipos.copy()
    return (float(data["mass_kg"].item()), data["principal_inertia_kg_m2"],
            data["principal_axes_quat_wxyz"], np.zeros(3))


def audit(row, meshes):
    with np.load(ROOT / row["file"], allow_pickle=False) as data:
        m, principal, axes, center = inertia(data, row, meshes)
        dt = float(data["timestep"].item())
        stride = round(.005 / dt)
        steps = np.rint(data["time"] / dt).astype(int)
        ids = np.flatnonzero((steps - steps[0]) % stride == 0)
        start = steps[ids[0]]
        n = len(ids) - 1
        if not np.array_equal(steps[ids], start + np.arange(n+1)*stride):
            raise ValueError("Missing 200 Hz frames")
        pose = data["block_pose"][ids]
        twist = data["block_velocity"][ids]
        rotation = Rotation.from_quat(pose[:, 3:], scalar_first=True)
        principal_frame = (rotation * Rotation.from_quat(axes, scalar_first=True)).as_matrix()
        world_inertia = (principal_frame * principal) @ principal_frame.transpose(0, 2, 1)
        angular = (world_inertia @ twist[:, 3:, None])[..., 0]
        # mj_objectVelocity for mjOBJ_BODY uses the inertial body frame origin.
        position = pose[:, :3] + rotation.apply(center)
        impulse = np.zeros((n, 3))
        moment = np.zeros_like(impulse)
        angular_impulse = np.zeros_like(impulse)
        if "contact_step" in data and "contact_torque_about_com" in data:
            offset = data["contact_step"] - start
            mask = (offset >= 0) & (offset < n*stride)
            index, substep = np.divmod(offset[mask], stride)
            j = data["contact_force"][mask] * dt
            np.add.at(impulse, index, j)
            np.add.at(moment, index, j * ((stride-substep)*dt)[:, None])
            np.add.at(angular_impulse, index, data["contact_torque_about_com"][mask]*dt)
        h = stride*dt
        drag = data["block_drag_force"]
        exact_drag = len(drag) >= start + n*stride
        if exact_drag:
            drag_substeps = drag[start:start+n*stride].reshape(n,stride,3)
            drag_j = drag_substeps.sum(axis=1)*dt
            drag_moment = (drag_substeps*np.arange(stride,0,-1)[None,:,None]).sum(axis=1)*dt**2
        elif len(drag) == len(steps):
            drag_j = (drag[ids[1:]]+drag[ids[:-1]])*(h/2)
            drag_moment = drag_j * (h/2)
        else:
            raise ValueError(f"Unexpected drag shape {drag.shape}")
        g = data["gravity"]
        linear_error = m*(np.diff(twist[:,:3],axis=0)-g*h)-impulse-drag_j
        angular_error = np.diff(angular,axis=0)-angular_impulse
        position_prediction = position[:-1]+h*twist[:-1,:3]+g*h*(h+dt)/2+(moment+drag_moment)/m
        return dict(windows=n, exact_drag=bool(exact_drag), mass_kg=m, com_offset_m=float(np.linalg.norm(center)),
                    linear_max=float(np.linalg.norm(linear_error,axis=1).max()),
                    angular_max=float(np.linalg.norm(angular_error,axis=1).max()),
                    position_max_m=float(np.linalg.norm(position_prediction-position[1:],axis=1).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-batch", type=int, default=0, help="Zero audits all episodes")
    args = parser.parse_args()
    dest = ROOT / "framework_1" / "reports"
    dest.mkdir(exist_ok=True)
    with (ROOT / "datasets/catalog/episodes.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    meshes = {path.name:path for path in (ROOT/"datasets").rglob("*.obj")}
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["batch_id"]].append(row)
    reports = []
    for batch, entries in grouped.items():
        for row in (entries[:args.per_batch] if args.per_batch else entries):
            ident = dict(batch=batch, episode=row["episode_id"], split=row["split"])
            try:
                reports.append(ident | audit(row, meshes))
            except (ValueError, KeyError, OSError) as exc:
                reports.append(ident | dict(error=str(exc)))
        print(batch, len(reports), flush=True)
    target = dest / ("oracle_sample.json" if args.per_batch else "oracle_full.json")
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(reports, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(target)
    failures = [entry for entry in reports if "error" in entry]
    print(f"{len(reports)} episodes, {len(failures)} errors. {target}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()


