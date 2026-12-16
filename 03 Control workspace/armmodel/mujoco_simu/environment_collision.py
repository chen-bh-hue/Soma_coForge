"""Collect contact-rich, gripper-free episodes using the free-flight asset inventory."""

from __future__ import annotations

import argparse
from copy import deepcopy
from collections import Counter
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .free_flight import AIR_DENSITY, GRAVITY, RECORD_DT, Shape, _drag_area_vectors, _vector


DT = .0005
SCENARIOS = ("floor", "wall", "fixed_block", "free_block")
FRICTION_LEVELS = (.2, .5, .8)
SOLIMP = (.90, .95, .001, .5, 2.)
EVENT_GAP = .005


def _mesh(path):
    vertices, faces = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            vertices.append([float(x) for x in line.split()[1:]])
        elif line.startswith("f "):
            faces.append([int(x) - 1 for x in line.split()[1:]])
    return np.array(vertices), np.array(faces)


def _assets(source, manifest):
    result = {}
    for info in manifest["assets"]:
        vertices, faces = _mesh(source / info["mesh"])
        result[info["asset_id"]] = {
            **info,
            "xml": ET.parse(source / info["mjcf"]).getroot(),
            "area": _drag_area_vectors(Shape(vertices, faces, (), info["drag_coefficient"])),
            "mesh_bytes": (source / info["mesh"]).read_bytes(),
        }
    return result


def _quat(rotation):
    return rotation.as_quat()[[3, 0, 1, 2]]


def _scenario(kind, trial, rng):
    friction = float(FRICTION_LEVELS[trial % len(FRICTION_LEVELS)])
    softness = (.003, float(rng.uniform(.52, 1.05)))
    rotation = Rotation.random(random_state=rng)
    angular = rng.normal(0, (2, 5, 8, 11)[trial % 4], 3)
    offset = rng.uniform(-.009, .009, 2)
    env_quat = _quat(Rotation.random(random_state=rng)) if "block" in kind else np.array([1., 0, 0, 0])
    env_velocity = np.zeros(6)
    env_half_size = []
    if kind == "floor":
        env_position = np.zeros(3)
        position = np.r_[rng.uniform(-.15, .15, 2), rng.uniform(.43, .68)]
        linear = np.r_[rng.uniform(-1.6, 1.6, 2), rng.uniform(-3.1, -.3)]
        duration = .76
    elif kind == "wall":
        env_position = np.array([.24, 0., .65])
        env_half_size = [.024, .54, .56]
        yaw = rng.uniform(-.48, .48)
        env_rotation = Rotation.from_rotvec([0, 0, yaw])
        env_quat = _quat(env_rotation)
        # Work in the slab frame so all orientations aim at its near face.
        x_gap = rng.uniform(.24, .38)
        normal_speed = rng.uniform(1.8, 4.8)
        tangential_speed = rng.uniform(-1.35, 1.35)
        aim_time = x_gap / normal_speed
        linear = env_rotation.apply([normal_speed, tangential_speed, rng.uniform(-.35, .8)])
        position = env_position + env_rotation.apply([-x_gap, rng.uniform(-.22, .22), 0])
        position[2] += -linear[2] * aim_time - .5 * GRAVITY[2] * aim_time**2
        duration = .58
    else:
        env_position = np.array([.19, 0., .83])
        x_gap = rng.uniform(.22, .32)
        relative_speed = rng.uniform(1.7, 4.9)
        aim_time = x_gap / relative_speed
        if kind == "free_block":
            env_velocity = np.r_[rng.uniform(-.55, .55, 3), rng.normal(0, 3, 3)]
        linear = env_velocity[:3] + np.array([relative_speed, rng.uniform(-.55, .55), rng.uniform(-.45, .65)])
        position = env_position + np.r_[-x_gap, offset] - (linear - env_velocity[:3]) * aim_time * [0, 1, 1]
        if kind == "fixed_block":
            position -= .5 * GRAVITY * aim_time**2
        duration = .59
    return dict(kind=kind, friction=friction, solref=softness, duration=duration,
                target_pose=np.r_[position, _quat(rotation)], target_vel=np.r_[linear, angular],
                env_pose=np.r_[env_position, env_quat], env_vel=env_velocity,
                env_half_size=np.array(env_half_size))


def _model(target, counterpart, spec):
    root = deepcopy(target["xml"])
    root.set("model", f'{target["asset_id"]}-{spec["kind"]}')
    root.find("option").attrib.update(timestep=str(DT), integrator="Euler", cone="elliptic",
                                     iterations="70", tolerance="1e-11")
    world = root.find("worldbody")
    target_body = world.find("body")
    target_body.set("name", "target")
    if counterpart:
        env_body = deepcopy(counterpart["xml"].find("worldbody/body"))
        env_body.set("name", "environment")
        if spec["kind"] != "free_block":
            env_body.remove(env_body.find("freejoint"))
        else:
            env_body.find("freejoint").set("name", "environment_free")
        if counterpart["xml"].find("asset/mesh") is not None:
            asset = root.find("asset")
            if asset is None:
                asset = ET.SubElement(root, "asset")
            body_mesh = deepcopy(counterpart["xml"].find("asset/mesh"))
            body_mesh.set("name", "environment_mesh")
            asset.append(body_mesh)
            for geom in env_body.findall("geom"):
                if geom.get("type") == "mesh":
                    geom.set("mesh", "environment_mesh")
        world.append(env_body)
    else:
        env_body = ET.SubElement(world, "body", name="environment")
        if spec["kind"] == "floor":
            ET.SubElement(env_body, "geom", type="plane", size="0 0 .08")
        else:
            ET.SubElement(env_body, "geom", type="box", size=_vector(spec["env_half_size"]))
    env_body.set("pos", _vector(spec["env_pose"][:3]))
    env_body.set("quat", _vector(spec["env_pose"][3:]))
    pairs = ET.SubElement(root, "contact")
    for entity, body in enumerate((target_body, env_body)):
        for index, geom in enumerate(body.findall("geom")):
            geom.attrib.update(name=f"entity{entity}_geom{index}", contype="0", conaffinity="0")
    for g1 in target_body.findall("geom"):
        for g2 in env_body.findall("geom"):
            mu = spec["friction"]
            ET.SubElement(pairs, "pair", geom1=g1.get("name"), geom2=g2.get("name"), condim="3",
                          friction=_vector([mu, mu, 0., 0., 0.]), solref=_vector(spec["solref"]),
                          solimp=_vector(SOLIMP), margin="0", gap="0")
    xml = ET.tostring(root, encoding="unicode")
    files = {Path(asset["mesh"]).name: asset["mesh_bytes"] for asset in (target, counterpart) if asset}
    return mujoco.MjModel.from_xml_string(xml, assets=files), xml


def _set_launch(data, model, body, pose, velocity):
    joint = model.body_jntadr[body]
    q, v = model.jnt_qposadr[joint], model.jnt_dofadr[joint]
    data.qpos[q:q + 7] = pose
    data.qvel[v:v + 3] = velocity[:3]
    rotation = Rotation.from_quat(pose[[4, 5, 6, 3]])
    data.qvel[v + 3:v + 6] = rotation.inv().apply(velocity[3:])
    return q, v


CONTACT_FIELDS = ("step", "geom", "point", "normal", "force", "torque",
                  "torque_about_com", "friction", "distance")


def _cross3(a, b):
    ax, ay, az = a
    bx, by, bz = b
    return np.array((ay*bz-az*by, az*bx-ax*bz, ax*by-ay*bx))


def _contacts(model, data, step, target, com, rows, wrench):
    for i in range(data.ncon):
        contact = data.contact[i]
        if contact.efc_address < 0:
            continue
        mujoco.mj_contactForce(model, data, i, wrench)
        if wrench[0] <= 0:
            continue
        sign = 1 if model.geom_bodyid[contact.geom2] == target else -1
        frame = contact.frame.reshape(3, 3)
        force, torque = sign * (wrench[:3] @ frame), sign * (wrench[3:] @ frame)
        point = contact.pos.copy()
        rows.append((step, [contact.geom1, contact.geom2], point, sign * frame[0].copy(),
                     force, torque, torque + _cross3(point - com, force),
                     contact.friction.copy(), float(contact.dist)))


def _events(steps, velocity, pose, drag, force, torque, masses):
    unique = np.unique(steps)
    groups = np.split(unique, np.flatnonzero(np.diff(unique) > round(EVENT_GAP / DT) + 1) + 1)
    starts = np.array([group[0] for group in groups])
    ends = np.array([group[-1] + 1 for group in groups])
    # End is the boundary immediately after the last force-producing substep.
    finished = ends + round(EVENT_GAP / DT) <= len(velocity) - 1
    loaded_duration = np.array([len(group) * DT for group in groups])
    force_impulse, torque_impulse = [], []
    residual_max = 0.
    for start, end in zip(starts, ends):
        rows = (steps >= start) & (steps < end)
        impulse = DT * force[rows].sum(axis=0)
        force_impulse.append(impulse)
        torque_impulse.append(DT * torque[rows].sum(axis=0))
        for i, mass in enumerate(masses):
            dv = velocity[end, i, :3] - velocity[start, i, :3] - GRAVITY * (end - start) * DT
            expected = (1 if i == 0 else -1) * impulse + DT * drag[start:end, i].sum(axis=0)
            residual_max = max(residual_max, float(np.linalg.norm(mass * dv - expected)))
    if residual_max > 1e-7:
        raise RuntimeError(f"Contact impulse disagrees with momentum change: {residual_max:g} N·s.")
    return dict(event_start_step=starts, event_end_step=ends, event_complete=finished,
                event_loaded_duration=loaded_duration,
                event_kind=np.where((loaded_duration >= .05) | ~finished, "sustained", "impact"),
                event_start_time=starts * DT, event_end_time=ends * DT,
                event_pose_before=pose[starts], event_pose_after=pose[ends],
                event_velocity_before=velocity[starts], event_velocity_after=velocity[ends],
                event_impulse=np.asarray(force_impulse), event_angular_impulse=np.asarray(torque_impulse)), residual_max


def _episode(target, counterpart, spec):
    model, xml = _model(target, counterpart, spec)
    data = mujoco.MjData(model)
    body, env = model.body("target").id, model.body("environment").id
    is_free = spec["kind"] == "free_block"
    dynamic = [body, env] if is_free else [body]
    masses = model.body_mass[dynamic]
    source_assets = [target, counterpart] if is_free else [target]
    addresses = [_set_launch(data, model, body, spec["target_pose"], spec["target_vel"])]
    if is_free:
        addresses.append(_set_launch(data, model, env, spec["env_pose"], spec["env_vel"]))
    stride = round(RECORD_DT / DT)
    steps = round(spec["duration"] / RECORD_DT) * stride
    pose = np.empty((steps + 1, 2, 7))
    velocity = np.zeros((steps + 1, 2, 6))
    drag = np.zeros((steps + 1, 2, 3))
    qpos, qvel = np.empty((steps + 1, model.nq)), np.empty((steps + 1, model.nv))
    matrix, wrench = np.empty(9), np.empty(6)
    rows = []
    pose[:, 1] = spec["env_pose"]
    for step in range(steps + 1):
        qpos[step], qvel[step] = data.qpos, data.qvel
        if step < steps:
            mujoco.mj_step1(model, data)
        for i, ((q, v), b, asset) in enumerate(zip(addresses, dynamic, source_assets)):
            pose[step, i] = data.qpos[q:q + 7]
            mujoco.mju_quat2Mat(matrix, data.qpos[q + 3:q + 7])
            basis = matrix.reshape(3, 3)
            linear = data.qvel[v:v + 3]
            velocity[step, i, :3], velocity[step, i, 3:] = linear, basis @ data.qvel[v + 3:v + 6]
            local_velocity = basis.T @ linear
            area_speed = (.5 * np.abs(asset["area"] @ local_velocity).sum()
                          if asset["family"] != "sphere" else
                          np.pi * (asset["size_xyz_m"][0] / 2)**2 * np.linalg.norm(linear))
            drag[step, i] = -.5 * AIR_DENSITY * asset["drag_coefficient"] * area_speed * linear
            data.xfrc_applied[b, :3] = drag[step, i]
        if step < steps:
            com = data.xipos[body].copy()
            mujoco.mj_step2(model, data)
            _contacts(model, data, step, body, com, rows, wrench)
    if not rows or rows[0][0] < 2:
        return None
    if not all(np.isfinite(a).all() for a in (pose, velocity, qpos, qvel)):
        raise RuntimeError("Non-finite simulation state.")
    contact = {f"contact_{key}": np.asarray(values) for key, values in zip(CONTACT_FIELDS, zip(*rows))}
    normal_force = (contact["contact_normal"] * contact["contact_force"]).sum(axis=1)
    if np.any(normal_force <= 0):
        raise RuntimeError("Invalid direction for a solved normal contact force.")
    frames = np.arange(0, steps + 1, stride)
    a_substep = np.diff(velocity, axis=0) / DT
    a_output = np.diff(velocity[frames], axis=0) / RECORD_DT
    a_sampled = a_substep[np.minimum(frames, steps - 1)]
    a_average = np.concatenate((a_output[:1], a_output))
    events, residual = _events(contact["contact_step"], velocity, pose, drag, contact["contact_force"],
                               contact["contact_torque_about_com"], masses)
    geom_entity = (model.geom_bodyid == env).astype(np.int8)
    return {
        **contact, **events, "contact_time": contact["contact_step"] * DT,
        "contact_entity": geom_entity[contact["contact_geom"]],
        "contact_overlap": np.maximum(-contact["contact_distance"], 0.),
        "time": frames * DT, "qpos": qpos[frames], "qvel": qvel[frames],
        "block_pose": pose[frames, 0], "block_velocity": velocity[frames, 0],
        "block_acceleration": a_sampled[:, 0], "block_acceleration_avg": a_average[:, 0],
        "block_drag_force": drag[frames, 0], "initial_pose": pose[0, 0],
        "initial_velocity": velocity[0, 0], "initial_acceleration": a_sampled[0, 0],
        "environment_pose": pose[frames, 1], "environment_velocity": velocity[frames, 1],
        "environment_acceleration": a_sampled[:, 1], "environment_drag_force": drag[frames, 1],
        "environment_half_size": spec["env_half_size"], "environment_dynamic": is_free,
        "environment_mass_kg": masses[1] if is_free else np.nan,
        "environment_principal_inertia_kg_m2": model.body_inertia[env] if is_free else np.full(3, np.nan),
        "environment_principal_axes_quat_wxyz": model.body_iquat[env] if is_free else np.full(4, np.nan),
        "mass_kg": masses[0], "principal_inertia_kg_m2": model.body_inertia[body].copy(),
        "principal_axes_quat_wxyz": model.body_iquat[body].copy(),
        "environment_kind": spec["kind"], "surface_friction": spec["friction"],
        "contact_solref": np.array(spec["solref"]), "contact_solimp": np.array(SOLIMP),
        "timestep": DT, "record_dt": RECORD_DT, "gravity": GRAVITY, "scene_xml": xml,
    }, residual


def collect(source, output, seed, trials, asset_limit=None):
    source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    assets = _assets(source, source_manifest)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Output directory must be empty: {output}")
    shutil.copytree(source / "models", output / "models")
    episodes_dir = output / "episodes"
    episodes_dir.mkdir()
    rng = np.random.default_rng(seed)
    manifest = {
        "schema_version": 2, "stage": "no_grippers_environment_contact", "seed": seed,
        "source_manifest": source.resolve().as_posix(), "mujoco_version": mujoco.__version__,
        "physics_dt_s": DT, "record_dt_s": RECORD_DT, "gravity_m_s2": GRAVITY.tolist(),
        "air_density_kg_m3": AIR_DENSITY, "event_gap_s": EVENT_GAP,
        "optional_model_inputs": ["surface_friction"], "entity_order": ["target", "environment"],
        "frames": source_manifest["frames"], "assets": source_manifest["assets"], "episodes": [],
    }
    selected = list(assets.values()) if asset_limit is None else list(assets.values())[:asset_limit]
    for kind in SCENARIOS:
        for asset in selected:
            pool = [other for other in assets.values() if other["split"] == asset["split"]
                    and other["asset_id"] != asset["asset_id"]]
            for trial in range(trials):
                other = pool[rng.integers(len(pool))] if "block" in kind else None
                for attempt in range(1, 13):
                    spec = _scenario(kind, trial, rng)
                    output_data = _episode(asset, other, spec)
                    if output_data is not None:
                        break
                else:
                    raise RuntimeError(f'No collision found after 12 launches: {asset["asset_id"]} {kind}.')
                data, residual = output_data
                asset_id, other_id = asset["asset_id"], other["asset_id"] if other else ""
                episode_id = f"{asset_id}-{kind}-{trial + 1:02d}"
                relative = f"episodes/{episode_id}.npz"
                np.savez_compressed(output / relative, **data, asset_id=asset_id,
                                    environment_asset_id=other_id, schema_version=2)
                manifest["episodes"].append({
                    "episode_id": episode_id, "file": relative, "asset_id": asset_id,
                    "environment_asset_id": other_id, "environment_kind": kind,
                    "environment_dynamic": bool(data["environment_dynamic"]),
                    "environment_initial_pose": spec["env_pose"].tolist(),
                    "environment_initial_velocity": spec["env_vel"].tolist(),
                    "environment_half_size_m": spec["env_half_size"].tolist(),
                    "surface_friction": spec["friction"], "contact_solref": list(spec["solref"]),
                    "contact_solimp": list(SOLIMP), "split": asset["split"], "frames": len(data["time"]),
                    "first_contact_s": float(data["event_start_time"][0]), "event_count": len(data["event_start_step"]),
                    "contact_rows": len(data["contact_step"]), "launch_attempts": attempt,
                    "linear_momentum_residual_N_s": residual,
                })
        print(f"{kind}: {len(selected) * trials} trajectories", flush=True)
    manifest["summary"] = {
        "asset_count": len(selected), "episode_count": len(manifest["episodes"]),
        "frame_count": sum(ep["frames"] for ep in manifest["episodes"]),
        "contact_rows": sum(ep["contact_rows"] for ep in manifest["episodes"]),
        "events": sum(ep["event_count"] for ep in manifest["episodes"]),
        "episodes_by_split": dict(Counter(ep["split"] for ep in manifest["episodes"])),
        "episodes_by_kind": dict(Counter(ep["environment_kind"] for ep in manifest["episodes"])),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest["summary"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("datasets/free_flight_v1"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--trials", type=int, default=4, help="Trajectories per asset and scenario.")
    parser.add_argument("--asset-limit", type=int, help="Use a limited asset inventory for a pilot run.")
    args = parser.parse_args()
    if args.seed < 0 or args.trials < 1 or (args.asset_limit is not None and args.asset_limit < 1):
        parser.error("Use a non-negative seed and positive trial and asset counts.")
    print(json.dumps(collect(args.source, args.out, args.seed, args.trials, args.asset_limit), indent=2))
    print(f"Saved {args.out.resolve()}")


if __name__ == "__main__":
    main()
