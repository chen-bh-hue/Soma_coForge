"""Collect long single-gripper manipulation episodes with physical pad contact."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .environment_collision import CONTACT_FIELDS, DT, _assets, _contacts, _set_launch
from .flight_contact import (
    _apply_gripper_command, _intercept_reference, _observe, _plan_intercept, _smooth_transition,
)
from .free_flight import AIR_DENSITY, GRAVITY, RECORD_DT, _vector
from .grasp_collection import FINGER_DROP, PAD_RADIUS, _model


NAMES = ("settle", "translate", "rotate", "translate_and_rotate", "reorient")
STRIDE = round(RECORD_DT / DT)
KP = 650.
MAX_PAD_FORCE = 27.
SOURCE_FIELDS = ("gripper_open_width", "gripper_command", "gripper_pose", "block_pose", "block_velocity",
                 "planning_step", "planned_grasp_center_body", "planned_grasp_axis_body",
                 "planned_grasp_width", "planned_intercept_block_state")


def _model_for_hold(asset, source, friction, torsion, flat_pad_half_size):
    opening = float(source["gripper_open_width"])
    closed = source["gripper_command"][:, -1].min()
    start = source["gripper_pose"][0, :3]
    _, baseline = _model(asset, opening, closed, friction, start)
    root = ET.fromstring(baseline)
    root.set("model", f'{asset["asset_id"]}-sustained-grasp')
    # Permit compliant force targets beyond the mechanical joint travel.
    # The actual fingertips remain limited to a non-negative physical gap.
    travel = (opening - .001) / 2
    for joint in root.findall("worldbody/body[@name='gripper']/body/joint"):
        joint.set("range", _vector([0, travel]))
    for motor in root.findall("actuator/position"):
        motor.attrib.update(ctrlrange=_vector([0, travel + .05]), forcerange=_vector([-MAX_PAD_FORCE, MAX_PAD_FORCE]))
    if flat_pad_half_size is not None:
        for pad in root.findall("worldbody/body[@name='gripper']/body/geom[@type='sphere']"):
            pad.attrib.update(type="box", size=_vector(flat_pad_half_size))
    for pair in root.findall("contact/pair"):
        pair.attrib.update(condim="4" if torsion else "3", friction=_vector([friction, friction, torsion, 0, 0]))
    xml = ET.tostring(root, encoding="unicode")
    return mujoco.MjModel.from_xml_string(xml, assets={Path(asset["mesh"]).name: asset["mesh_bytes"]}), xml


def _coefficients(p0, v0, a0, p1, duration):
    v, a, distance = v0*duration, a0*duration**2, p1-p0
    return np.stack([p0, v, a/2, 10*distance-6*v-1.5*a, -15*distance+8*v+1.5*a, 6*distance-3*v-.5*a])


def _reference(coefficients, duration, phase):
    a, b, c, d, e, f = coefficients
    p = a + phase*(b + phase*(c + phase*(d + phase*(e + phase*f))))
    v = (b + phase*(2*c + phase*(3*d + phase*(4*e + phase*5*f))))/duration
    acc = (2*c + phase*(6*d + phase*(12*e + phase*20*f)))/duration**2
    return p, v, acc


def _actions(position, velocity, acceleration, rng, strength, trial):
    durations = np.r_[rng.integers(55, 70), rng.integers(81, 109, size=4)] * STRIDE
    durations = durations.astype(int)
    # Ease out of the intercept velocity before stationary and combined moves.
    settle_time = durations[0] * DT
    stop = position + .40 * settle_time * velocity + .045 * settle_time**2 * acceleration
    current, orientation = stop, Rotation.identity()
    specs = [(_coefficients(position, velocity, acceleration, stop, settle_time),
              orientation, np.zeros(3))]
    for i, duration in enumerate(durations[1:] * DT):
        # Dedicated translation, dedicated rotation and two subsequent reorientations.
        axis = np.eye(3)[(trial + i) % 3] * (-1 if rng.integers(2) else 1)
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        travel = direction * rng.uniform(.060, .115) * strength if i != 1 else np.zeros(3)
        spin = axis * np.deg2rad(rng.uniform(18, 42)) * strength if i else np.zeros(3)
        end = current + travel
        specs.append((_coefficients(current, np.zeros(3), np.zeros(3), end, duration), orientation, spin))
        current = end
        orientation = Rotation.from_rotvec(spin) * orientation
    return durations, specs


def _local_pose(block_pose, gripper_pose):
    rotation = Rotation.from_quat(gripper_pose[:, [4, 5, 6, 3]])
    block = Rotation.from_quat(block_pose[:, [4, 5, 6, 3]])
    p = rotation.inv().apply(block_pose[:, :3] - gripper_pose[:, :3])
    q = (rotation.inv() * block).as_quat()[:, [3, 0, 1, 2]]
    return np.column_stack([p, q])


def _episode(asset, source, rng, trial, attempt, *, flat_pads=False):
    mass0 = asset["mass_kg"]
    friction = (.65, .79, .93)[trial % 3] if attempt < 5 else .96
    torsion = (0., .0018, .0032, 0.)[trial % 4] if attempt < 8 else .0038
    strength = (.75, .92, 1.12, .84)[trial % 4] if attempt < 6 else .64
    effort = min(24., max(7., mass0*(11.5+3.*strength)/(2*friction) + rng.uniform(3.5, 6.5)))
    pad_half_size = None
    if flat_pads:
        edge = min(.035, max(.014, .30*asset["size_xyz_m"][0]))
        pad_half_size = np.array([edge, PAD_RADIUS, edge])
        if mass0 > .4:
            friction = max(.9, friction)
            strength *= .83
        demand = 36.+4.*strength if mass0 > .4 else 12.+3.*strength
        effort = min(25., max(3.5, mass0*demand/(2*friction)+rng.uniform(2.5,5.5)))
    model, xml = _model_for_hold(asset, source, friction, torsion, pad_half_size)
    data = mujoco.MjData(model)
    block, gripper = model.body("block").id, model.body("gripper").id
    tips = [model.site(name).id for name in ("left_tip", "right_tip")]
    motors = [model.actuator(name).id for name in ("left_motor", "right_motor")]
    pad_geom = {model.geom(name).id: i for i, name in enumerate(("left_pad", "right_pad"))}
    fingers = [model.joint(name).qposadr.item() for name in ("left_slide", "right_slide")]
    launch_pose, launch_velocity = source["block_pose"][0], source["block_velocity"][0]
    _set_launch(data, model, block, launch_pose, launch_velocity)
    open_width = float(source["gripper_open_width"])
    start = source["gripper_pose"][0, :3]
    plan_step = int(source["planning_step"])
    reduction = float(source["planned_intercept_block_state"][3] - source["gripper_command"][-1, 7])
    grasp_center = source["planned_grasp_center_body"]
    area = asset["area"]
    factor = -.5 * AIR_DENSITY * asset["drag_coefficient"]
    sphere = np.pi * (asset["size_xyz_m"][0] / 2)**2 if asset["family"] == "sphere" else None
    mass = float(model.body_mass[block])
    max_steps = round(3.35 / DT)

    def drag_for(v, rotation):
        area_speed = sphere*np.linalg.norm(v) if sphere is not None else .5*np.abs(area @ (rotation.T @ v)).sum()
        return factor * area_speed * v

    states, commands, wrenches, loads, efforts, raw_ctrl, drag_history, rows = [], [], [], [], [], [], [], []
    sample_steps = []
    planning_state, plan, action_start = None, None, None
    boundaries = np.empty(0, dtype=int)
    bilateral_streak = 0
    lost_streak = 0
    current_stage = 0
    contact_pads = []
    wrench_buf = np.empty(6)
    for step in range(max_steps + 1):
        mujoco.mj_step1(model, data)
        if step % STRIDE == 0:
            states.append(_observe(model, data, block, gripper, tips))
            sample_steps.append(step)
        if action_start is not None and step == boundaries[-1]:
            break
        observed_velocity = data.qvel[:3]
        elapsed = (step - plan_step) * DT
        if step == plan_step:
            planning_state = _observe(model, data, block, gripper, tips)
            initial_basis = data.xmat[block].reshape(3,3).copy()
            initial_omega = planning_state["block_velocity"][3:]

            def offset(t):
                attitude = Rotation.from_rotvec(initial_omega*t).as_matrix() @ initial_basis
                return attitude @ grasp_center + np.array([0.,0.,FINGER_DROP])

            try:
                plan = _plan_intercept(model, data, block, gripper, area, grip_offset=offset,
                                       drag_callback=drag_for, maximum_time=.175)
            except RuntimeError:
                return "intercept_unreachable"
        if plan is not None and action_start is None and step % STRIDE == 0:
            if elapsed >= plan[0] + .032 and bilateral_streak >= round(.013/DT):
                action_start = step
                position, velocity, acceleration = _intercept_reference(model, plan, elapsed, speed_drop=reduction)
                lengths, actions = _actions(position, velocity, acceleration, rng, strength, trial)
                boundaries = action_start + np.r_[0,np.cumsum(lengths)]
            elif elapsed > plan[0] + .095:
                return "no_bilateral_acquisition"
        orientation, omega = None, None
        if plan is None:
            position, velocity, acceleration, aperture = start, np.zeros(3), np.zeros(3), open_width
        elif action_start is None:
            position, velocity, acceleration = _intercept_reference(model, plan, elapsed, speed_drop=reduction)
            source_index = min(step, len(source["gripper_command"])-1)
            aperture = source["gripper_command"][source_index,-1]
        else:
            if step == boundaries[current_stage + 1]:
                current_stage += 1
            length = lengths[current_stage]*DT
            u = (step-boundaries[current_stage])*DT/length
            coeffs, attitude, spin = actions[current_stage]
            position, velocity, acceleration = _reference(coeffs, length, u)
            fraction = u**3*(10-15*u+6*u*u)
            orientation = Rotation.from_rotvec(spin*fraction) * attitude
            omega = spin * (30*u*u*(1-u)**2/length)
            aperture = float(source["gripper_command"][:, -1].min())
        command, applied = _apply_gripper_command(model, data, gripper, motors, position, velocity,
            acceleration, aperture, open_width=open_width, orientation=orientation, angular_velocity=omega)
        finger_targets = data.ctrl[motors].copy()
        if action_start is not None:
            blend = _smooth_transition((step-action_start)*DT, 0., .070)
            finger_targets = (1-blend)*finger_targets + blend*(data.qpos[fingers]+effort/KP)
            data.ctrl[motors] = finger_targets
            command[-1] = open_width - finger_targets.sum()
        drag = drag_for(observed_velocity, data.xmat[block].reshape(3,3))
        data.xfrc_applied[block, :3] = drag
        endpoints = data.site_xpos[tips]
        direction = endpoints[1] - endpoints[0]
        unit = direction / np.linalg.norm(direction)
        commands.append(command)
        wrenches.append(applied)
        raw_ctrl.append(finger_targets)
        drag_history.append(drag)
        com = data.xipos[block].copy()
        mujoco.mj_step2(model, data)
        efforts.append(data.actuator_force[motors].copy())
        lo = len(rows)
        _contacts(model, data, step, block, com, rows, wrench_buf)
        inward = np.zeros(2)
        for row in rows[lo:]:
            g1, g2 = row[1]
            pad = pad_geom[g1] if g1 in pad_geom else pad_geom[g2]
            contact_pads.append(pad)
            inward[pad] += (1 if pad == 0 else -1) * float(unit @ row[4])
        loads.append(inward)
        bilateral_streak = bilateral_streak + 1 if np.all(inward > .5) else 0
        if action_start is not None:
            lost_streak = 0 if bilateral_streak else lost_streak + 1
            if lost_streak > round(.014/DT):
                return "lost_bilateral_grasp"
    if action_start is None or step != boundaries[-1] or not rows:
        return "incomplete_actions"
    result = {key: np.stack([s[key] for s in states]) for key in states[0]}
    result["time"] = np.asarray(sample_steps) * DT
    physical_load = np.stack(loads)
    bilateral = np.all(physical_load > .5, axis=1)
    if bilateral[action_start:].mean() < .97 or not bilateral[-1]:
        return "incomplete_hold"
    for key in ("block_velocity", "tip_line_velocity"):
        accel = np.diff(result[key], axis=0) / RECORD_DT
        result[key.replace("velocity","acceleration")] = np.vstack((accel[0],accel))
    relation = _local_pose(result["block_pose"], result["gripper_pose"])
    hold_index = action_start // STRIDE
    displacement = np.linalg.norm(relation[:, :3] - relation[hold_index, :3], axis=1)
    relative_attitude = Rotation.from_quat(relation[:, [4,5,6,3]])
    turn = (relative_attitude[hold_index].inv() * relative_attitude).magnitude()
    max_displacement = float(displacement[hold_index:].max())
    # Substantial rolling/pivoting inside the jaws is useful training data.
    # Check geometric capture at the fingertips instead of enforcing a fixed pose.
    capture_distance = np.linalg.norm(result["block_pose"][hold_index:, :3] -
                                      result["tip_line_center"][hold_index:], axis=1)
    capture_radius = .5 * np.linalg.norm(asset["size_xyz_m"]) + .015
    if capture_distance.max() > capture_radius:
        return "outside_capture_region"
    contacts = {f"contact_{key}": np.asarray(values) for key, values in zip(CONTACT_FIELDS, zip(*rows))}
    drag_history = np.stack(drag_history)
    delta_momentum = mass * (result["block_velocity"][-1, :3] - launch_velocity[:3] - GRAVITY * step * DT)
    impulse = DT * (contacts["contact_force"].sum(axis=0) + drag_history.sum(axis=0))
    residual = float(np.linalg.norm(delta_momentum - impulse))
    if residual > 1e-7:
        raise RuntimeError(f"Momentum residual exceeds tolerance: {residual:g}")
    first_contact = int(contacts["contact_step"][0])
    if first_contact <= plan_step or np.linalg.norm(planning_state["tip_line_velocity"][:3]) > 1e-7:
        return "early_contact"
    idx = boundaries // STRIDE
    result.update(contacts, contact_pad_id=np.asarray(contact_pads,dtype=np.int8),
                  contact_time=contacts["contact_step"]*DT, gripper_command=np.stack(commands),
                  gripper_applied_wrench=np.stack(wrenches), finger_servo_target=np.stack(raw_ctrl),
                  finger_actuator_force=np.stack(efforts), pad_inward_force=physical_load, bilateral_grasp_mask=bilateral,
                  block_drag_force=drag_history, physics_step_at_frame=np.asarray(sample_steps), timestep=DT,
                  record_dt=RECORD_DT, gravity=GRAVITY, action_names=np.asarray(NAMES), action_boundary_step=boundaries,
                  action_boundary_time=boundaries*DT, action_block_pose=result["block_pose"][idx],
                  action_block_velocity=result["block_velocity"][idx], action_gripper_pose=result["gripper_pose"][idx],
                  action_gripper_velocity=result["tip_line_velocity"][idx], block_pose_in_gripper=relation,
                  relative_displacement=displacement, relative_rotation_rad=turn,
                  surface_friction=friction, torsional_friction_m=torsion, finger_load_target=effort, motion_strength=strength,
                  planning_step=plan_step, planning_block_pose=planning_state["block_pose"],
                  planning_block_velocity=planning_state["block_velocity"], planned_intercept_time=(plan_step*DT+plan[0]),
                  first_contact_time=first_contact*DT, pad_radius=PAD_RADIUS, finger_drop=FINGER_DROP,
                  gripper_open_width=open_width, planned_grasp_width=source["planned_grasp_width"],
                  mass_kg=mass, principal_inertia_kg_m2=model.body_inertia[block].copy(), scene_xml=xml)
    if pad_half_size is not None:
        result.update(finger_pad_shape="box", finger_pad_half_size=pad_half_size)
    return result, dict(duration_s=step*DT, hold_duration_s=(step-action_start)*DT, hold_start_s=action_start*DT,
                        first_contact_s=first_contact*DT, contact_rows=len(rows), frames=len(result["time"]),
                        bilateral_fraction=float(bilateral[action_start:].mean()),
                        max_relative_displacement_m=max_displacement,
                        max_relative_rotation_rad=float(turn[hold_index:].max()),
                        surface_friction=friction, torsional_friction_m=torsion,
                        finger_pad_shape="box" if flat_pads else "sphere",
                        finger_pad_half_size=pad_half_size.tolist() if flat_pads else [PAD_RADIUS]*3,
                        linear_momentum_residual_N_s=residual)


def _collect_asset(task):
    root, output, asset, source_rows, seed, indices, flat_pads = task
    rng = np.random.default_rng(seed)
    sources = []
    for row in source_rows:
        with np.load(root / row["file"], allow_pickle=False) as data:
            sources.append({k:data[k] for k in SOURCE_FIELDS})
    rows, missing, rejected = [], [], Counter()
    for trial in indices:
        for attempt in range(1,19):
            index = (trial + attempt - 1) % len(sources)
            result = _episode(asset, sources[index], rng, trial, attempt, flat_pads=flat_pads)
            if not isinstance(result,str):
                break
            rejected[result] += 1
        else:
            missing.append(dict(asset_id=asset["asset_id"],trial=trial))
            continue
        data, summary = result
        episode_id = f'{asset["asset_id"]}-sustain-{trial+1:02d}'
        path = f"episodes/{episode_id}.npz"
        source_id = source_rows[index]["episode_id"]
        np.savez_compressed(output/path, **data, asset_id=asset["asset_id"], schema_version=1, source_episode_id=source_id)
        rows.append(dict(episode_id=episode_id, asset_id=asset["asset_id"], split=asset["split"], file=path,
                         source_episode_id=source_id, attempts=attempt, **summary))
    return asset["asset_id"], rows, missing, rejected


def collect(source, output, seed, jobs, trials, per_family, retry_missing=False):
    original = json.loads((source/"manifest.json").read_text(encoding="utf-8"))
    inventory = _assets(source, original)
    output.mkdir(parents=True,exist_ok=True)
    prior = None
    pending = {}
    if retry_missing:
        prior = json.loads((output/"manifest.json").read_text(encoding="utf-8"))
        if prior["stage"] != "single_gripper_sustained_no_environment":
            raise ValueError("Output is a different dataset.")
        for case in prior["unfilled_cases"]:
            pending.setdefault(case["asset_id"], []).append(case["trial"])
        if not pending:
            return prior["summary"]
    else:
        if any(output.iterdir()):
            raise ValueError(f"Output directory must be empty: {output}")
        shutil.copytree(source/"models",output/"models")
        (output/"episodes").mkdir()
    tasks, families = [], Counter()
    for i, asset in enumerate(inventory.values()):
        if retry_missing and asset["asset_id"] not in pending:
            continue
        family = asset["family"]
        if per_family and families[family] >= per_family:
            continue
        families[family] += 1
        clips = [row for row in original["episodes"] if row["asset_id"]==asset["asset_id"]]
        indices = pending[asset["asset_id"]] if retry_missing else range(trials)
        tasks.append((source,output,asset,clips,[seed,i],indices,retry_missing and family=="sphere"))
    rows = list(prior["episodes"]) if prior else []
    missing = []
    rejects = Counter(prior["summary"]["rejected_attempts"]) if prior else Counter()
    with (ProcessPoolExecutor(max_workers=jobs) if jobs>1 else nullcontext()) as pool:
        results = pool.map(_collect_asset,tasks) if pool else map(_collect_asset,tasks)
        for asset_id, episodes, gaps, rejected in results:
            rows.extend(episodes); missing.extend(gaps); rejects.update(rejected)
            print(f"{asset_id}: {len(episodes)}/{len(episodes)+len(gaps)}; total {len(rows)}",flush=True)
    rows.sort(key=lambda row:row["episode_id"])
    summary = {"asset_count":len({row["asset_id"] for row in rows}),"episode_count":len(rows),
               "frame_count":sum(row["frames"] for row in rows),"contact_rows":sum(row["contact_rows"] for row in rows),
               "episodes_by_split":dict(Counter(row["split"] for row in rows)),
               "rejected_attempts":dict(rejects),"unfilled_cases":len(missing)}
    manifest = dict(schema_version=1,stage="single_gripper_sustained_no_environment",seed=prior["seed"] if prior else seed,
        retry_seeds=[*prior.get("retry_seeds",[]),seed] if prior else [],
        source_manifest=(source/"manifest.json").as_posix(),physics_dt_s=DT,record_dt_s=RECORD_DT,
        mujoco_version=mujoco.__version__,frames=original["frames"],assets=original["assets"],
        action_names=list(NAMES),episodes=rows,summary=summary,unfilled_cases=missing)
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path("datasets/single_gripper_v1"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=20261219)
    parser.add_argument("--jobs",type=int,default=1)
    parser.add_argument("--trials",type=int,default=16)
    parser.add_argument("--limit-per-family",type=int)
    parser.add_argument("--retry-missing",action="store_true")
    args=parser.parse_args()
    if args.seed<0 or min(args.jobs,args.trials,args.limit_per_family or 1)<1:
        parser.error("Use a nonnegative seed and positive worker, trial and model counts.")
    print(json.dumps(collect(args.source,args.out,args.seed,args.jobs,args.trials,args.limit_per_family,
                             args.retry_missing),indent=2))


if __name__=="__main__":
    main()
