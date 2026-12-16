"""Build an offline, single-file viewer for an environment collision dataset."""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import zlib

import numpy as np

from .environment_collision import _mesh


TEMPLATE = Path(__file__).with_name("model") / "environment_viewer.html"


def _rounded(array):
    return np.round(array, 4).tolist()


def _preview(data):
    time = data["time"]
    record = np.arange(0, len(time), 4)
    frames = {round(float(time[i]), 6): np.r_[data["block_pose"][i], data["environment_pose"][i],
                                             data["block_velocity"][i], data["block_acceleration_avg"][i]]
              for i in np.unique(np.r_[record, len(time) - 1])}
    for edge in ("before", "after"):
        times = data["event_start_time" if edge == "before" else "event_end_time"]
        for t, poses, velocities in zip(times, data[f"event_pose_{edge}"], data[f"event_velocity_{edge}"]):
            i = min(len(time) - 1, int(np.searchsorted(time, t)))
            frames[round(float(t), 6)] = np.r_[poses[0], poses[1], velocities[0],
                                                data["block_acceleration_avg"][i]]
    contact_time = data["contact_time"]
    force = data["contact_force"]
    magnitude = np.linalg.norm(force, axis=1)
    first_contact, final_contact = contact_time[0], contact_time[-1]
    contact_step = data["contact_step"]
    frame_rows = []
    for t, state in sorted(frames.items()):
        arrows = []
        if first_contact - 1e-9 <= t <= final_contact + 1e-9:
            lo, hi = np.searchsorted(contact_time, [t - .00001, t + .006])
            if hi > lo:
                peak = lo + int(np.argmax(magnitude[lo:hi]))
                a, b = np.searchsorted(contact_step, contact_step[peak], side="left"), np.searchsorted(
                    contact_step, contact_step[peak], side="right")
                candidates = np.arange(a, b)
                selected = candidates[np.argsort(magnitude[a:b])[-4:][::-1]]
                arrows = _rounded(np.c_[data["contact_point"][selected], force[selected],
                                        contact_time[selected]])
        frame_rows.append([*(_rounded(np.r_[t, state])), arrows])
    events = [
        [round(float(start), 6), round(float(end), 6), str(kind), bool(complete),
         _rounded(before[0]), _rounded(after[0]), _rounded(impulse)]
        for start, end, kind, complete, before, after, impulse in zip(
            data["event_start_time"], data["event_end_time"], data["event_kind"], data["event_complete"],
            data["event_velocity_before"], data["event_velocity_after"], data["event_impulse"])
    ]
    return frame_rows, events


def _grasp_preview(data, mixed=False):
    time = data["time"]
    contact = data["contact_step"]
    selected = np.r_[np.arange(0, len(time), 24), len(time) - 1, data["phase_step"],
                     data["planning_step"], contact[0]]
    if mixed:
        selected = np.r_[selected, data["event_start_step"], data["event_end_step"]]
    indices = np.unique(selected)
    forces = data["contact_force"]
    force_norm = np.linalg.norm(forces, axis=1)
    points, dt = data["contact_point"], data["timestep"].item()
    phase_time, phase_velocity = data["phase_time"], data["phase_block_velocity"]
    contact_source = data["contact_source"] if mixed else np.zeros(len(contact))
    environment_pose = data["environment_pose"] if mixed else None
    state = np.c_[time, data["block_pose"], data["gripper_pose"],
                  data["block_velocity"], data["block_acceleration"]]
    fingertips = np.c_[data["tip_endpoints"].reshape(len(time), 6), data["opening"]]
    inputs = np.c_[data["gripper_command"][:, -1], data["pad_inward_force"]]
    frames = []
    for i in indices:
        lo, hi = np.searchsorted(contact, [i, i + 8])
        arrows = []
        if hi > lo:
            peak = lo + int(np.argmax(force_norm[lo:hi]))
            same = np.flatnonzero(contact == contact[peak])
            selected = same[np.argsort(force_norm[same])[-4:][::-1]]
            arrows = _rounded(np.c_[points[selected], forces[selected], contact[selected] * dt,
                                    contact_source[selected]])
        command_i = min(i, len(time) - 2)
        row = [*_rounded(state[i]), arrows, *_rounded(np.r_[fingertips[i], inputs[command_i]])]
        if mixed:
            row.extend(_rounded(environment_pose[i]))
        frames.append(row)
    events = []
    for i, name in ((0, "grasp"), (2, "release")):
        t = phase_time[i:i + 2]
        velocity = phase_velocity[i:i + 2]
        events.append([*t.tolist(), name, True, _rounded(velocity[0]), _rounded(velocity[1]), []])
    if mixed:
        for i in np.flatnonzero(data["event_source"] == 1):
            events.append([float(data["event_start_time"][i]), float(data["event_end_time"][i]),
                           str(data["event_kind"][i]), bool(data["event_complete"][i]),
                           _rounded(data["event_velocity_before"][i, 0]),
                           _rounded(data["event_velocity_after"][i, 0]), _rounded(data["event_impulse"][i])])
        events.sort(key=lambda row: row[0])
    return frames, events


def _relay_preview(data, mixed=False):
    time, steps = data["time"], data["contact_step"]
    phases, planning = data["phase_step"], data["gripper_plan_start_step"]
    selected = np.r_[np.arange(0, len(time), 24), len(time) - 1, phases.reshape(-1), planning]
    if mixed:
        selected = np.r_[selected, data["event_start_step"], data["event_end_step"]]
    indices = np.unique(selected)
    force, point, owner = data["contact_force"], data["contact_point"], data["contact_gripper_id"]
    norm = np.linalg.norm(force, axis=1)
    grippers, tips = data["gripper_pose"], data["tip_endpoints"]
    opening, command, pressure = data["opening"], data["gripper_command"], data["pad_inward_force"]
    body = np.c_[time, data["block_pose"], grippers[:, 0], data["block_velocity"], data["block_acceleration"]]
    env = data["environment_pose"] if mixed else None
    rows, events = [], []
    for i in indices:
        lo, hi = np.searchsorted(steps, [i, i+8])
        arrows = []
        if hi > lo:
            peak = lo + int(np.argmax(norm[lo:hi]))
            same = np.flatnonzero(steps == steps[peak])
            selected = same[np.argsort(norm[same])[-4:][::-1]]
            arrows = _rounded(np.c_[point[selected], force[selected], time[steps[selected]], owner[selected]])
        j = min(i, len(time)-2)
        values = np.r_[tips[i, 0].reshape(-1), opening[i, 0], command[j, 0, -1], pressure[j, 0],
                       grippers[i, 1], tips[i, 1].reshape(-1), opening[i, 1], command[j, 1, -1], pressure[j, 1]]
        row = [*_rounded(body[i]), arrows, *_rounded(values)]
        if mixed:
            row.extend(_rounded(env[i]))
        rows.append(row)
    phase_time, velocity = data["phase_time"], data["phase_block_velocity"]
    for g in range(2):
        for i, name in ((0, "grasp"), (2, "release")):
            events.append([*phase_time[g, i:i+2].tolist(), name+str(g+1), True,
                           _rounded(velocity[g, i]), _rounded(velocity[g, i+1]), []])
    if mixed:
        for i in np.flatnonzero(data["event_source"] == 1):
            events.append([float(data["event_start_time"][i]), float(data["event_end_time"][i]),
                           str(data["event_kind"][i]), bool(data["event_complete"][i]),
                           _rounded(data["event_velocity_before"][i, 0]),
                           _rounded(data["event_velocity_after"][i, 0]), _rounded(data["event_impulse"][i]),
                           int(data["event_environment_phase"][i])])
        events.sort(key=lambda row: row[0])
    return rows, events


def _sustained_preview(data):
    time, physics = data["time"], data["physics_step_at_frame"]
    boundaries, contact = data["action_boundary_step"], data["contact_step"]
    cmd, pressure, points, force = (data[k] for k in ("gripper_command", "pad_inward_force", "contact_point", "contact_force"))
    transition = np.searchsorted(physics, boundaries)
    impact = int(np.searchsorted(physics, contact[0]))
    chosen = np.unique(np.r_[np.arange(0, len(time), 5), transition, impact, len(time)-1])
    magnitude = np.linalg.norm(force, axis=1)
    pose = np.c_[time, data["block_pose"], data["gripper_pose"], data["block_velocity"], data["block_acceleration"]]
    tips = np.c_[data["tip_endpoints"].reshape(-1,6), data["opening"]]
    relative = np.c_[data["relative_displacement"], data["relative_rotation_rad"]]
    dt = data["timestep"].item()
    rows = []
    for i in chosen:
        k = physics[i]
        a, b = np.searchsorted(contact, [k, k+10])
        arrows = []
        if b > a:
            peak_step = contact[a + np.argmax(magnitude[a:b])]
            low, high = np.searchsorted(contact, [peak_step, peak_step+1])
            same = np.arange(low, high)
            selected = same[np.argsort(magnitude[same])[-3:][::-1]]
            arrows = _rounded(np.c_[points[selected], force[selected], contact[selected]*dt, np.zeros(len(selected))])
        j = min(k,len(cmd)-1)
        rows.append([*_rounded(pose[i]), arrows, *_rounded(np.r_[tips[i],cmd[j,-1],pressure[j],relative[i]])])
    states = data["action_block_velocity"]
    events = [[float(time[impact]),float(time[transition[0]]),"grasp",True,
               _rounded(pose[max(impact-1,0),15:21]),_rounded(states[0]),[]]]
    for i, name in enumerate(data["action_names"]):
        events.append([float(boundaries[i]*dt),float(boundaries[i+1]*dt),str(name),True,
                       _rounded(states[i]),_rounded(states[i+1]),[]])
    return rows, events


def _cooperative_preview(data, mixed=False):
    time, steps = data["time"], data["physics_step_at_frame"]
    raw_contact = data["contact_step"]
    first, held = data["first_contact_time"], data["first_bilateral_time"]
    boundary = data["action_boundary_step"]
    close_times = np.minimum(np.searchsorted(time, first), len(time)-1)
    joint_times = np.minimum(np.searchsorted(time, held), len(time)-1)
    action_indices = np.searchsorted(steps, boundary)
    frame_ids = np.unique(np.r_[np.arange(0, len(time), 7), close_times, joint_times, action_indices, len(time)-1])
    differential = "differential_case" in data.files
    if differential:
        pulse_starts, pulse_ends = (data[f"differential_pulse_{key}_step"] for key in ("start","end"))
        pulse_points = np.r_[pulse_starts.ravel(),pulse_ends.ravel(),((pulse_starts+pulse_ends)//2).ravel()]
        frame_ids = np.unique(np.r_[frame_ids,np.searchsorted(steps,pulse_points)])
        position = data["differential_relative_position"]*1000.
        angle = np.rad2deg(data["differential_relative_angle_rad"])
        # Compare against the pose at the start of the differential phase.
        position[:action_indices[-3]] = angle[:action_indices[-3]] = 0.
    preview_steps = steps[frame_ids]
    owner, pad, point, force = (data[key] for key in ("contact_gripper_id","contact_pad_id","contact_point","contact_force"))
    magnitude = np.einsum("ij,ij->i",force,force)
    target, gripper = data["block_pose"], data["gripper_pose"]
    velocity, acceleration = data["block_velocity"], data["block_acceleration"]
    tips, apertures, commands, loads = (data[key] for key in ("tip_endpoints","opening","gripper_command","pad_inward_force"))
    relative_position, relative_angle = data["relative_displacement"], data["relative_rotation_rad"]
    dt = data["timestep"].item()
    env = data["environment_pose"] if mixed else None
    exact, env_events = {}, []
    if mixed:
        start,end,complete = (data[f"environment_event_{key}"] for key in ("start_step","end_step","complete"))
        impulse = data["environment_event_impulse"]
        before = data["environment_event_block_velocity_before"]
        after = data["environment_event_block_velocity_after"]
        for suffix,indices in (("before",start),("after",end)):
            keys = ("block_pose", "block_velocity", "gripper_pose", "environment_pose")
            arrays = [data[f"environment_event_{key}_{suffix}"] for key in keys]
            exact.update({int(k):row for k,row in zip(indices,zip(*arrays))})
        preview_steps = np.unique(np.r_[preview_steps,start,end])
        for j,(a,b) in enumerate(zip(start,end)):
            kind = "sustained" if (b-a)*dt >= .05 or not complete[j] else "impact"
            env_events.append([float(a*dt),float(b*dt),kind,bool(complete[j]),_rounded(before[j]),_rounded(after[j]),_rounded(impulse[j])])
    frames = []
    for k in preview_steps:
        i = min(len(time)-1,int(np.searchsorted(steps,k)))
        low, high = np.searchsorted(raw_contact,[k,k+10])
        chosen = []
        for g in range(2):
            for j in range(2):
                group = np.flatnonzero((owner[low:high]==g)&(pad[low:high]==j))
                if len(group):
                    indices = low+group
                    chosen.append(indices[np.argmax(magnitude[indices])])
        if mixed:
            group = low+np.flatnonzero(owner[low:high]==-1)
            if len(group):
                chosen.extend(group[np.argsort(magnitude[group])[-2:][::-1]].tolist())
        arrows = (_rounded(np.c_[point[chosen],force[chosen],raw_contact[chosen]*dt,owner[chosen]]) if chosen else [])
        j = min(k,len(commands)-1)
        first_grip = np.r_[tips[i,0].ravel(),apertures[i,0],commands[j,0,-1],loads[j,0]]
        relative = np.r_[relative_position[i,0],relative_angle[i,0],relative_position[i,1],relative_angle[i,1]]
        at_boundary = exact.get(int(k))
        if at_boundary is None:
            target_pose, target_vel, grip_pose = target[i],velocity[i],gripper[i]
            env_pose = env[i] if mixed else []
        else:
            target_pose, target_vel, grip_pose, env_pose = at_boundary
        second_grip = np.r_[grip_pose[1],tips[i,1].ravel(),apertures[i,1],commands[j,1,-1],loads[j,1]]
        frame = np.r_[k*dt,target_pose,grip_pose[0],target_vel,acceleration[i]]
        frames.append([*_rounded(frame),arrows,*_rounded(np.r_[first_grip,second_grip,relative,env_pose])])
        if differential:
            frames[-1].extend(_rounded(np.r_[position[i],angle[i]]))
    events = env_events
    for i in range(2):
        a,b=close_times[i],joint_times[i]
        events.append([float(time[a]),float(time[b]),"grasp"+str(i+1),True,
                       _rounded(velocity[max(0,a-1)]),_rounded(velocity[b]),[]])
    for i,name in enumerate(data["action_names"]):
        a,b=action_indices[i:i+2]
        events.append([float(time[a]),float(time[b]),str(name),True,_rounded(velocity[a]),_rounded(velocity[b]),[]])
    events.sort(key=lambda event:event[0])
    return frames, events


def build(dataset, output):
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    relay_mixed = manifest["stage"] == "two_grippers_sequential_environment_contact"
    cooperative_env = manifest["stage"] == "two_grippers_sustained_environment_contact"
    differential = manifest["stage"] == "two_grippers_differential_no_environment"
    mixed = relay_mixed or cooperative_env or manifest["stage"] == "single_gripper_environment_contact"
    cooperative = cooperative_env or differential or manifest["stage"] == "two_grippers_sustained_no_environment"
    relay = relay_mixed or cooperative or manifest["stage"] == "two_grippers_sequential_no_environment"
    sustained = cooperative or manifest["stage"] == "single_gripper_sustained_no_environment"
    grasp = mixed or relay or sustained or manifest["stage"] == "single_gripper_no_environment"
    meshes = {}
    for asset in manifest["assets"]:
        vertices, faces = _mesh(dataset / asset["mesh"])
        meshes[asset["asset_id"]] = [_rounded(vertices), faces.tolist()]
    def load_episode(episode):
        with np.load(dataset / episode["file"], allow_pickle=False) as data:
            if cooperative:
                frames,events = _cooperative_preview(data, cooperative_env)
                hold = [episode["hold_start_s"],episode["duration_s"]]
                details = dict(kind="grip",other="",size=[],radius=data["pad_radius"].item(),
                    finger=data["finger_drop"].item(),openings=data["gripper_open_width"].tolist(),
                    hold=hold,holds=[hold,hold],flat_pad=True,pad_size=data["pad_half_size"].tolist())
                if cooperative_env:
                    details.update(kind=episode["environment_kind"],other=episode["environment_asset_id"],
                                   size=episode["environment_half_size_m"],env_friction=episode["environment_friction"])
                if differential:
                    pulse_starts, pulse_ends = [data[f"differential_pulse_{key}_step"] for key in ("start","end")]
                    details.update(kind=episode["differential_case"],lag=episode["differential_lag_s"],
                                   pulse_starts=(pulse_starts*manifest["physics_dt_s"]).tolist(),
                                   pulse_peaks=((pulse_starts+pulse_ends)*manifest["physics_dt_s"]/2).tolist())
            elif sustained:
                frames, events = _sustained_preview(data)
                details = dict(kind="grip",other="",size=[],radius=data["pad_radius"].item(),
                               finger=data["finger_drop"].item(),opening=data["gripper_open_width"].item(),
                               plan=data["planned_intercept_time"].item(),hold=[episode["hold_start_s"],episode["duration_s"]],
                               relative_turn=episode["max_relative_rotation_rad"],
                               flat_pad=episode.get("finger_pad_shape") == "box",
                               pad_size=episode.get("finger_pad_half_size"))
            elif relay:
                frames, events = _relay_preview(data, mixed)
                stages = episode["grippers"]
                details = dict(kind="grip", other="", size=[], radius=data["pad_radius"].item(),
                               finger=data["finger_drop"].item(), openings=data["gripper_open_width"].tolist(),
                               holds=[[g["hold_start_s"],g["hold_start_s"]+g["hold_duration_s"]] for g in stages],
                               plan2=stages[1]["plan_start_s"])
                if mixed:
                    details.update(kind=episode["environment_kind"], other=episode["environment_asset_id"],
                                   size=episode["environment_half_size_m"], order=episode["event_order"],
                                   env_friction=episode["environment_friction"])
            elif grasp:
                frames, events = _grasp_preview(data, mixed)
                details = dict(kind="grip", other="", size=[], radius=data["pad_radius"].item(),
                               finger=data["finger_drop"].item(), opening=data["gripper_open_width"].item(),
                               plan=float(episode["planned_intercept_s"]),
                               hold=[episode["hold_start_s"], episode["hold_start_s"]+episode["hold_duration_s"]])
                if mixed:
                    details.update(kind=episode["environment_kind"], other=episode["environment_asset_id"],
                                   size=episode["environment_half_size_m"], order=episode["event_order"],
                                   env_friction=episode["environment_friction"])
            else:
                frames, events = _preview(data)
                details = dict(kind=episode["environment_kind"], other=episode["environment_asset_id"],
                               size=episode["environment_half_size_m"])
        return dict(id=episode["episode_id"], asset=episode["asset_id"],
                    friction=episode["surface_friction"], split=episode["split"],
                    frames=frames, events=events, **details)

    episodes = manifest["episodes"]
    if cooperative:
        with ThreadPoolExecutor(max_workers=6) as pool:
            clips = list(pool.map(load_episode, episodes))
    else:
        clips = [load_episode(episode) for episode in episodes]
    raw = json.dumps({"grasp": grasp, "mixed": mixed, "relay": relay, "sustained": sustained, "cooperative":cooperative,
                      "differential": differential,
                      "meshes": meshes, "clips": clips},
                     separators=(",", ":")).encode("utf-8")
    payload = base64.b64encode(zlib.compress(raw, 9)).decode("ascii")
    html = TEMPLATE.read_text(encoding="utf-8").replace("__DATASET_BASE64__", payload)
    output.write_text(html, encoding="utf-8")
    return len(clips)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    output = args.out or args.dataset / "viewer.html"
    print(f"Exported {build(args.dataset, output)} episodes: {output.resolve()}")


if __name__ == "__main__":
    main()
