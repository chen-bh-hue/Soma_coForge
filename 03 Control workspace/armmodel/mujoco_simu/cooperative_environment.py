"""Collect two-gripper sustained manipulation with measured environment contact."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
import shutil

import mujoco
import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

from .cooperative_grasp import ENV_ACTIONS, _drag_for_asset, _dual_candidates, _episode
from .environment_collision import DT, SCENARIOS, _assets, _mesh
from .free_flight import GRAVITY, RECORD_DT
from .relay_collection import NAMES as GRIPPERS


STRIDE = round(RECORD_DT/DT)
FREE_LIFT = 2.8


def _free_launch(counterpart, center, touch_time, touch_velocity):
    def derivative(_, state):
        v = state[3:]
        return np.r_[v, GRAVITY + _drag_for_asset(counterpart,v,np.eye(3))/counterpart["mass_kg"]]

    final = np.r_[center, touch_velocity]
    initial = solve_ivp(derivative,(touch_time,0.),final,t_eval=[0.],rtol=1e-9,atol=1e-10).y[:,0]
    return initial[:3], initial[3:]


def _fixture(kind, counterpart, vertices, settled, rng, attempt):
    # Design an early, gentle touch once both hands are already supporting the
    # block. The fixture is fixed at model compilation; a pilot only sets its pose.
    direction = np.array([0.,0.,-1.]) if kind=="floor" else np.array([1. if rng.integers(2) else -1.,0.,0.])
    approach = int(rng.integers(54,73))*STRIDE
    retreat = int(rng.integers(43,59))*STRIDE
    distance = float(rng.uniform(.055,.083))
    depth = float(rng.uniform(.0022,.0046) if attempt < 6 else rng.uniform(.0035,.0075))
    p = settled["pose"]
    vertices_world = Rotation.from_quat(p[[4,5,6,3]]).apply(vertices)+p[:3]
    outer = vertices_world[np.argmax(vertices_world@direction)]
    location = outer + direction*(distance-depth)
    velocity = np.zeros(6)
    half = np.empty(0)
    if kind == "floor":
        center = np.array([0.,0.,location[2]])
    else:
        half = np.array([.018,.38,.34]) if kind=="wall" else np.asarray(counterpart["size_xyz_m"])/2
        center = location + half[0]*direction
        if kind == "free_block":
            impact_time = settled["settle_time"]+approach*DT
            # At nominal touch the free object is near its apex, so it is a
            # separately falling body with finite mass and modest relative speed.
            center, velocity[:3] = _free_launch(counterpart,center,impact_time,np.array([0.,0.,-.04]))
    turn = direction*np.deg2rad(rng.uniform(-8.,8.)) if rng.integers(2) else np.zeros(3)
    return dict(kind=kind,asset=counterpart,env_pose=np.r_[center,1.,0.,0.,0.],
                env_vel=velocity,env_half_size=half if kind=="wall" else np.empty(0),
                friction=float(rng.choice((.20,.45,.70))),solref=(.0042,float(rng.uniform(.72,1.05))),
                touch_delta=distance*direction,touch_rotation=turn,touch_steps=(approach,retreat))


def _collect_asset(task):
    source, output, asset, counterparts, seed, trials, attempts, pending = task
    rng = np.random.default_rng(seed)
    vertices,faces = _mesh(source/asset["mesh"])
    candidates = _dual_candidates(vertices,faces)
    rows, gaps, rejected = [],[],Counter()
    for kind in SCENARIOS:
        for trial in range(trials):
            if pending is not None and (kind,trial) not in pending:
                continue
            outcome = None
            lift_height = FREE_LIFT if kind=="free_block" else 0.
            probe = None
            for attempt in range(1,attempts+1):
                if not candidates:
                    rejected[f"{kind}/no_distinct_grasp_lines"] += 1
                    break
                if probe is None or attempt%3==1:
                    n = min(len(candidates),36 if pending is not None else 14)
                    choice = candidates[int(rng.integers(n))]
                    launch_seed = int(rng.integers(2**32))
                    tuned = max(1,attempt-2)
                    rescue = pending is not None or attempt>7 or (asset["family"]=="sphere" and asset["mass_kg"]<.040)
                    probe = _episode(asset,choice,np.random.default_rng(launch_seed),trial,tuned,
                                     rescue=rescue,probe=True,lift_height=lift_height)
                    if isinstance(probe,str):
                        rejected[f"{kind}/probe_{probe}"] += 1
                        probe = None
                        continue
                counterpart = counterparts[int(rng.integers(len(counterparts)))] if "block" in kind else None
                fixture = _fixture(kind,counterpart,vertices,probe,rng,attempt)
                result = _episode(asset,choice,np.random.default_rng(launch_seed),trial,tuned,
                                  rescue=rescue,environment=fixture,lift_height=lift_height)
                if not isinstance(result,str):
                    outcome = result
                    break
                rejected[f"{kind}/{result}"] += 1
            if outcome is None:
                gaps.append(dict(asset_id=asset["asset_id"],environment_kind=kind,trial=trial))
                continue
            data,summary = outcome
            episode_id = f'{asset["asset_id"]}-cooperative-{kind}-{trial+1:02d}'
            relative = f"episodes/{episode_id}.npz"
            np.savez_compressed(output/relative,**data,asset_id=asset["asset_id"],schema_version=1)
            rows.append(dict(episode_id=episode_id,asset_id=asset["asset_id"],split=asset["split"],
                             file=relative,attempts=attempt,**summary))
    return asset["asset_id"],rows,gaps,rejected


def collect(source,output,seed,jobs,trials,limit,attempts,retry):
    prior = json.loads((source/"manifest.json").read_text(encoding="utf-8"))
    assets = _assets(source,prior)
    output.mkdir(parents=True,exist_ok=True)
    previous,pending = None,{}
    if retry:
        previous = json.loads((output/"manifest.json").read_text(encoding="utf-8"))
        if previous["stage"] != "two_grippers_sustained_environment_contact":
            raise ValueError("Cannot retry a different dataset.")
        for item in previous["unfilled_cases"]:
            pending.setdefault(item["asset_id"],set()).add((item["environment_kind"],item["trial"]))
        if not pending:
            return previous["summary"]
        trials = max(trials,max(i for cases in pending.values() for _,i in cases)+1)
    else:
        if any(output.iterdir()):
            raise ValueError(f"Output directory must be empty: {output}")
        shutil.copytree(source/"models",output/"models")
        (output/"episodes").mkdir()
    tasks,groups = [],Counter()
    for i,asset in enumerate(assets.values()):
        if retry and asset["asset_id"] not in pending:
            continue
        family = asset["family"]
        if limit and groups[family]>=limit:
            continue
        groups[family]+=1
        partners = [x for x in assets.values() if x["family"]=="box" and x["split"]==asset["split"]]
        tasks.append((source,output,asset,partners,[seed,i],trials,attempts,pending.get(asset["asset_id"])))
    accepted = list(previous["episodes"]) if previous else []
    missing = []
    rejected = Counter(previous["summary"]["rejected_attempts"]) if previous else Counter()
    with (ProcessPoolExecutor(max_workers=jobs) if jobs>1 else nullcontext()) as pool:
        for asset_id,rows,gaps,misses in (pool.map(_collect_asset,tasks) if pool else map(_collect_asset,tasks)):
            accepted.extend(rows)
            missing.extend(gaps)
            rejected.update(misses)
            print(f"{asset_id}: {len(rows)}/{len(rows)+len(gaps)}; total {len(accepted)}",flush=True)
    accepted.sort(key=lambda row:row["episode_id"])
    summary = dict(asset_count=len({r["asset_id"] for r in accepted}),episode_count=len(accepted),
                   frame_count=sum(r["frames"] for r in accepted),contact_rows=sum(r["contact_rows"] for r in accepted),
                   gripper_contact_rows=sum(r["gripper_contact_rows"] for r in accepted),
                   environment_contact_rows=sum(r["environment_contact_rows"] for r in accepted),
                   environment_events=sum(r["environment_event_count"] for r in accepted),
                   episodes_by_kind=dict(Counter(r["environment_kind"] for r in accepted)),
                   episodes_by_split=dict(Counter(r["split"] for r in accepted)),
                   rejected_attempts=dict(rejected),unfilled_cases=len(missing))
    manifest = dict(schema_version=1,stage="two_grippers_sustained_environment_contact",
                    seed=previous["seed"] if previous else seed,retry_seeds=[*previous.get("retry_seeds",[]),seed] if previous else [],
                    source_manifest=(source/"manifest.json").as_posix(),physics_dt_s=DT,record_dt_s=RECORD_DT,
                    mujoco_version=mujoco.__version__,frames=prior["frames"],assets=prior["assets"],
                    gripper_names=list(GRIPPERS),contact_sources=["gripper","environment"],
                    action_names=list(ENV_ACTIONS),episodes=accepted,summary=summary,unfilled_cases=missing)
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path("datasets/cooperative_grasp_v1"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=20261223)
    parser.add_argument("--jobs",type=int,default=1)
    parser.add_argument("--trials",type=int,default=1)
    parser.add_argument("--attempts",type=int,default=14)
    parser.add_argument("--limit-per-family",type=int)
    parser.add_argument("--retry-missing",action="store_true")
    args = parser.parse_args()
    if args.seed<0 or min(args.jobs,args.trials,args.attempts,args.limit_per_family or 1)<1:
        parser.error("Use a nonnegative seed and positive counts.")
    print(json.dumps(collect(args.source,args.out,args.seed,args.jobs,args.trials,args.limit_per_family,args.attempts,
                             args.retry_missing),indent=2))


if __name__=="__main__":
    main()
