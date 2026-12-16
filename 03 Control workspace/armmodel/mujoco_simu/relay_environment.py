"""Collect sequential two-gripper relays with collisions at three distinct stages."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation

from .environment_collision import DT, SCENARIOS, _assets, _mesh
from .free_flight import GRAVITY
from .grasp_collection import FINGER_DROP, FRICTION, _episode as _single_episode, _grasp_candidates
from .grasp_environment import _after, _before
from .relay_collection import LIFT, _episode


STAGES = ("before_first", "between", "after_second")
SOURCE_FIELDS = ("gripper_open_width", "gripper_command", "surface_friction", "gripper_pose", "phase_step",
                 "block_pose", "block_velocity", "planning_step", "planned_grasp_center_body",
                 "planned_grasp_axis_body", "planned_grasp_width", "planned_intercept_block_state", "time")


def _load(root, row, keys):
    with np.load(root / row["file"], allow_pickle=False) as data:
        return {key: data[key] for key in keys}


def _candidate(source, gripper=None):
    return (1., *(source[key] if gripper is None else source[key][gripper] for key in (
        "planned_grasp_center_body", "planned_grasp_axis_body")), None,
        float(source["planned_grasp_width"] if gripper is None else source["planned_grasp_width"][gripper]))


def _first_collision(root, row, assets):
    extra = ("environment_pose", "environment_velocity", "environment_half_size", "environment_friction",
             "environment_solref")
    source = _load(root, row, (*SOURCE_FIELDS, *extra))
    pose = source["environment_pose"][0].copy()
    pose[:3] += LIFT
    spec = dict(kind=row["environment_kind"], stage="before_first",
                asset=assets.get(row["environment_asset_id"]), env_pose=pose, env_vel=source["environment_velocity"][0],
                env_half_size=source["environment_half_size"], friction=float(source["environment_friction"]),
                solref=source["environment_solref"])
    return source, spec


def _park(pose, velocity, candidate, vertices, rng, tight=False):
    _, _, axis, _, width = candidate
    aperture = max(width, np.ptp(vertices @ axis)) + .042
    lead = float(rng.uniform(.062, .102) if tight else rng.uniform(.085, .112))
    destination = pose[:3] + velocity[:3] * lead + .5 * GRAVITY * lead**2
    side = (.5 * (aperture + np.ptp(vertices @ axis)) + rng.uniform(.012, .025)
            if tight else .097 + .43 * aperture)
    destination += [rng.uniform(-.020, .034), side, FINGER_DROP + rng.uniform(-.018, .030)]
    return destination


def _fresh_first_collision(asset, vertices, guide, kind, counterpart, rng, attempt):
    fixture = _before(kind, counterpart, rng, attempt, asset)
    if kind == "floor":
        # Leave enough airborne time after the bounce for both interceptions.
        fixture["solref"] = (.0028,float(rng.uniform(.14,.25)))
        fixture["gripper_xz"] = (float(rng.uniform(.18,.30)),float(rng.uniform(.87,.99)))
    source = _single_episode(asset,vertices,guide,rng,float(rng.uniform(.80,.96)),environment=fixture)
    if isinstance(source,str):
        return None
    fixture["stage"] = "before_first"
    fixture["env_pose"][:3] += LIFT
    return source[0],fixture


def _floor_landings(sources, vertices):
    """Propose floor heights where a wider, more centered face reaches the floor."""
    proposals = []
    for source_id,source in sources.items():
        released = int(source["phase_step"][-1])
        poses = source["block_pose"]
        steps = np.arange(released+round(.055/DT),min(len(poses),released+round(.185/DT)),6)
        attitudes = Rotation.from_quat(poses[steps][:,[4,5,6,3]]).as_matrix()
        oriented = vertices @ attitudes.transpose(0,2,1)
        height = oriented[:,:,2]
        for i,step in enumerate(steps):
            support = oriented[i,height[i]<=height[i].min()+.0025,:2]
            span = np.ptp(support,axis=0)
            offset = np.linalg.norm(support.mean(axis=0))
            score = min(span) - 1.25*offset
            proposals.append((score,source_id,float((step-released)*DT)))
    proposals.sort(reverse=True)
    return proposals[:max(1,len(proposals)//8)]


def _collect_asset(task):
    roots, output, asset, boxes, counterparts, singles, relays, first, seed, trials, attempts, pending, resample = task
    assets = {a["asset_id"]: a for a in counterparts}
    asset_id = asset["asset_id"]
    rng = np.random.default_rng(seed)
    vertices, triangles = _mesh(roots["single"] / asset["mesh"])
    candidates = _grasp_candidates(vertices, triangles)
    singles = {row["episode_id"]: row for row in singles}
    saved = {key: _load(roots["single"], row, SOURCE_FIELDS) for key, row in singles.items()}
    floor_landings = _floor_landings(saved,vertices) if resample and any(
        stage=="between" and kind=="floor" for stage,kind,_ in pending) else []
    references = []
    for row in relays:
        fields = ("time", "block_pose", "phase_step", "gripper_pose", "gripper_command", "surface_friction",
                  "planned_grasp_center_body", "planned_grasp_axis_body", "planned_grasp_width",
                  "planned_intercept_time", "planned_intercept_block_state", "release_command_step")
        references.append((row, _load(roots["relay"], row, fields)))
    rejected, missing, rows = Counter(), [], []
    for stage in STAGES:
        for kind in SCENARIOS:
            for trial in range(trials):
                if pending is not None and (stage, kind, trial) not in pending:
                    continue
                outcome = None
                source_index = 0
                probe = None
                lift = 0.
                delay = 0.
                fresh = None
                clearance = .003
                use_landing = False
                for attempt in range(1, attempts + 1):
                    counterpart = boxes[rng.integers(len(boxes))] if "block" in kind else None
                    second_friction = float(rng.uniform(.80,.98)) if resample else FRICTION[(trial + attempt) % len(FRICTION)]
                    reference = layout = None
                    if stage == "before_first":
                        key = (attempt - 1) // 6 % len(first[kind])
                        row = first[kind][key]
                        if resample and attempt%4 == 1:
                            guide = candidates[int(rng.integers(min(8,len(candidates))))]
                            fresh = _fresh_first_collision(asset,vertices,guide,kind,counterpart,rng,attempt)
                        elif not resample and pending is not None and kind == "floor" and attempt >= 9 and attempt % 4 == 1:
                            fresh = None
                            guide = candidates[int(rng.integers(min(5, len(candidates))))]
                            floor = _before("floor", None, rng, attempt, asset)
                            new = _single_episode(asset, vertices, guide, rng, .94, environment=floor)
                            if not isinstance(new, str):
                                floor["stage"] = stage
                                floor["env_pose"][2] += LIFT[2]
                                fresh = (new[0], floor)
                        if fresh is None:
                            source, spec = _first_collision(roots["combined"], row, assets)
                        else:
                            source, spec = fresh
                            row = {"episode_id": ""}
                        candidate = _candidate(source) if attempt % 3 else candidates[rng.integers(min(4, len(candidates)))]
                        refresh = probe is None or (pending is not None and attempt % 4 == 1)
                        if refresh and pending is not None and kind == "floor":
                            lift = min(float(rng.uniform(.46, 1.30)), .42 / max(.15, asset["mass_kg"]))
                            delay = float(rng.uniform(.012, .042))
                    elif stage == "between":
                        if attempt == 1 or attempt % 5 == 1 or probe is None:
                            ids = list(singles)
                            source_index = int(rng.integers(len(ids))) if resample else (trial + (attempt - 1) // 5) % len(ids)
                            source_id = ids[source_index]
                            use_landing = bool(kind=="floor" and floor_landings and rng.random()<.78)
                            horizon = (.105,.155) if resample and kind=="floor" else (.055,.110) if resample else (.070,.105)
                            if use_landing:
                                _,source_id,hit = floor_landings[int(rng.integers(len(floor_landings)))]
                                horizon = (max(.050,hit-.005),hit+.005)
                            row = singles[source_id]
                            source = saved[row["episode_id"]]
                            spec = _after(kind, counterpart, source, vertices, rng,horizon_range=horizon)
                            spec["env_pose"][2] += LIFT[2]
                            spec["stage"] = stage
                            damping = (.12, .24) if pending is not None and kind == "floor" else (.18, .34)
                            if resample and kind=="floor":
                                damping = (.10,.27) if use_landing else (.095,.19)
                                spec["friction"] = float(rng.uniform(.16,.75) if use_landing else rng.uniform(.16,.38))
                            spec["solref"] = (.0028, float(rng.uniform(*damping)))
                            refresh = True
                        else:
                            refresh = False
                        candidate = _candidate(source) if attempt % 3 else candidates[rng.integers(min(4, len(candidates)))]
                    else:
                        row, reference = references[(trial + (attempt - 1) // 3) % len(references)]
                        source = saved[row["source_episode_id"]]
                        spec = _after(kind, counterpart, {**reference, "phase_step": reference["phase_step"][1]}, vertices, rng)
                        spec["stage"] = stage
                        candidate = _candidate(reference, 1)
                        second_friction = float(reference["surface_friction"][1])
                        refresh = False
                    if stage != "after_second":
                        if refresh:
                            if resample:
                                clearance = float(rng.uniform(.005,.018)) if kind=="floor" else .003
                            probe = _episode(asset, vertices, source, candidate, rng, second_friction,
                                             environment=spec, probe=True, first_lift=lift, first_delay=delay,
                                             second_clearance=clearance)
                            if isinstance(probe, str):
                                rejected[f"{stage}/{kind}/{probe}"] += 1
                                probe = None
                                continue
                        if use_landing:
                            pose,velocity = probe
                            attitude = Rotation.from_rotvec(velocity[3:]*.075)*Rotation.from_quat(pose[[4,5,6,3]])
                            lateral = sorted(candidates[:10],key=lambda g: abs(attitude.apply(g[2])[2])-.2*g[0])
                            candidate = lateral[int(rng.integers(min(3,len(lateral))))]
                        layout = _park(*probe, candidate, vertices, rng, tight=pending is not None)
                    result = _episode(asset, vertices, source, candidate, rng, second_friction,
                                      environment=spec, second_start=layout, reference=reference, first_lift=lift,
                                      feedback=pending is not None and stage != "after_second", first_delay=delay,
                                      second_quick=pending is not None and (kind=="floor" or resample) and stage!="after_second",
                                      second_clearance=clearance,recover_second=resample)
                    if not isinstance(result, str):
                        outcome = result
                        break
                    rejected[f"{stage}/{kind}/{result}"] += 1
                if outcome is None:
                    missing.append(dict(asset_id=asset_id, event_order=stage, environment_kind=kind, trial=trial))
                    continue
                data, summary = outcome
                episode_id = f"{asset_id}-relay-{stage}-{kind}-{trial + 1:02d}"
                relative = f"episodes/{episode_id}.npz"
                np.savez_compressed(output / relative, **data, asset_id=asset_id, schema_version=1,
                                    source_episode_id=row["episode_id"], planned_first_lift_speed=lift,
                                    adaptive_second_approach=pending is not None and stage != "after_second")
                rows.append(dict(episode_id=episode_id, asset_id=asset_id, split=asset["split"], file=relative,
                                 frames=len(data["time"]), attempts=attempt, event_order=stage,
                                 environment_kind=kind, environment_asset_id=data["environment_asset_id"].item() if
                                 isinstance(data["environment_asset_id"], np.ndarray) else data["environment_asset_id"],
                                 environment_half_size_m=data["environment_half_size"].tolist(),
                                 surface_friction=data["surface_friction"].tolist(),
                                 environment_friction=data["environment_friction"], source_episode_id=row["episode_id"],
                                 **summary))
    return asset_id, rows, rejected, missing


def collect(datasets, output, seed, trials, jobs, per_family, attempts, retry_missing=False, *, resample=False):
    roots = {"single": datasets / "single_gripper_v1", "relay": datasets / "two_gripper_relay_v1",
             "combined": datasets / "gripper_environment_v1"}
    manifests = {key: json.loads((path / "manifest.json").read_text(encoding="utf-8"))
                 for key, path in roots.items()}
    base = manifests["relay"]
    assets = _assets(roots["relay"], base)
    output.mkdir(parents=True, exist_ok=True)
    previous = None
    pending = {}
    if retry_missing:
        previous = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        if previous["stage"] != "two_grippers_sequential_environment_contact":
            raise ValueError("Cannot retry a different dataset.")
        for case in previous["unfilled_cases"]:
            pending.setdefault(case["asset_id"], set()).add(
                (case["event_order"], case["environment_kind"], case["trial"]))
        if not pending:
            return previous["summary"]
        trials = max(trials, max(x[2] for values in pending.values() for x in values)+1)
    else:
        if any(output.iterdir()):
            raise ValueError(f"Output directory must be empty: {output}")
        shutil.copytree(roots["relay"] / "models", output / "models")
        (output / "episodes").mkdir()
    counts, tasks, skipped = Counter(), [], set()
    for i, (asset_id, asset) in enumerate(assets.items()):
        if retry_missing and asset_id not in pending:
            continue
        family = asset["family"]
        if per_family and counts[family] >= per_family:
            skipped.add(asset_id)
            continue
        counts[family] += 1
        grouped = {key: [r for r in m["episodes"] if r["asset_id"] == asset_id]
                   for key, m in manifests.items()}
        first = {kind: [r for r in grouped["combined"] if r["environment_kind"] == kind and
                        r["event_order"] == "collision_then_grasp"] for kind in SCENARIOS}
        boxes = [a for a in assets.values() if a["split"] == asset["split"] and a["family"] == "box"]
        task = (roots, output, asset, boxes, boxes, grouped["single"], grouped["relay"],first)
        if resample:
            for case in sorted(pending[asset_id]):
                stage,kind,trial = case
                tasks.append((*task,[seed,i,STAGES.index(stage),SCENARIOS.index(kind),trial],
                              trials,attempts,{case},True))
        else:
            tasks.append((*task,[seed,i],trials,attempts,pending.get(asset_id),False))
    rows = list(previous["episodes"]) if previous else []
    gaps = [case for case in previous["unfilled_cases"] if case["asset_id"] in skipped] if previous else []
    missed = Counter(previous["summary"]["rejected_attempts"]) if previous else Counter()
    with (ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else nullcontext()) as pool:
        results = pool.map(_collect_asset, tasks) if pool else map(_collect_asset, tasks)
        for asset_id, episodes, rejected, failures in results:
            rows.extend(episodes); gaps.extend(failures); missed.update(rejected)
            print(f"{asset_id}: {len(episodes)}/{len(episodes)+len(failures)}; total {len(rows)}", flush=True)
    summary = {"asset_count": len({r["asset_id"] for r in rows}), "episode_count": len(rows),
               "frame_count": sum(r["frames"] for r in rows),
               "gripper_contact_rows": sum(r["gripper_contact_rows"] for r in rows),
               "environment_contact_rows": sum(r["environment_contact_rows"] for r in rows),
               "episodes_by_split": dict(Counter(r["split"] for r in rows)),
               "episodes_by_case": dict(Counter(f'{r["event_order"]}/{r["environment_kind"]}' for r in rows)),
               "rejected_attempts": dict(missed), "unfilled_cases": len(gaps)}
    rows.sort(key=lambda row: (row["asset_id"], row["event_order"], row["environment_kind"], row["episode_id"]))
    manifest = {**base, "schema_version": 1, "stage": "two_grippers_sequential_environment_contact",
                "seed": previous["seed"] if previous else seed,
                "retry_seeds": [*previous.get("retry_seeds", []), seed] if previous else [],
                "physics_dt_s": DT, "record_dt_s": DT,
                "source_manifests": {key: (path/"manifest.json").as_posix() for key, path in roots.items()},
                "contact_sources": ["gripper", "environment"], "optional_model_inputs": ["surface_friction", "environment_friction"],
                "episodes": rows, "summary": summary, "unfilled_cases": gaps}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--limit-per-family", type=int)
    parser.add_argument("--attempts", type=int, default=20)
    parser.add_argument("--retry-missing", action="store_true")
    parser.add_argument("--resample", action="store_true", help="Sample new collision layouts for difficult missing cases")
    args = parser.parse_args()
    if args.seed < 0 or min(args.jobs, args.trials, args.attempts, args.limit_per_family or 1) < 1:
        parser.error("Use non-negative seed and positive worker, trial and attempt counts.")
    if args.resample and not args.retry_missing:
        parser.error("--resample requires --retry-missing.")
    print(json.dumps(collect(args.datasets, args.out, args.seed, args.trials, args.jobs,
                             args.limit_per_family, args.attempts, args.retry_missing,resample=args.resample), indent=2))


if __name__ == "__main__":
    main()
