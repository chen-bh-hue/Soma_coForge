"""Collect both orderings of a gripper interception and an environment collision."""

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

from .environment_collision import SCENARIOS, _assets, _mesh
from .grasp_collection import FRICTION, _episode, _grasp_candidates


ORDERS = ("collision_then_grasp", "release_then_collision")


def _spec(kind, order, counterpart, rng):
    return dict(kind=kind, order=order, asset=counterpart, friction=float(rng.choice([.2, .5, .8])),
                solref=(.003, float(rng.uniform(.44, .72))), env_pose=np.r_[np.zeros(3), 1., 0., 0., 0.],
                env_half_size=np.empty(0), env_vel=np.zeros(6))


def _before(kind, counterpart, rng, attempt, target):
    spec = _spec(kind, ORDERS[0], counterpart, rng)
    # A rebounding approach leaves time to observe separation and then intercept.
    spec["solref"] = (.0028, float(rng.uniform(.23, .35)))
    spec["target_position"] = np.array([-.24, 0., .83])
    speed = float(rng.uniform(2.6, 3.8))
    target_velocity = np.array([speed, 0., -.2, 0., rng.uniform(-.45, .45), 0.])
    if kind == "floor":
        spec["env_pose"][2] = .62
        target_velocity[2] = rng.uniform(-3.2, -2.3)
        spec["gripper_xz"] = (.28, .93)
        # Couple initial pitch to the candidate's geometry only through the source sampler.
    elif kind == "wall":
        spec["env_pose"][:3] = (-.43, 0., .78)
        spec["env_half_size"] = np.array([.022, .44, .46])
        target_velocity[0] = -speed
        spec["gripper_xz"] = (-.07, .88)
    else:
        # A box from the same split offers a known planar face; its mass and
        # geometry still determine the two-body outcome in the free case.
        half = np.asarray(counterpart["size_xyz_m"]) / 2
        spec["env_pose"][:3] = (-.45, 0., .83)
        if kind == "fixed_block":
            target_velocity[0] = -speed
            spec["gripper_xz"] = (-.08, .88)
        else:
            target_mass, env_mass = target["mass_kg"], counterpart["mass_kg"]
            # Have the free body catch up from behind, with a smaller relative
            # impact speed for heavier partners. Both bodies continue under gravity.
            spec["env_pose"][0] = -.24 - half[0] - max(target["size_xyz_m"]) / 2 - .038
            target_velocity[0] = rng.uniform(1.45, 2.40)
            spec["env_vel"][0] = target_velocity[0] + rng.uniform(1.15, 2.05)
            spec["env_vel"][2] = target_velocity[2]
            spec["gripper_xz"] = (.16 + .12 * env_mass / (env_mass + target_mass), .88)
    if attempt > 12:
        spec["friction"] = .2
        target_velocity[4] = 0.
    spec["target_vel"] = target_velocity
    return spec


def _after(kind, counterpart, baseline, vertices, rng, *, horizon_range=(.070,.105)):
    spec = _spec(kind, ORDERS[1], counterpart, rng)
    release = int(baseline["phase_step"][-1])
    horizon = float(rng.uniform(*horizon_range))
    time = baseline["time"]
    index = min(len(time) - 1, np.searchsorted(time, time[release] + horizon))
    pose = baseline["block_pose"][index]
    r = Rotation.from_quat(pose[[4, 5, 6, 3]])
    bounds = r.apply(vertices)
    if kind == "floor":
        spec["env_pose"][2] = pose[2] + bounds[:, 2].min()
    elif kind == "wall":
        spec["env_half_size"] = np.array([.022, .45, .43])
        spec["env_pose"][:3] = pose[:3] + [bounds[:, 0].max() + .022, 0, 0]
    else:
        half = np.asarray(counterpart["size_xyz_m"]) / 2
        center = pose[:3] + [bounds[:, 0].max() + half[0], 0, 0]
        if kind == "free_block":
            impact_time = time[index]
            spec["env_vel"][:3] = rng.uniform([-.22, -.08, -.1], [.22, .08, .25])
            center -= impact_time * spec["env_vel"][:3] + np.array([0., 0., -.5 * 9.81 * impact_time**2])
        spec["env_pose"][:3] = center
    return spec


def _collect_asset(task):
    source, output, seed, trials, asset, boxes = task
    asset_id = asset["asset_id"]
    rng = np.random.default_rng(seed)
    rejected, failures, episodes = Counter(), [], []
    vertices, faces = _mesh(source / asset["mesh"])
    candidates = _grasp_candidates(vertices, faces)
    for trial in range(trials):
        baseline_set = None
        for attempt in range(1, 25):
            choice = candidates[int(rng.integers(min(5, len(candidates))))] if attempt < 7 else candidates[0]
            launch_seed = int(rng.integers(2**32))
            friction = FRICTION[trial % len(FRICTION)]
            baseline = _episode(asset, vertices, choice, np.random.default_rng(launch_seed), friction,
                                conservative=attempt >= 7)
            if not isinstance(baseline, str):
                baseline_set = (choice, launch_seed, friction, baseline[0], attempt >= 7)
                break
        for order in ORDERS:
            for kind in SCENARIOS:
                best = None
                for attempt in range(1, 49):
                    if order == ORDERS[1] and baseline_set is None:
                        break
                    counterpart = boxes[rng.integers(len(boxes))] if "block" in kind else None
                    if order == ORDERS[1]:
                        choice, launch_seed, friction, baseline, conservative = baseline_set
                        spec = _after(kind, counterpart, baseline, vertices, rng)
                    else:
                        choice = candidates[int(rng.integers(min(5, len(candidates))))] if attempt < 13 else candidates[0]
                        launch_seed = int(rng.integers(2**32))
                        friction, conservative = FRICTION[(trial + attempt - 1) % len(FRICTION)], attempt >= 13
                        spec = _before(kind, counterpart, rng, attempt, asset)
                    result = _episode(asset, vertices, choice, np.random.default_rng(launch_seed), friction,
                                      conservative=conservative, environment=spec)
                    if not isinstance(result, str):
                        best = result
                        break
                    rejected[f"{order}/{kind}/{result}"] += 1
                if best is None:
                    failures.append({"asset_id": asset_id, "event_order": order, "environment_kind": kind, "trial": trial})
                    print(f"Unfilled: {asset_id} {order} {kind}", flush=True)
                    continue
                data, summary = best
                episode_id = f"{asset_id}-{order}-{kind}-{trial + 1:02d}"
                relative = f"episodes/{episode_id}.npz"
                np.savez_compressed(output / relative, **data, asset_id=asset_id, schema_version=1)
                episodes.append({
                    "episode_id": episode_id, "asset_id": asset_id, "split": asset["split"], "file": relative,
                    "frames": len(data["time"]), "attempts": attempt, "event_order": order,
                    "environment_kind": kind, "environment_asset_id": spec["asset"]["asset_id"] if spec["asset"] else "",
                    "environment_half_size_m": spec["env_half_size"].tolist(),
                    "surface_friction": friction, "environment_friction": spec["friction"], **summary,
                })
    return asset_id, episodes, rejected, failures


def collect(source, output, seed, trials, limit_per_family=None, jobs=1):
    source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    assets = _assets(source, source_manifest)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Output directory must be empty: {output}")
    shutil.copytree(source / "models", output / "models")
    (output / "episodes").mkdir()
    manifest = {"schema_version": 1, "stage": "single_gripper_environment_contact", "seed": seed,
                "source_manifest": source.resolve().as_posix(), "frames": source_manifest["frames"],
                "assets": source_manifest["assets"], "episodes": [], "contact_sources": ["gripper", "environment"],
                "optional_model_inputs": ["surface_friction", "environment_friction"]}
    counts, rejected = Counter(), Counter()
    failures, tasks = [], []
    for i, asset in enumerate(assets.values()):
        family = asset["family"]
        if limit_per_family and counts[family] >= limit_per_family:
            continue
        counts[family] += 1
        boxes = [a for a in assets.values() if a["family"] == "box" and a["split"] == asset["split"]]
        tasks.append((source, output, [seed, i], trials, asset, boxes))
    with (ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else nullcontext()) as pool:
        results = pool.map(_collect_asset, tasks) if pool else map(_collect_asset, tasks)
        for asset_id, episodes, missed, gaps in results:
            manifest["episodes"].extend(episodes)
            rejected.update(missed)
            failures.extend(gaps)
            print(f"{asset_id}: {len(manifest['episodes'])} validated trajectories so far", flush=True)
    rows = manifest["episodes"]
    manifest["unfilled_cases"] = failures
    manifest["summary"] = {
        "asset_count": len({ep["asset_id"] for ep in rows}), "episode_count": len(rows),
        "frame_count": sum(ep["frames"] for ep in rows),
        "gripper_contact_rows": sum(ep["gripper_contact_rows"] for ep in rows),
        "environment_contact_rows": sum(ep["environment_contact_rows"] for ep in rows),
        "episodes_by_split": dict(Counter(ep["split"] for ep in rows)),
        "episodes_by_case": dict(Counter(f'{ep["event_order"]}/{ep["environment_kind"]}' for ep in rows)),
        "rejected_attempts": dict(rejected), "unfilled_cases": len(failures),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest["summary"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("datasets/free_flight_v1"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--trials", type=int, default=1, help="Episodes per asset and case.")
    parser.add_argument("--limit-per-family", type=int)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.seed < 0 or args.trials < 1 or args.jobs < 1 or (args.limit_per_family is not None and args.limit_per_family < 1):
        parser.error("Use a non-negative seed and positive trial and asset counts.")
    print(json.dumps(collect(args.source, args.out, args.seed, args.trials, args.limit_per_family, args.jobs), indent=2))
    print(f"Saved {args.out.resolve()}")


if __name__ == "__main__":
    main()
