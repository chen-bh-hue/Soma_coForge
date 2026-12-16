"""Inventory the local MuJoCo datasets without copying their trajectory files."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
from html import escape
import json
from pathlib import Path

import numpy as np

from .asset_point_clouds import CLOUD_INDEX


BATCHES = {
    "free_flight_v1": ("无夹爪 · 自由飞行", 0, False, "单物块初始位姿与速度变化"),
    "environment_collision_v1": ("无夹爪 · 环境碰撞", 0, True, "地面、墙面、固定物块和自由物块"),
    "single_gripper_v1": ("单夹爪 · 追夹与释放", 1, False, "侧向追夹、双指夹持、释放"),
    "gripper_environment_v1": ("单夹爪 · 追夹与环境碰撞", 1, True, "先碰撞再夹持，或释放后碰撞"),
    "two_gripper_relay_v1": ("双夹爪 · 依次夹取", 2, False, "首爪释放后再起步追夹"),
    "two_gripper_environment_v1": ("双夹爪 · 接力与环境碰撞", 2, True, "首次夹取前、两次夹取之间、第二次释放后"),
    "sustained_grasp_v1": ("单夹爪 · 持续夹持", 1, False, "平移、转动及组合动作"),
    "cooperative_grasp_v1": ("双夹爪 · 同时持续夹持", 2, False, "共同平移、转动及换向"),
    "cooperative_environment_v1": ("双夹爪 · 同时持续夹持与环境接触", 2, True, "共同夹持时轻触四类环境"),
    "cooperative_differential_v1": ("双夹爪 · 差动夹持", 2, False, "位置、姿态、组合差动与启动时序差动"),
}
SPLITS = ("train", "validation", "test")
TEMPLATE = Path(__file__).with_name("model") / "dataset_catalog.html"


def _read_batch(root, manifest_path):
    folder = manifest_path.parent
    batch_id = folder.name
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    name, grippers, environment, description = BATCHES.get(
        batch_id, (manifest["stage"], None, None, "")
    )
    assets = {}
    for row in manifest["assets"]:
        asset = row.copy()
        for key in ("mesh", "mjcf"):
            path = folder / row[key]
            asset[f"{key}_sha256"] = sha256(path.read_bytes()).hexdigest()
            asset[key] = path.relative_to(root).as_posix()
        assets[asset["asset_id"]] = asset

    episodes, referenced = [], set()
    field_counts, cases, summary = Counter(), Counter(), Counter()
    physics_dt, state_dt = set(), set()
    for row in manifest["episodes"]:
        path = folder / row["file"]
        referenced.add(path)
        asset = assets[row["asset_id"]]
        counterpart = assets.get(row.get("environment_asset_id") or "")
        if row.get("environment_asset_id") and counterpart is None:
            raise ValueError(f"Environment asset is missing for {path}")
        if asset["split"] != row["split"] or counterpart and counterpart["split"] != row["split"]:
            raise ValueError(f"Inconsistent asset split in {path}")
        with np.load(path, allow_pickle=False) as data:
            fields = set(data.files)
            time = data["time"]
            physics = float(data["timestep"].item())
            interval = float(data["record_dt"].item()) if "record_dt" in fields else physics
            if len(time) != row["frames"] or not np.allclose(np.diff(time), interval):
                raise ValueError(f"Frame metadata does not match {path}")
            field_counts.update(fields)
            contacts = data["contact_step"].size if "contact_step" in fields else 0
        physics_dt.add(physics)
        state_dt.add(interval)
        kind = row.get("environment_kind") or ""
        order = row.get("event_order") or ""
        differential = row.get("differential_case") or ""
        case = "/".join(part for part in (order,kind,differential) if part)
        cases[case or manifest["stage"]] += 1
        summary[row["split"]] += 1
        episodes.append(dict(
            batch_id=batch_id, episode_id=row["episode_id"], split=row["split"],
            asset_id=asset["asset_id"], family=asset["family"], gripper_count=grippers,
            environment_kind=kind, environment_asset_id=counterpart["asset_id"] if counterpart else "",
            environment_mesh=counterpart["mesh"] if counterpart else "", event_order=order,
            differential_case=differential, source_episode_id=row.get("source_episode_id",""),
            physics_dt_s=physics, state_dt_s=interval, frames=len(time),
            duration_s=round(float(time[-1]-time[0]),9), contact_rows=contacts,
            has_recorded_point_cloud="cloud_xyz_world" in fields,
            file=path.relative_to(root).as_posix(), model_obj=asset["mesh"], model_mjcf=asset["mjcf"],
            bytes=path.stat().st_size,
        ))

    if referenced != set((folder / "episodes").glob("*.npz")) or len(referenced) != len(episodes):
        raise ValueError(f"Trajectory files and manifest disagree in {folder}")
    if dict(summary) != manifest["summary"]["episodes_by_split"]:
        raise ValueError(f"Split counts and manifest disagree in {folder}")
    viewer = folder / "viewer.html"
    batch = dict(
        batch_id=batch_id, name=name, description=description, stage=manifest["stage"],
        source_schema_version=manifest["schema_version"], gripper_count=grippers, has_environment=environment,
        manifest=manifest_path.relative_to(root).as_posix(),
        viewer=viewer.relative_to(root).as_posix() if viewer.is_file() else None,
        episode_count=len(episodes), asset_count=len(assets), episodes_by_split=dict(summary),
        episodes_by_case=dict(sorted(cases.items())), physics_dt_s=sorted(physics_dt), state_dt_s=sorted(state_dt),
        recorded_point_cloud_episodes=sum(row["has_recorded_point_cloud"] for row in episodes),
        frames=sum(row["frames"] for row in episodes), contact_rows=sum(row["contact_rows"] for row in episodes),
        bytes=sum(row["bytes"] for row in episodes), unfilled_cases=manifest.get("unfilled_cases",[]),
        npz_field_episode_counts=dict(sorted(field_counts.items())), contact_sources=manifest.get("contact_sources"),
    )
    return batch, assets, episodes


def _samples(root):
    samples = []
    for path in sorted((root / "samples").glob("*.npz")):
        relative = path.relative_to(root).as_posix()
        with np.load(path, allow_pickle=False) as data:
            time = data["time"]
            samples.append(dict(
                file=relative, frames=len(time), duration_s=round(float(time[-1]-time[0]),9),
                timestep_s=float(data["timestep"].item()), gripper_count=1 if data["gripper_pose"].ndim == 2 else 2,
                point_cloud_frames=len(data["cloud_state_index"]) if "cloud_state_index" in data.files else 0,
                bytes=path.stat().st_size, replay=f"python -m mujoco_simu.flight_contact --replay {relative}",
            ))
    return samples


def _attach_point_clouds(root, models, episodes):
    index = root/CLOUD_INDEX
    point_clouds = None
    if index.is_file():
        point_clouds = json.loads(index.read_text(encoding="utf-8"))
        for entry in point_clouds.pop("assets"):
            asset = models[entry["asset_id"]]
            path = root/entry["file"]
            if (asset["split"] != entry["split"] or asset["mesh_sha256"] != entry["source_obj_sha256"]
                    or sha256(path.read_bytes()).hexdigest() != entry["sha256"]):
                raise ValueError(f"Point cloud does not match its asset metadata: {path}")
            asset["geometry_point_cloud"] = entry["file"]
        point_clouds["manifest"] = CLOUD_INDEX.as_posix()
    for row in episodes:
        row["geometry_point_cloud"] = models[row["asset_id"]].get("geometry_point_cloud","")
        environment = models.get(row["environment_asset_id"],{})
        row["environment_geometry_point_cloud"] = environment.get("geometry_point_cloud","")
    return point_clouds


def _cloud_section(catalog):
    clouds = catalog["geometry_point_clouds"]
    if clouds is None:
        return ""
    target = Counter(row["asset_id"] for row in catalog["episodes"])
    environment = Counter(row["environment_asset_id"] for row in catalog["episodes"])
    labels = dict(zip(SPLITS,("训练","验证","测试")))
    rows = []
    for asset in catalog["assets"]:
        path = asset.get("geometry_point_cloud")
        if not path:
            continue
        asset_id = asset["asset_id"]
        rows.append(
            f'<tr><th scope="row">{escape(asset_id)}</th><td>{labels[asset["split"]]}</td>'
            f'<td class="numeric">{target[asset_id]:,}</td><td class="numeric">{environment[asset_id]:,}</td>'
            f'<td><a href="../../{escape(path)}" download>PCD</a></td></tr>'
        )
    return (
        '<section id="point-clouds" aria-labelledby="point-cloud-heading">'
        '<h2 id="point-cloud-heading">物块表面点云</h2>'
        f'<p>每份 {clouds["points_per_asset"]:,} 点 · PCD XYZ · 物块局部坐标 · 米。'
        '逐轨迹 CSV 同时给出目标与环境物块对应的 PCD 路径。</p>'
        f'<p><a href="../../{escape(clouds["manifest"])}">下载点云元数据</a></p>'
        '<details><summary>查看物块、数据划分及关联轨迹数</summary>'
        '<div class="table-wrapper"><table><thead><tr><th scope="col">物块</th><th scope="col">划分</th>'
        '<th class="numeric" scope="col">作为目标的轨迹</th><th class="numeric" scope="col">作为环境的轨迹</th>'
        '<th scope="col">下载</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div></details></section>'
    )


def _render(catalog, output):
    def rows(batch):
        if batch["viewer"]:
            viewer = f'<a href="../../{escape(batch["viewer"])}">回放</a>'
        else:
            viewer = "—"
        counts = "".join(f'<td class="numeric">{batch["episodes_by_split"].get(split,0):,}</td>' for split in SPLITS)
        milliseconds = " / ".join(f"{dt*1000:g}" for dt in batch["state_dt_s"])
        gaps = len(batch["unfilled_cases"])
        detail = f'<span class="gap">待补 {gaps} 个案例</span>' if gaps else ""
        return (
            f'<tr data-grippers="{batch["gripper_count"]}" data-env="{int(bool(batch["has_environment"]))}">'
            f'<th scope="row">{escape(batch["name"])}<span>{escape(batch["description"])}</span>{detail}</th>'
            f'<td class="numeric">{batch["episode_count"]:,}</td>{counts}'
            f'<td class="numeric">{milliseconds}</td>'
            f'<td class="links">{viewer}<a href="../../{escape(batch["manifest"])}">清单</a></td></tr>'
        )

    samples = "".join(
        f'<li><a href="../../{escape(s["file"])}">{escape(Path(s["file"]).name)}</a>'
        f' <span>{s["gripper_count"]} 夹爪 · {s["point_cloud_frames"]} 帧点云</span>'
        f'<code>{escape(s["replay"])}</code></li>' for s in catalog["samples"]
    )
    totals = catalog["summary"]
    values = {
        "ROWS": "".join(rows(batch) for batch in catalog["batches"]),
        "EPISODE_COUNT": f'{totals["episode_count"]:,}',
        "ASSET_COUNT": str(totals["asset_count"]), "BATCH_COUNT": str(totals["batch_count"]),
        "TRAIN": f'{totals["episodes_by_split"]["train"]:,}',
        "VALIDATION": f'{totals["episodes_by_split"]["validation"]:,}',
        "TEST": f'{totals["episodes_by_split"]["test"]:,}',
        "SIZE": f'{totals["bytes"] / 1024**3:.2f} GiB',
        "GAPS": str(totals["unfilled_cases"]), "SAMPLES": samples,
        "POINT_CLOUDS": _cloud_section(catalog),
        "POINT_CLOUD_LINK": '<a class="button" href="#point-clouds">物块点云</a>' if catalog["geometry_point_clouds"] else "",
    }
    html = TEMPLATE.read_text(encoding="utf-8")
    for key,value in values.items():
        html = html.replace("{{"+key+"}}",value)
    (output / "index.html").write_text(html,encoding="utf-8")


def build(root):
    root = root.resolve()
    manifests = sorted((root/"datasets").glob("*/manifest.json"))
    batch_order = list(BATCHES)
    manifests.sort(key=lambda path: batch_order.index(path.parent.name) if path.parent.name in BATCHES else len(BATCHES))
    batches, episodes, models = [], [], {}
    for manifest in manifests:
        batch, assets, records = _read_batch(root,manifest)
        batches.append(batch)
        episodes.extend(records)
        for asset_id,asset in assets.items():
            canonical = models.setdefault(asset_id,asset)
            for key in ("split","mesh_sha256","mjcf_sha256"):
                if canonical[key] != asset[key]:
                    raise ValueError(f"{asset_id} has inconsistent {key} in {manifest}")
    if not episodes:
        raise ValueError("No dataset manifests with episodes found")
    index = {row["episode_id"]:row for row in episodes}
    if len(index) != len(episodes):
        raise ValueError("Episode IDs are not unique")
    for row in episodes:
        parent = row["source_episode_id"]
        row["source_batch_id"] = index[parent]["batch_id"] if parent in index else ""
        if parent and (parent not in index or index[parent]["split"] != row["split"]):
            raise ValueError(f"Missing or cross-split source episode for {row['episode_id']}: {parent}")
    clouds = _attach_point_clouds(root,models,episodes)
    summary = dict(
        episode_count=len(episodes), batch_count=len(batches), asset_count=len(models),
        episodes_by_split=dict(Counter(row["split"] for row in episodes)),
        assets_by_split=dict(Counter(row["split"] for row in models.values())),
        assets_by_family=dict(Counter(row["family"] for row in models.values())),
        frames=sum(b["frames"] for b in batches), bytes=sum(b["bytes"] for b in batches),
        contact_rows=sum(b["contact_rows"] for b in batches),
        unfilled_cases=sum(len(b["unfilled_cases"]) for b in batches),
        recorded_point_cloud_episodes=sum(b["recorded_point_cloud_episodes"] for b in batches),
        assets_with_geometry_point_cloud=sum("geometry_point_cloud" in asset for asset in models.values()),
        episodes_with_geometry_point_cloud=sum(bool(row["geometry_point_cloud"]) for row in episodes),
    )
    catalog = dict(catalog_version=1,path_base="project_root",summary=summary,batches=batches,geometry_point_clouds=clouds,
                   assets=list(models.values()),samples=_samples(root),episodes=episodes)
    output = root/"datasets"/"catalog"
    output.mkdir(exist_ok=True)
    with (output/"episodes.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=list(episodes[0]))
        writer.writeheader()
        writer.writerows(episodes)
    (output/"catalog.json").write_text(json.dumps(catalog,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    _render(catalog,output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    print(json.dumps(build(args.root),ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
