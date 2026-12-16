"""Sample the shared MuJoCo asset OBJ surfaces into PCL PointXYZ files."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .environment_collision import _mesh


CLOUD_DIRECTORY = Path("datasets/asset_point_clouds_v1")
CLOUD_INDEX = CLOUD_DIRECTORY / "point_clouds.json"
DEFAULT_POINTS = 8192
DEFAULT_SEED = 20261214


def _sample_surface(vertices, faces, count, rng):
    triangles = vertices[faces]
    edges_a = triangles[:,1] - triangles[:,0]
    edges_b = triangles[:,2] - triangles[:,0]
    double_area = np.linalg.norm(np.cross(edges_a,edges_b),axis=1)
    valid = double_area > 0.
    area = double_area[valid]
    if not len(area) or len(area) > count:
        raise ValueError(f"Cannot cover {len(area)} surface triangles with {count} points.")

    # Guarantee coverage of small faces, then distribute the remaining points by area.
    quota = (count-len(area))*area/area.sum()
    whole = np.floor(quota).astype(int)
    per_face = whole+1
    remainder = count-per_face.sum()
    per_face[np.argsort(whole-quota,kind="stable")[:remainder]] += 1
    chosen = np.repeat(np.flatnonzero(valid),per_face)
    u,v = rng.random((2,count))
    root = np.sqrt(u)
    points = (triangles[chosen,0] + (root*(1-v))[:,None]*edges_a[chosen]
              + (root*v)[:,None]*edges_b[chosen])
    rng.shuffle(points)
    return points.astype("<f4"), int(valid.sum())


def _pcd(points):
    count = len(points)
    header = (
        "# PCD v0.7 - OBJ local coordinates, metres\n"
        "VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
        f"WIDTH {count}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {count}\nDATA binary\n"
    )
    return header.encode("ascii") + points.tobytes(order="C")


def generate(root, count=DEFAULT_POINTS, seed=DEFAULT_SEED):
    root = root.resolve()
    source = Path("datasets/free_flight_v1/manifest.json")
    manifest = json.loads((root/source).read_text(encoding="utf-8"))
    entries, payloads = [], {}
    for asset in manifest["assets"]:
        asset_id, split = asset["asset_id"], asset["split"]
        mesh = source.parent / asset["mesh"]
        digest = sha256((root/mesh).read_bytes()).hexdigest()
        rng = np.random.Generator(np.random.PCG64([seed,int(digest[:16],16)]))
        vertices,faces = _mesh(root/mesh)
        if not np.isfinite(vertices).all():
            raise ValueError(f"Non-finite vertices in {mesh}")
        points, sampled_faces = _sample_surface(vertices,faces,count,rng)
        path = CLOUD_DIRECTORY / split / f"{asset_id}.pcd"
        payload = _pcd(points)
        if path in payloads:
            raise ValueError(f"Duplicate asset path: {path}")
        payloads[path] = payload
        entries.append(dict(asset_id=asset_id, family=asset["family"], split=split,
                            file=path.as_posix(), frame_id=f"{asset_id}_local",
                            source_obj=mesh.as_posix(), source_obj_sha256=digest,
                            sha256=sha256(payload).hexdigest(), surface_triangles=sampled_faces))

    existing = {path.relative_to(root) for path in (root/CLOUD_DIRECTORY).rglob("*.pcd")}
    if existing-payloads.keys():
        raise ValueError(f"Point cloud directory contains unregistered files: {existing-payloads.keys()}")
    metadata = dict(
        schema_version=1,path_base="project_root",source_manifest=source.as_posix(),
        format="PCD",version="0.7",encoding="binary",fields=["x","y","z"],dtype="float32",
        points_per_asset=count,units="m",coordinate_frame="object_local",
        sampling="At least one uniform barycentric point per nondegenerate triangle; remainder by triangle area.",
        seed=seed,assets=entries,
        summary=dict(asset_count=len(entries),assets_by_split=dict(Counter(a["split"] for a in entries))),
    )
    payloads[CLOUD_INDEX] = (json.dumps(metadata,ensure_ascii=False,indent=2)+"\n").encode("utf-8")
    for relative,payload in payloads.items():
        path = root/relative
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary = path.with_suffix(path.suffix+".tmp")
        temporary.write_bytes(payload)
        temporary.replace(path)
    return metadata["summary"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.cwd())
    parser.add_argument("--points",type=int,default=DEFAULT_POINTS)
    parser.add_argument("--seed",type=int,default=DEFAULT_SEED)
    args = parser.parse_args()
    if args.points <= 0 or args.seed < 0:
        parser.error("Use a positive point count and a nonnegative seed.")
    print(json.dumps(generate(args.root,args.points,args.seed),indent=2))


if __name__ == "__main__":
    main()
