"""Generate single-body, contact-free MuJoCo trajectories and their OBJ meshes."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .grasp import PIECES


FAMILIES = ("box", "sphere", "cylinder", "soma", "convex", "polyvoxel")
DT = .0005
RECORD_DT = .005
AIR_DENSITY = 1.225
GRAVITY = np.array([0., 0., -9.81])


@dataclass
class Shape:
    vertices: np.ndarray
    faces: np.ndarray
    geoms: tuple[dict, ...]
    drag_coefficient: float


def _vector(values):
    return " ".join(f"{float(value):.17g}" for value in values)


def _hull(points):
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    triangles = points[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    flip = np.einsum("ij,ij->i", cross, hull.equations[:, :3]) < 0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    return faces


def _voxels(cells, edge):
    cells = sorted(cells)
    occupied = set(cells)
    vertices, faces, indices = [], [], {}
    for cell in cells:
        for axis, sign in product(range(3), (-1, 1)):
            normal = np.eye(3, dtype=int)[axis] * sign
            if tuple(np.array(cell) + normal) in occupied:
                continue
            u, v = np.eye(3, dtype=int)[[(axis + 1) % 3, (axis + 2) % 3]]
            center = 2 * np.array(cell) + normal
            corners = [center - u - v, center + u - v, center + u + v, center - u + v]
            quad = []
            for corner in corners:
                key = tuple(corner)
                if key not in indices:
                    indices[key] = len(vertices)
                    vertices.append(corner)
                quad.append(indices[key])
            if sign < 0:
                quad.reverse()
            a, b, c, d = quad
            faces.extend(((a, b, c), (a, c, d)))
    offset = np.mean(cells, axis=0)
    boxes = tuple(dict(type="box", size=_vector([edge / 2] * 3),
                       pos=_vector((np.array(cell) - offset) * edge)) for cell in cells)
    return Shape((np.array(vertices) / 2 - offset) * edge, np.array(faces), boxes, 1.1)


def _closed_mesh(vertices, faces):
    triangles = vertices[faces]
    volume = np.einsum("ij,ij->i", triangles[:, 0],
                       np.cross(triangles[:, 1], triangles[:, 2])).sum() / 6
    edges = np.concatenate((faces[:, :2], faces[:, 1:], faces[:, [2, 0]]))
    return volume > 0 and np.all(np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)[1] == 2)


def _make_shape(family, index, rng):
    if family == "soma":
        return _voxels(PIECES[index]["voxels"], rng.uniform(.023, .039))
    if family == "polyvoxel":
        target_count = int(rng.integers(6, 11))
        for _ in range(64):
            cells = {(0, 0, 0)}
            neighbors = np.vstack((np.eye(3, dtype=int), -np.eye(3, dtype=int)))
            while len(cells) < target_count:
                frontier = {tuple(np.array(cell) + shift) for cell in cells for shift in neighbors} - cells
                cells.add(sorted(frontier)[rng.integers(len(frontier))])
            shape = _voxels(cells, rng.uniform(.018, .033))
            if _closed_mesh(shape.vertices, shape.faces):
                return shape
        raise RuntimeError("Could not generate a watertight polyvoxel shape.")

    azimuth = np.arange(40) * (2 * np.pi / 40)
    ring = np.column_stack((np.cos(azimuth), np.sin(azimuth)))
    if family == "box":
        size = rng.uniform(.016, .052, 3)
        vertices = np.array(list(product((-1, 1), repeat=3))) * size
    elif family == "sphere":
        radius = rng.uniform(.021, .054)
        angles = np.arange(1, 20) * np.pi / 20
        vertices = radius * np.vstack([
            np.column_stack((ring * np.sin(angle), np.full(len(ring), np.cos(angle))))
            for angle in angles
        ] + [np.array([[0, 0, 1], [0, 0, -1]])])
        return Shape(vertices, _hull(vertices), (dict(type="sphere", size=str(radius)),), .47)
    elif family == "cylinder":
        radius, half_height = rng.uniform(.016, .042), rng.uniform(.019, .068)
        vertices = np.vstack([np.column_stack((ring * radius, np.full(len(ring), z)))
                              for z in (-half_height, half_height)])
        size = (radius, half_height)
    else:
        directions = rng.normal(size=(18, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        points = directions * rng.uniform(.65, 1.25, (18, 1)) * rng.uniform(.027, .052, 3)
        vertices = points[ConvexHull(points).vertices]
        faces = _hull(vertices)
        tri = vertices[faces]
        weights = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))
        centroid = (weights[:, None] * tri.sum(axis=1)).sum(axis=0) / (4 * weights.sum())
        return Shape(vertices - centroid, faces, (dict(type="mesh", mesh="surface"),), .95)
    return Shape(vertices, _hull(vertices), (dict(type=family, size=_vector(size)),), 1.05)


def _obj(shape):
    rows = ["# Metres, object local frame; outward triangle winding"]
    rows.extend("v " + _vector(vertex) for vertex in shape.vertices)
    rows.extend("f " + " ".join(str(int(i) + 1) for i in face) for face in shape.faces)
    return "\n".join(rows) + "\n"


def _mjcf(shape, asset_id, density):
    root = ET.Element("mujoco", model=asset_id)
    ET.SubElement(root, "compiler", alignfree="false")
    ET.SubElement(root, "option", timestep=str(DT), integrator="RK4", gravity=_vector(GRAVITY))
    if shape.geoms[0]["type"] == "mesh":
        ET.SubElement(ET.SubElement(root, "asset"), "mesh", name="surface", file=f"{asset_id}.obj")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 -2 4", dir="0 0 -1")
    body = ET.SubElement(world, "body", name="block")
    ET.SubElement(body, "freejoint", name="flight")
    for geom in shape.geoms:
        ET.SubElement(body, "geom", **geom, density=str(density), rgba=".85 .48 .19 1",
                      contype="0", conaffinity="0")
    ET.indent(root)
    return ET.tostring(root, encoding="unicode")


def _drag_area_vectors(shape):
    # Convex-envelope projection approximates the frontal area of the voxel unions.
    triangles = shape.vertices[_hull(shape.vertices)]
    return .5 * np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])


def _direction(rng):
    value = rng.normal(size=3)
    return value / np.linalg.norm(value)


def _episode(model, shape, rng, run):
    body = model.body("block").id
    mass = model.body_mass[body]
    inertia = model.body_inertia[body].copy()
    inertial_rotation = np.empty(9)
    mujoco.mju_quat2Mat(inertial_rotation, model.body_iquat[body])
    inertial_rotation = inertial_rotation.reshape(3, 3)
    if model.nbody != 2 or model.njnt != 1 or np.linalg.norm(model.body_ipos[body]) > 1e-7:
        raise RuntimeError("Expected one free body with its local origin at its centre of mass.")

    data = mujoco.MjData(model)
    rotation = Rotation.random(random_state=rng)
    quat = rotation.as_quat()[[3, 0, 1, 2]]
    speed_ranges = ((0., .6), (.6, 2.5), (2.5, 4.5), (4.5, 6.5))
    spin_ranges = ((0., .8), (.8, 6.), (6., 15.), (15., 30.))
    linear = rng.uniform(*speed_ranges[run % 4]) * _direction(rng)
    angular = rng.uniform(*spin_ranges[(run // 2 + run) % 4]) * _direction(rng)
    intervals = int(rng.integers(80, 121))
    duration = intervals * RECORD_DT
    min_height = .2 + max(0., -linear[2] * duration - .5 * GRAVITY[2] * duration**2)
    position = np.r_[rng.uniform(-.3, .3, 2), min_height + rng.uniform(.15, .65)]
    data.qpos[:] = np.r_[position, quat]
    data.qvel[:] = np.r_[linear, rotation.inv().apply(angular)]
    stride = round(RECORD_DT / DT)
    physics_steps = intervals * stride
    pose = np.empty((intervals + 1, 7))
    velocity = np.empty((intervals + 1, 6))
    acceleration = np.empty_like(velocity)
    raw_velocity = np.empty_like(velocity)
    drag_samples = np.empty((intervals + 1, 3))
    drag_impulse = np.zeros(3)
    matrix = np.empty(9)
    axes = matrix.reshape(3, 3)
    area_vectors = _drag_area_vectors(shape)
    radius = float(shape.geoms[0]["size"]) if shape.geoms[0]["type"] == "sphere" else None
    for step in range(physics_steps + 1):
        mujoco.mju_quat2Mat(matrix, data.qpos[3:])
        if radius is None:
            area_speed = .5 * np.abs(area_vectors @ (axes.T @ data.qvel[:3])).sum()
        else:
            area_speed = np.pi * radius**2 * np.linalg.norm(data.qvel[:3])
        drag = -.5 * AIR_DENSITY * shape.drag_coefficient * area_speed * data.qvel[:3]
        if step % stride == 0:
            k = step // stride
            pose[k] = data.qpos
            raw_velocity[k] = data.qvel
            velocity[k] = np.r_[data.qvel[:3], axes @ data.qvel[3:]]
            principal_axes = axes @ inertial_rotation
            omega = inertial_rotation.T @ data.qvel[3:]
            alpha = -np.cross(omega, inertia * omega) / inertia
            acceleration[k] = np.r_[GRAVITY + drag / mass, principal_axes @ alpha]
            drag_samples[k] = drag
        if step < physics_steps:
            data.xfrc_applied[body, :3] = drag
            drag_impulse += drag * DT
            mujoco.mj_step(model, data)
            if data.ncon:
                raise RuntimeError("An unexpected contact occurred in free flight.")
    position_ok = np.min(pose[:, 2]) > 0
    linear_residual = np.linalg.norm(mass * (velocity[-1, :3] - linear - GRAVITY * duration) - drag_impulse)
    rotations = Rotation.from_quat(pose[:, [4, 5, 6, 3]]).as_matrix() @ inertial_rotation
    local_omega = np.einsum("nji,nj->ni", rotations, velocity[:, 3:])
    momentum = np.einsum("nij,nj->ni", rotations, inertia * local_omega)
    angular_residual = np.linalg.norm(momentum - momentum[0], axis=1).max()
    if (not position_ok or not np.isfinite(velocity).all() or linear_residual > 1e-8
            or angular_residual > 2e-5 * np.linalg.norm(momentum[0]) + 1e-10):
        raise RuntimeError(f"Free-flight verification failed: height={position_ok}, "
                           f"linear residual={linear_residual:g}, angular residual={angular_residual:g}")
    return dict(time=np.arange(intervals + 1) * RECORD_DT, qpos=pose, qvel=raw_velocity,
                block_pose=pose, block_velocity=velocity, block_acceleration=acceleration,
                block_drag_force=drag_samples, timestep=DT, record_dt=RECORD_DT,
                gravity=GRAVITY, mass_kg=mass, principal_inertia_kg_m2=inertia,
                principal_axes_quat_wxyz=model.body_iquat[body].copy(),
                contact_step=np.empty(0, dtype=np.int64), contact_force=np.empty((0, 3))), {
        "linear_momentum_residual_N_s": float(linear_residual),
        "angular_momentum_residual_N_m_s": float(angular_residual),
    }


def collect(output, seed, assets_per_family, trials):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Output directory must be empty: {output}")
    models, episodes = output / "models", output / "episodes"
    models.mkdir()
    episodes.mkdir()
    rng = np.random.default_rng(seed)
    manifest = {
        "schema_version": 1, "stage": "free_flight_single_object_no_contacts", "seed": seed,
        "mujoco_version": mujoco.__version__, "physics_dt_s": DT, "record_dt_s": RECORD_DT,
        "gravity_m_s2": GRAVITY.tolist(), "air_density_kg_m3": AIR_DENSITY,
        "frames": {"pose": "world xyz and wxyz; object origin at centre of mass",
                   "velocity": "world linear xyz then angular xyz",
                   "acceleration": "world linear xyz then angular xyz",
                   "mesh": "object local frame in metres"},
        "assets": [], "episodes": [],
    }
    for family in FAMILIES:
        count = len(PIECES) if family == "soma" else assets_per_family
        order = rng.permutation(count)
        splits = {order[-2]: "validation", order[-1]: "test"}
        for index in range(count):
            asset_id = f"{family}-{index + 1:03d}"
            shape = _make_shape(family, index, rng)
            if not _closed_mesh(shape.vertices, shape.faces):
                raise RuntimeError(f"Invalid OBJ mesh: {asset_id}")
            density = float(np.exp(rng.uniform(np.log(90), np.log(1600))))
            mesh_path = models / f"{asset_id}.obj"
            model_path = models / f"{asset_id}.xml"
            mesh_path.write_text(_obj(shape), encoding="utf-8")
            model_path.write_text(_mjcf(shape, asset_id, density), encoding="utf-8")
            model = mujoco.MjModel.from_xml_path(str(model_path))
            split = splits.get(index, "train")
            manifest["assets"].append({
                "asset_id": asset_id, "family": family, "split": split,
                "mesh": mesh_path.relative_to(output).as_posix(), "mjcf": model_path.relative_to(output).as_posix(),
                "density_kg_m3": density, "mass_kg": float(model.body_mass[1]),
                "drag_coefficient": shape.drag_coefficient,
                "mesh_vertex_count": len(shape.vertices), "mesh_triangle_count": len(shape.faces),
                "size_xyz_m": np.ptp(shape.vertices, axis=0).tolist(),
            })
            for run in range(trials):
                episode_id = f"{asset_id}-flight-{run + 1:03d}"
                capture, checks = _episode(model, shape, rng, run)
                path = episodes / f"{episode_id}.npz"
                np.savez_compressed(path, **capture, asset_id=asset_id, schema_version=1,
                                    initial_pose=capture["block_pose"][0],
                                    initial_velocity=capture["block_velocity"][0],
                                    initial_acceleration=capture["block_acceleration"][0])
                manifest["episodes"].append({
                    "episode_id": episode_id, "asset_id": asset_id, "split": split,
                    "file": path.relative_to(output).as_posix(), "frames": len(capture["time"]),
                    "duration_s": float(capture["time"][-1]),
                    "initial_pose": capture["block_pose"][0].tolist(),
                    "initial_velocity": capture["block_velocity"][0].tolist(),
                    "initial_acceleration": capture["block_acceleration"][0].tolist(),
                    **checks,
                })
        print(f"{family}: {count} models, {count * trials} trajectories", flush=True)

    manifest["summary"] = {
        "asset_count": len(manifest["assets"]), "episode_count": len(manifest["episodes"]),
        "frame_count": sum(episode["frames"] for episode in manifest["episodes"]),
        "episodes_by_split": dict(Counter(episode["split"] for episode in manifest["episodes"])),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest["summary"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New or empty dataset directory.")
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--assets-per-family", type=int, default=8, help="All seven Soma pieces are always used.")
    parser.add_argument("--trials-per-asset", type=int, default=16)
    args = parser.parse_args()
    if args.seed < 0 or args.assets_per_family < 3 or args.trials_per_asset < 1:
        parser.error("Use seed >= 0, at least 3 assets per family and at least 1 trial per asset.")
    print(json.dumps(collect(args.out, args.seed, args.assets_per_family, args.trials_per_asset), indent=2))
    print(f"Saved {args.out.resolve()}")


if __name__ == "__main__":
    main()
