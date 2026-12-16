"""Pack the collected MuJoCo trajectories and read uniform prediction windows."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from hashlib import sha256
import json
import operator
from pathlib import Path
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation


DT = .005
HISTORY = 20
HORIZON = 5
POINTS = 8192
MAX_GRIPPERS = 2
SPLITS = ("train", "validation", "test")
ENV_TYPES = ("none", "floor", "wall", "fixed_block", "free_block")
FRAME_SHAPES = {"object": (19,), "grippers": (MAX_GRIPPERS, 24), "environment": (13,)}
OUTPUT = Path("datasets/training_windows_v1")
INDEX = "training_index.json"
COOPERATIVE = {"cooperative_grasp_v1", "cooperative_environment_v1", "cooperative_differential_v1"}


def _pcd(path):
    header, binary = path.read_bytes().split(b"DATA binary\n", 1)
    if b"FIELDS x y z\n" not in header or b"POINTS 8192\n" not in header or len(binary) != POINTS*12:
        raise ValueError(f"Expected a binary PCD with {POINTS} PointXYZ points: {path}")
    points = np.frombuffer(binary, dtype="<f4").reshape(POINTS,3)
    if not np.isfinite(points).all():
        raise ValueError(f"Non-finite point coordinates in {path}")
    return points


def _rate(values):
    return np.concatenate([np.zeros_like(values[:1]), np.diff(values,axis=0)/DT])


def _gripper_frames(data, frames, count, batch):
    result = np.zeros((len(frames),*FRAME_SHAPES["grippers"]))
    if not count:
        return result
    tips, pose, opening, twist = (data[key][frames] for key in
                                  ("tip_endpoints","gripper_pose","opening","tip_line_velocity"))
    if count == 1:
        tips, pose, opening, twist = (array[:,None] for array in (tips,pose,opening,twist))
    if "planned_grasp_width" in data.files:
        width = np.asarray(data["planned_grasp_width"]).reshape(count)
    elif batch in COOPERATIVE:
        width = data["gripper_open_width"]-.038
    else:
        raise ValueError(f"Missing grasp reference width in {batch}")
    if not np.isfinite(width).all() or np.any(width<=0.):
        raise ValueError(f"Invalid grasp reference width in {batch}")
    result[:,:count] = np.concatenate(
        [tips.reshape(len(frames),count,6), pose[...,3:], opening[...,None],
         (opening/width)[...,None], twist, _rate(twist)],axis=-1)
    return result


def _unpack_episode(root, row):
    episode_id, kind, count = row["episode_id"], row["environment_kind"] or "none", row["gripper_count"]
    if kind not in ENV_TYPES or count not in (0,1,2):
        raise ValueError(f"Unsupported scene metadata for {episode_id}")
    with np.load(root/row["file"], allow_pickle=False) as data:
        time = data["time"]
        timestep = data["timestep"].item()
        steps = data["physics_step_at_frame"] if "physics_step_at_frame" in data.files else np.rint(time/timestep).astype(int)
        if not np.allclose(time,steps*timestep,rtol=0,atol=1e-9):
            raise ValueError(f"Time and physics steps disagree in {episode_id}")
        stride = round(DT/timestep)
        frames = np.flatnonzero((steps-steps[0])%stride==0)
        if not np.allclose(time[frames],time[0]+np.arange(len(frames))*DT,rtol=0,atol=1e-9):
            raise ValueError(f"Incomplete 200 Hz time grid in {episode_id}")
        twist = data["block_velocity"][frames]
        obj = np.column_stack([data["block_pose"][frames],twist,_rate(twist)])
        gripper = _gripper_frames(data,frames,count,row["batch_id"])
        env = np.zeros((len(frames),*FRAME_SHAPES["environment"]))
        dynamic, mass, friction = False, 0., 0.
        half_size, inertia = np.zeros(3), np.zeros(3)
        if kind != "none":
            if data["environment_kind"].item()!=kind or data["environment_asset_id"].item()!=row["environment_asset_id"]:
                raise ValueError(f"Environment metadata disagrees in {episode_id}")
            env = np.column_stack([data["environment_pose"][frames],data["environment_velocity"][frames]])
            friction_key = "environment_friction" if "environment_friction" in data.files else "surface_friction"
            friction = data[friction_key].item()
            if kind == "wall":
                half_size = data["environment_half_size"]
            dynamic = bool(data["environment_dynamic"].item())
            if dynamic != (kind=="free_block"):
                raise ValueError(f"Incorrect environment dynamics flag in {episode_id}")
            if dynamic:
                mass = data["environment_mass_kg"].item()
                inertia = data["environment_principal_inertia_kg_m2"]
        values = dict(object=obj,grippers=gripper,environment=env)
        gravity = data["gravity"]
        meta = dict(start_time_s=float(time[0]),gravity=gravity.tolist(), environment_type=ENV_TYPES.index(kind),
                    environment_half_size_m=half_size.tolist(),environment_dynamic=dynamic,
                    environment_friction=friction,environment_mass_kg=mass,
                    environment_inertia_kg_m2=inertia.tolist())
        if not all(np.isfinite(x).all() for x in (*values.values(),gravity,half_size,inertia,[mass,friction])):
            raise ValueError(f"Non-finite training features in {episode_id}")
    return values,meta


def _frame_count(row):
    return 1+(row["frames"]-1)//round(DT/row["state_dt_s"])


def _pack_split(root, folder, entries, assets):
    folder.mkdir()
    counts = [_frame_count(row) for row in entries]
    arrays = {key:np.lib.format.open_memmap(folder/f"{key}.npy",mode="w+",dtype="<f8",shape=(sum(counts),*shape))
              for key,shape in FRAME_SHAPES.items()}
    result, offset, windows = [], 0, 0
    for row,frame_count in zip(entries,counts):
        values,meta = _unpack_episode(root,row)
        target_index, target_asset = assets[row["asset_id"]]
        env_index, env_asset = assets.get(row["environment_asset_id"],(-1,{}))
        if (row["split"] != target_asset["split"] or row["geometry_point_cloud"] != target_asset["geometry_point_cloud"]
                or env_asset and (row["split"] != env_asset["split"] or
                                  row["environment_geometry_point_cloud"] != env_asset["geometry_point_cloud"])):
            raise ValueError(f"Point cloud and split disagree in {row['episode_id']}")
        if any(len(array)!=frame_count for array in values.values()):
            raise ValueError(f"Packed frame count disagrees in {row['episode_id']}")
        for key,array in values.items():
            arrays[key][offset:offset+frame_count] = array
        count = max(0,frame_count-HISTORY-HORIZON)
        result.append(dict(episode_id=row["episode_id"],batch_id=row["batch_id"],source_file=row["file"],
                           asset_index=target_index,environment_asset_index=env_index,gripper_count=row["gripper_count"],
                           frame_start=offset,frame_count=frame_count,window_start=windows,window_count=count,**meta))
        offset += frame_count
        windows += count
    for array in arrays.values():
        array.flush()
    return dict(trajectory_count=len(entries),frame_count=offset,window_count=windows,episodes=result)


def pack(project, output, episode_ids=()):
    project, output = project.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Training output already exists: {output}")
    catalog_path = project/"datasets/catalog/catalog.json"
    payload = catalog_path.read_bytes()
    catalog = json.loads(payload)
    rows = catalog["episodes"]
    if episode_ids:
        selected = set(episode_ids)
        rows = [row for row in rows if row["episode_id"] in selected]
        if {row["episode_id"] for row in rows} != selected:
            raise ValueError("At least one requested episode is missing from the catalog.")
    assets = catalog["assets"]
    by_id = {asset["asset_id"]:(index,asset) for index,asset in enumerate(assets)}
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="training-pack-",dir=output.parent) as temporary:
        folder = Path(temporary)/"packed"
        folder.mkdir()
        points = np.stack([_pcd(project/asset["geometry_point_cloud"]) for asset in assets])
        np.save(folder/"asset_points.npy",points,allow_pickle=False)
        splits = {}
        for split in SPLITS:
            entries = [row for row in rows if row["split"]==split]
            splits[split] = _pack_split(project,folder/split,entries,by_id)
            details = splits[split]
            print(f"{split}: {details['trajectory_count']:,} trajectories, {details['window_count']:,} windows",flush=True)
        summary = {key:sum(split[key] for split in splits.values())
                   for key in ("trajectory_count","frame_count","window_count")}
        manifest = dict(schema_version=1,state_dt_s=DT,history_frames=HISTORY,prediction_frames=HORIZON,
                        first_anchor_frame=HISTORY,points_per_asset=POINTS,environment_types=list(ENV_TYPES),
                        geometry_units="m",feature_frame="object_at_anchor",source_catalog_sha256=sha256(payload).hexdigest(),
                        summary=summary,assets=[dict(asset_id=a["asset_id"],split=a["split"],
                                                    geometry_point_cloud=a["geometry_point_cloud"]) for a in assets],
                        splits=splits)
        (folder/INDEX).write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        folder.rename(output)
    return summary


def _rotation(wxyz):
    return Rotation.from_quat(wxyz[..., [1,2,3,0]].reshape(-1,4))


def _relative_quaternion(wxyz, to_local):
    q = (to_local*_rotation(wxyz)).as_quat()[:,[3,0,1,2]]
    q *= np.where(q[:,:1]<0.,-1.,1.)
    return q.reshape(wxyz.shape)


def _rotate(values, to_local):
    return to_local.apply(values.reshape(-1,3)).reshape(values.shape)


def _pose_history(frames, origin, to_local):
    return np.concatenate([_rotate(frames[:,:3]-origin,to_local),
                           _relative_quaternion(frames[:,3:7],to_local),
                           _rotate(frames[:,7:],to_local)],axis=1).astype(np.float32)


class PredictionDataset:
    """Map-style NumPy dataset; also usable with PyTorch DataLoader."""

    def __init__(self, path, split):
        self.path = Path(path).resolve()
        self.split = split
        if split not in SPLITS:
            raise ValueError(f"Expected one of {SPLITS}, got {split}")
        with (self.path/INDEX).open(encoding="utf-8") as file:
            manifest = json.load(file)
        if (manifest["schema_version"],manifest["state_dt_s"],manifest["history_frames"],manifest["prediction_frames"]) != (1,DT,HISTORY,HORIZON):
            raise ValueError("Incompatible training dataset format")
        record = manifest["splits"][split]
        self.episodes = [episode for episode in record["episodes"] if episode["window_count"]]
        self._ends = [episode["window_start"]+episode["window_count"] for episode in self.episodes]
        self._length = record["window_count"]
        self._arrays = None
        self._points = None

    def __len__(self):
        return self._length

    def __getstate__(self):
        return {**self.__dict__,"_arrays":None,"_points":None}

    def __getitem__(self, index):
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if not 0<=index<len(self):
            raise IndexError(index)
        if self._arrays is None:
            self._arrays = {key:np.load(self.path/self.split/f"{key}.npy",mmap_mode="r",allow_pickle=False)
                            for key in FRAME_SHAPES}
            self._points = np.load(self.path/"asset_points.npy",mmap_mode="r",allow_pickle=False)
        ep = self.episodes[bisect_right(self._ends,index)]
        local_frame = HISTORY+index-ep["window_start"]
        anchor = ep["frame_start"]+local_frame
        past = slice(anchor-HISTORY+1,anchor+1)
        future = self._arrays["object"][anchor+1:anchor+1+HORIZON]
        now = self._arrays["object"][anchor]
        origin, to_local = now[:3], _rotation(now[3:7])[0].inv()
        count = ep["gripper_count"]
        gripper = np.zeros((HISTORY,*FRAME_SHAPES["grippers"]),dtype=np.float32)
        if count:
            raw = self._arrays["grippers"][past,:count]
            gripper[:,:count,:6] = _rotate(raw[:,:,:6].reshape(HISTORY,count,2,3)-origin,to_local).reshape(HISTORY,count,6)
            gripper[:,:count,6:10] = _relative_quaternion(raw[:,:,6:10],to_local)
            gripper[:,:count,10:12] = raw[:,:,10:12]
            gripper[:,:count,12:] = _rotate(raw[:,:,12:],to_local)
        environment_type = ep["environment_type"]
        env_asset = ep["environment_asset_index"]
        physics = [ep["environment_friction"],ep["environment_mass_kg"],*ep["environment_inertia_kg_m2"]]
        return dict(
            object_points=self._points[ep["asset_index"]].copy(),
            object_history=_pose_history(self._arrays["object"][past],origin,to_local),
            gripper_history=gripper,
            gripper_present=np.broadcast_to(np.arange(MAX_GRIPPERS)<count,(HISTORY,MAX_GRIPPERS)).copy(),
            environment_history=(_pose_history(self._arrays["environment"][past],origin,to_local)
                                 if environment_type else np.zeros((HISTORY,13),dtype=np.float32)),
            environment_present=np.full(HISTORY,bool(environment_type)),
            environment_point_mask=env_asset>=0,
            environment_points=self._points[env_asset].copy() if env_asset>=0 else np.zeros((POINTS,3),dtype=np.float32),
            environment_type=environment_type,
            environment_half_size_m=np.asarray(ep["environment_half_size_m"],dtype=np.float32),
            environment_physics=np.asarray(physics,dtype=np.float32),
            environment_dynamic=ep["environment_dynamic"],
            gravity=_rotate(np.asarray(ep["gravity"]),to_local).astype(np.float32),
            target=np.column_stack([_rotate(future[:,:3]-origin,to_local),
                                    (to_local*_rotation(future[:,3:7])).as_rotvec(),
                                    _rotate(future[:,7:]-now[7:],to_local)]).astype(np.float32),
            episode_id=ep["episode_id"], anchor_frame=local_frame,
            anchor_time_s=ep["start_time_s"]+local_frame*DT, anchor_pose_world=now[:7].copy(),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.cwd())
    parser.add_argument("--out",type=Path)
    parser.add_argument("--episode",action="append",default=[],help="Pack only this episode; repeat for a pilot.")
    args = parser.parse_args()
    output = args.out or args.root/OUTPUT
    print(json.dumps(pack(args.root,output,args.episode),indent=2))


if __name__ == "__main__":
    main()
