"""One-step recursive test forecasts from frames 0..19. No target labels in the predictor."""
import json
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
from framework_1.compare_gifs import ROOT,OUT as PREVIOUS,errors
from framework_1.model import SourceModel
from mujoco_simu.learning_dataset import _pose_history,_rotate,_relative_quaternion
OUT=ROOT/'framework_1/rollout_gifs'
BASE=ROOT/'datasets/training_windows_v1'

def inputs(state,g,e,ep):
    origin=state[-1,:3]
    inv=R.from_quat(state[-1,3:7],scalar_first=True).inv()
    fingers=np.zeros((20,2,24),np.float32)
    count=ep['gripper_count']
    if count:
        raw=g[:,:count]
        fingers[:,:count,:6]=_rotate(raw[...,:6].reshape(20,count,2,3)-origin,inv).reshape(20,count,6)
        fingers[:,:count,6:10]=_relative_quaternion(raw[...,6:10],inv)
        fingers[:,:count,10:12]=raw[...,10:12]
        fingers[:,:count,12:]=_rotate(raw[...,12:],inv)
    return dict(object_history=_pose_history(state,origin,inv),gripper_history=fingers,
                environment_history=_pose_history(e,origin,inv) if ep['environment_type'] else np.zeros((20,13),np.float32),
                gravity=inv.apply(ep['gravity']).astype('f'))

def advance(s,delta):
    rot=R.from_quat(s[3:7],scalar_first=True)
    return np.r_[s[:3]+rot.apply(delta[:3]),(rot*R.from_rotvec(delta[3:6])).as_quat(scalar_first=True),
                 s[7:]+rot.apply(delta[6:].reshape(-1,3)).ravel()]

@torch.no_grad()
def main(rows=None,output=OUT):
    torch.set_num_threads(2)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=SourceModel('residual').to(device).eval()
    ck=torch.load(ROOT/'framework_1/runs/residual/best.pt',map_location=device,weights_only=False)
    model.load_state_dict(ck['model'])
    if rows is None:rows=json.loads((PREVIOUS/'manifest.json').read_text('utf8'))
    eps={x['episode_id']:x for x in json.loads((BASE/'training_index.json').read_text())['splits']['test']['episodes']}
    points=np.load(BASE/'asset_points.npy',mmap_mode='r')
    props=np.load(ROOT/'framework_1/labels/test_properties.npy',mmap_mode='r')
    obj,g,e=[np.load(BASE/'test'/(key+'.npy'),mmap_mode='r') for key in ('object','grippers','environment')]
    scenes=[]
    for row in rows:
        ep=eps[row['episode_id']]
        start=ep['frame_start']
        n=ep['frame_count']
        state=np.full((n,19),np.nan)
        state[:20]=obj[start:start+20]
        prop=props[start]
        axes=R.from_quat(prop[4:8],scalar_first=True).as_matrix()
        env=ep['environment_asset_index']
        static=dict(mass=prop[:1],inertia=((axes*prop[1:4])@axes.T).astype('f'),
            object_points=points[ep['asset_index'],::8],environment_point_mask=env>=0,
            environment_points=points[env,::8] if env>=0 else np.zeros_like(points[0,::8]),
            gripper_present=np.tile(np.arange(2)<ep['gripper_count'],(20,1)),
            environment_present=np.full(20,bool(ep['environment_type'])))
        scenes.append((state,ep,static))
    for t in range(20,max(len(s[0]) for s in scenes)):
        active=[s for s in scenes if t<len(s[0])]
        samples=[]
        for state,ep,static in active:
            end=ep['frame_start']+t
            samples.append(static|inputs(state[t-20:t],g[end-20:end],e[end-20:end],ep))
        batch={k:torch.from_numpy(np.stack([item[k] for item in samples])).to(device) for k in samples[0]}
        delta=model(batch)[0][:,0].cpu().numpy()
        assert np.isfinite(delta).all(),t
        for (state,ep,_),d in zip(active,delta):state[t]=advance(state[t-1],d)
    for row,(state,ep,_) in zip(rows,scenes):
        start=ep['frame_start']
        truth=obj[start:start+len(state)].copy()
        time=np.arange(len(state))*.005+ep['start_time_s']
        mm,deg=errors(state[:, :7],truth[:, :7])
        path=output/row['gif']
        path.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(path.with_suffix('.npz'),time=time,elapsed=time-time[19],truth=truth[:,:7],prediction=state[:,:7],state=state,truth_state=truth,mm=mm,deg=deg)
        row.update(windows=len(mm)-20,mean_mm=float(mm[20:].mean()),peak_mm=float(mm.max()),mean_deg=float(deg[20:].mean()),end_mm=float(mm[-1]),end_deg=float(deg[-1]))
    (output/'manifest.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),'utf8')
    print(len(rows),max(x['peak_mm'] for x in rows),sum(x['windows'] for x in rows))
if __name__=='__main__':main()
