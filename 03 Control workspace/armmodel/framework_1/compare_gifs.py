"""Test-only rolling forecasts. Run python -m framework_1.compare_gifs."""
import csv,json,random
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation as R
import cv2
import mujoco as mj
import torch
from PIL import Image,ImageDraw
from framework_1.trajectory_gifs import titles,tags,font,small,ROOT
from framework_1.train import collate
from framework_1.model import SourceModel
from framework_1.data import SourceDataset
OUT=ROOT/'framework_1/prediction_gifs'
W,H=560,336
cyan='#43efef'
gold='#ffad45'

def select():
    rows=[r for r in csv.DictReader(open(ROOT/'datasets/catalog/episodes.csv',encoding='utf-8-sig')) if r['split']=='test']
    rng=random.Random(25)
    for i,b in enumerate(dict.fromkeys(r['batch_id'] for r in rows)):
        for j,a in enumerate(dict.fromkeys(r['asset_id'] for r in rows)):
            pool=[r for r in rows if r['batch_id']==b and r['asset_id']==a]
            for key,choices in [('environment_kind',['floor','wall','fixed_block','free_block']),('event_order',['before_first','between','after_second'] if i==5 else ['collision_then_grasp','release_then_collision']),('differential_case',['position_offset','orientation_offset','motion_lag','combined_offset'])]:
                if pool[0][key]:pool=[r for r in pool if r[key]==choices[(j+i)%len(choices)]]
            yield i,rng.choice(pool)

def world(anchor,delta):
    rot=R.from_quat(anchor[:,3:],scalar_first=True)
    return np.c_[anchor[:,:3]+rot.apply(delta[:,:3]),(rot*R.from_rotvec(delta[:,3:6])).as_quat(scalar_first=True)]

def errors(x,y):
    return np.linalg.norm(x[:,:3]-y[:,:3],axis=1)*1000,np.degrees((R.from_quat(x[:,3:],scalar_first=True).inv()*R.from_quat(y[:,3:],scalar_first=True)).magnitude())

@torch.no_grad()
def predict(ds,ep,model,device):
    anchors=[]; preds=[]; labels=[]
    for start in range(0,ep['window_count'],96):
        samples=[ds[ep['window_start']+k] for k in range(start,min(start+96,ep['window_count']))]
        assert all(s['episode_id']==ep['episode_id'] for s in samples)
        anchors.extend(s['anchor_pose_world'] for s in samples)
        batch=collate(samples)
        labels.extend(batch.pop('target')[:,-1,:6].numpy())
        batch.pop('source_impulse')
        preds.extend(model({k:v.to(device) for k,v in batch.items()})[0][:,-1,:6].cpu().numpy())
    return world(np.array(anchors),np.array(preds)),world(np.array(anchors),np.array(labels))

def render(r,out,pred,truth,recursive=False,detail=None):
    with np.load(ROOT/r['file']) as d:
        root=ET.fromstring(d['scene_xml'].item()) if 'scene_xml' in d else ET.parse(ROOT/r['model_mjcf']).getroot()
        time,q,v,p=[d[k] for k in ('time','qpos','qvel','block_pose')]
    offset=0 if recursive else 25
    ids=np.rint((np.arange(len(pred))+offset)*.005/(time[1]-time[0])).astype(int)
    assert ids[-1]==len(time)-1 and np.allclose(time[ids]-time[0],(np.arange(len(ids))+offset)*.005)
    a,b=errors(truth,p[ids])
    assert max(a)<.002 and max(b)<.001,(max(a),max(b))
    err,angle=errors(pred,p[ids])
    assert np.isfinite(err+angle).all()
    if not recursive:np.savez_compressed(out.with_suffix('.npz'),time=time[ids],anchor_time=time[ids]-.025,truth=p[ids],prediction=pred,mm=err,deg=angle)
    files={Path(r[k]).name:ROOT/r[k] for k in ('model_obj','environment_mesh') if r[k]}
    assets={e.get('file'):files[Path(e.get('file')).name].read_bytes() for e in root.iter('mesh') if e.get('file')}
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'),assets=assets)
    m.vis.global_.offwidth=W
    m.vis.global_.offheight=H
    m.vis.map.znear=.001
    if recursive:m.vis.map.zfar=max(m.vis.map.zfar,250/m.stat.extent)
    m.vis.headlight.ambient[:]=.5
    m.vis.headlight.diffuse[:]=.64
    target=m.body('target' if 'environment_collision' in r['batch_id'] else 'block').id
    adr=m.jnt_qposadr[m.body_jntadr[target]]
    for k in range(m.ngeom):
        block=m.geom_bodyid[k]==target
        m.geom_group[k]=5 if block else 0
        if m.geom_rgba[k,3]>.1:
            m.geom_rgba[k,:3]=[1,.48,.07] if block else ([.42,.48,.59] if m.body(m.geom_bodyid[k]).name in ('environment','world') else [.66,.74,.85])
    full=mj.MjvOption()
    full.geomgroup[5]=1
    opt=mj.MjvOption()
    opt.geomgroup[:]=0
    opt.geomgroup[5]=1
    opt.sitegroup[:]=0
    data=mj.MjData(m)
    cam=mj.MjvCamera()
    cam.azimuth=32
    cam.elevation=-21
    if r['environment_kind']=='wall':
        delta=m.body('environment').pos-p[len(p)//2,:3]
        cam.azimuth=np.degrees(np.arctan2(delta[1],delta[0]))+30
    hands=int(r['gripper_count'])
    cam.distance=[.32,.42,.5][hands]
    n=len(ids)
    show=np.unique(np.r_[np.linspace(0,n-1,min(n,max(45,round(n*.17)))).round().astype(int),err.argmax()])
    if recursive:show=np.unique(np.r_[show,0,5,10,15,19,20,21,24,29,39])
    if detail:show=np.arange(n)
    paths=np.stack([p[ids][:,[0,2]],pred[:,[0,2]]])*[1,-1]
    paths=(paths-(paths.max((0,1))+paths.min((0,1)))/2)*min(112/max(.001,np.ptp(paths[:,:,0])),75/max(.001,np.ptp(paths[:,:,1])))+[77,72]
    curve=list(zip(np.linspace(14,W-14,n),H+91-err*29/max(err.max(),.01)))
    frames=[]
    with mj.Renderer(m,height=H,width=W) as renderer:
        for j in show:
            idx=ids[j]
            data.qpos[:]=q[idx];data.qvel[:]=v[idx]
            mj.mj_forward(m,data)
            assert np.linalg.norm(data.xpos[target]-p[idx,:3])<1e-5
            cam.lookat[:]=(p[idx,:3]+pred[j,:3])/2+[0,0,.024 if hands else 0]
            cam.distance=max([.32,.42,.5][hands],.23+err[j]*.0018)
            renderer.update_scene(data,camera=cam,scene_option=full)
            renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
            rgb=renderer.render().copy()
            rgb[(rgb==0).all(2)]=[14,23,37]
            data.qpos[adr:adr+7]=pred[j]
            mj.mj_forward(m,data)
            renderer.update_scene(data,camera=cam,scene_option=opt)
            renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
            mask=(renderer.render()[:,:,0]>10).astype('uint8')
            contours,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
            assert recursive or contours
            cv2.drawContours(rgb,contours,-1,(67,239,239),2,cv2.LINE_AA)
            if recursive and cam.distance>.69:
                eye=renderer.scene.camera[0]
                forward=eye.forward.astype(float)
                up=eye.up.astype(float)
                right=np.cross(forward,up)
                focal=H/(2*np.tan(np.radians(m.vis.global_.fovy)/2))
                for pt,col in [(p[idx,:3],(255,173,69)),(pred[j,:3],(67,239,239))]:
                    rel=pt-cam.lookat
                    uv=np.array([W/2,H/2])+focal*np.array([rel@right,-rel@up])/(cam.distance+rel@forward)
                    center=tuple(np.rint(uv).astype(int))
                    cv2.circle(rgb,center,8,(12,20,34),4,cv2.LINE_AA)
                    cv2.circle(rgb,center,8,col,2,cv2.LINE_AA)
                    cv2.circle(rgb,center,2,col,-1)
            im=Image.new('RGB',(W,H+101),'#142238')
            im.paste(Image.fromarray(rgb),(0,38))
            pen=ImageDraw.Draw(im)
            pen.text((14,10),r['asset_id'].upper(),font=font,fill='white')
            pen.text((213,11),'MuJoCo',font=font,fill=gold)
            pen.text((301,11),('History' if j<20 else 'Residual  AR') if recursive else 'Residual  +25 ms',font=font,fill=cyan)
            pen.text((546,12),f'+{max(0,j-19)*.005:.3f} s' if recursive else f'{time[idx]:.3f} s',anchor='ra',font=small,fill='white')
            pen.rounded_rectangle((10,48,143,155),9,fill='#19283d',outline='#354860')
            pen.text((20,54),'World   X / Z',font=small,fill='#b5c6dd')
            for path,color in zip(paths,[gold,cyan]):
                pts=list(map(tuple,path+[0,38]))
                if not recursive or color==gold:pen.line(pts,fill='#526680',width=1)
                if j:pen.line(pts[:j+1],fill=color,width=3 if color==gold else 1)
                x,y=pts[j];pen.ellipse((x-3,y-3,x+3,y+3),fill=color)
            pen.text((14,H+43),(f'Position  {err[j]/1000:.3f} m' if recursive and err[j]>=1000 else f'Position  {err[j]:.2f} mm'),font=font,fill=cyan)
            pen.text((215,H+44),(f'Peak  {err.max()/1000:.3f} m' if recursive and err.max()>=1000 else f'Peak  {err.max():.2f} mm'),font=small,fill='#b9c9de')
            pen.text((546,H+43),f'Rotation  {angle[j]:.2f}°',font=font,anchor='ra',fill='white')
            pen.line(curve,fill='#68829e',width=2)
            if j:pen.line(curve[:j+1],fill=cyan,width=2)
            x,y=curve[j];pen.ellipse((x-3,y-3,x+3,y+3),fill='white')
            if detail:im=detail(im,renderer,m,data,full,cam,q[idx],time[idx],p[idx])
            frames.append(im.quantize(256,method=Image.Quantize.FASTOCTREE))
    frames[0].save(out,save_all=True,append_images=frames[1:],duration=[50]*(len(show)-1)+[500],loop=0,optimize=False)

def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=SourceModel('residual').to(device).eval()
    ck=torch.load(ROOT/'framework_1/runs/residual/best.pt',map_location=device,weights_only=False)
    model.load_state_dict(ck['model'])
    ds=SourceDataset('test')
    lookup={x['episode_id']:x for x in ds.base.episodes}
    items=[]
    for i,r in select():
        folder=OUT/(f'{i+1:02}_'+r['batch_id'])
        folder.mkdir(exist_ok=True)
        out=folder/(r['episode_id']+'.gif')
        if not out.exists() or out.stat().st_mtime < Path(__file__).stat().st_mtime:
            render(r,out,*predict(ds,lookup[r['episode_id']],model,device))
        with np.load(out.with_suffix('.npz')) as x:
            items.append(dict(**r,gif=out.relative_to(OUT).as_posix(),batch=titles[i],windows=len(x['mm']),mean_mm=float(x['mm'].mean()),peak_mm=float(x['mm'].max()),mean_deg=float(x['deg'].mean())))
        print(len(items),out.name,flush=True)
    (OUT/'manifest.json').write_text(json.dumps(items,indent=2,ensure_ascii=False),encoding='utf8')

if __name__=='__main__':main()


