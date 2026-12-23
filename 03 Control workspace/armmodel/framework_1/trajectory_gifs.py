"""Render archived MuJoCo states. Run from the project root with python -m framework_1.trajectory_gifs."""
import csv,json,math,random
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from PIL import Image,ImageDraw,ImageFont
from framework_1.oracle import ROOT
OUT=ROOT/'framework_1/trajectory_gifs'
titles=['自由飞行','环境碰撞','单爪追抓','单爪与环境','双爪接力','接力与环境','单爪持续夹持','双爪协同夹持','协同夹持与环境','双爪差动']
tags=dict(floor='地面',wall='墙面',fixed_block='固定物块',free_block='自由物块',before_first='首次夹取前',between='接力之间',after_second='二次释放后',collision_then_grasp='先碰撞后夹取',release_then_collision='先释放后碰撞',motion_lag='运动延迟',position_offset='位置偏差',orientation_offset='姿态偏差',combined_offset='组合偏差')
W,H=560,352
font=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',16)
small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',14)
def select():
    rows=list(csv.DictReader(open(ROOT/'datasets/catalog/episodes.csv',encoding='utf-8-sig')))
    rng=random.Random(134)
    families=list(dict.fromkeys(r['family'] for r in rows))
    assets={f:sorted(set(r['asset_id'] for r in rows if r['family']==f)) for f in families}
    for a in assets.values():rng.shuffle(a)
    for i,b in enumerate(dict.fromkeys(r['batch_id'] for r in rows)):
        for j in range(5):
            f=families[(i*5+j)%6]
            a=assets[f].pop() if assets[f] else f+'-001'
            pool=[r for r in rows if r['batch_id']==b and r['asset_id']==a]
            for key,choices in [('environment_kind',['floor','wall','fixed_block','free_block']),('event_order',['before_first','between','after_second'] if i==5 else ['collision_then_grasp','release_then_collision']),('differential_case',['position_offset','orientation_offset','motion_lag','combined_offset'])]:
                if pool[0][key]:
                    pool=[r for r in pool if r[key]==choices[j%len(choices)]]
            yield i,rng.choice(pool)
        if b=='two_gripper_environment_v1':
            yield i,next(r for r in rows if r['episode_id']=='cylinder-004-relay-after_second-free_block-01')

def render(r,out):
    with np.load(ROOT/r['file']) as d:
        root=ET.fromstring(d['scene_xml'].item()) if 'scene_xml' in d else ET.parse(ROOT/r['model_mjcf']).getroot()
        time,q,v,p=[d[k] for k in ('time','qpos','qvel','block_pose')]
    files={Path(r[k]).name:ROOT/r[k] for k in ('model_obj','environment_mesh') if r[k]}
    assets={e.get('file'):files[Path(e.get('file')).name].read_bytes() for e in root.iter('mesh') if e.get('file')}
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'),assets=assets)
    m.vis.global_.offwidth=W
    m.vis.global_.offheight=H
    m.vis.map.znear=.001
    m.vis.headlight.ambient[:]=.45
    m.vis.headlight.diffuse[:]=.65
    for k in range(m.ngeom):
        name=m.body(m.geom_bodyid[k]).name
        if m.geom_rgba[k,3]<.1:continue
        if name.startswith('g2_'):m.geom_rgba[k,:3]=[.09,.78,.64]
        elif name in ['gripper','left_finger','right_finger']:m.geom_rgba[k,:3]=[.21,.6,1]
        elif name in ['target','block']:m.geom_rgba[k,:3]=[1,.53,.13]
        else:m.geom_rgba[k,:3]=[.52,.57,.68]
    data=mj.MjData(m)
    cam=mj.MjvCamera()
    cam.azimuth=32
    cam.elevation=-22
    if r['environment_kind']=='wall':
        env=m.body('environment').pos
        delta=env-p[len(p)//2,:3]
        cam.azimuth=np.degrees(np.arctan2(delta[1],delta[0]))+28
    hands=int(r['gripper_count'])
    cam.distance=[.36,.48,.56][hands]
    dur=time[-1]-time[0]
    n=max(48,round(dur*32))
    ids=np.searchsorted(time,np.linspace(time[0],time[-1],n)).clip(0,len(time)-1)
    if r['episode_id']=='cylinder-004-relay-after_second-free_block-01':
        ids=np.arange(0,len(time),round(.005/(time[1]-time[0])))
        n=len(ids)
    step=50
    scale=dur/((n-1)*step/1000)
    path=p[ids][:,[0,2]]*[1,-1]
    path=(path-(path.max(0)+path.min(0))/2)*min(108/max(.001,np.ptp(path[:,0])),65/max(.001,np.ptp(path[:,1])))+[77,70]
    path=list(map(tuple,path))
    frames=[]
    with mj.Renderer(m,height=H,width=W) as renderer:
        for j,idx in enumerate(ids):
            data.qpos[:]=q[idx]
            data.qvel[:]=v[idx]
            mj.mj_forward(m,data)
            cam.lookat[:]=p[idx,:3]+[0,0,.029 if hands else 0]
            renderer.update_scene(data,camera=cam)
            sc=renderer.scene
            sc.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
            for a in range(max(0,j-20),j):
                geom=sc.geoms[sc.ngeom]
                mj.mjv_initGeom(geom,mj.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.eye(3).flatten(),np.array([1,.65,.24,.55],np.float32))
                mj.mjv_connector(geom,mj.mjtGeom.mjGEOM_CAPSULE,.0012,p[ids[a],:3],p[ids[a+1],:3])
                sc.ngeom+=1
            rgb=renderer.render()
            rgb[(rgb==0).all(2)]=[15,23,36]
            im=Image.new('RGB',(W,H+42),'#101928')
            im.paste(Image.fromarray(rgb))
            pen=ImageDraw.Draw(im)
            pen.rounded_rectangle((10,10,143,115),9,fill='#182538',outline='#34445c')
            pen.text((20,15),'X / Z    •    m',font=small,fill='#b5c6dd')
            pen.line(path,fill='#526680',width=2)
            if j:pen.line(path[:j+1],fill='#ffac48',width=2)
            x,y=path[j]
            pen.ellipse((x-3,y-3,x+3,y+3),fill='white')
            pen.rectangle((0,H,W,H+2),fill='#2e4159')
            pen.rectangle((0,H,W*j/(n-1),H+2),fill='#ffa946')
            pen.text((14,H+12),r['asset_id'].upper(),font=font,fill='#ffb862')
            pen.text((W-14,H+14),f'{time[idx]:.3f} / {time[-1]:.3f} s     {scale:.2f}x',anchor='ra',font=small,fill='#dce6f2')
            frames.append(im.quantize(192,method=Image.Quantize.FASTOCTREE))
    frames[0].save(out,save_all=True,append_images=frames[1:],duration=[step]*(n-1)+[500],loop=0,optimize=False)

def main():
    OUT.mkdir(exist_ok=True)
    items=[]
    for i,r in select():
        folder=OUT/(f'{i+1:02}_'+r['batch_id'])
        folder.mkdir(exist_ok=True)
        out=folder/(r['episode_id']+'.gif')
        if not out.exists():render(r,out)
        with Image.open(out) as gif:
            assert gif.n_frames>=40 and gif.info['loop']==0
            gif.seek(gif.n_frames-1)
            gif.load()
        items.append(dict(batch=titles[i],gif=out.relative_to(OUT).as_posix(),**r))
        print(len(items),out.name,flush=True)
    assert len(set(x['asset_id'] for x in items))==47
    (OUT/'manifest.json').write_text(json.dumps(items,indent=2,ensure_ascii=False),encoding='utf8')
    page="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>MuJoCo 轨迹回放</title>
<style>body{background:#0c1421;color:#ecf3fc;font:15px system-ui;margin:4vw auto;width:92%;max-width:1520px}h1{font-size:34px}p,small{color:#adbed4}a{color:inherit;text-decoration:none}nav{display:flex;flex-wrap:wrap;gap:8px}nav a{padding:8px 12px;border:1px solid #394962;border-radius:7px}nav a:hover{color:#ffb862}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,370px),1fr));gap:18px}article{background:#182538;border-radius:12px;overflow:hidden;padding-bottom:14px}img{width:100%}b,small{display:block;margin:9px 14px 0;overflow-wrap:anywhere}h2{margin-top:42px}em{color:#ffb862;font-style:normal}</style>
<h1>MuJoCo 轨迹回放</h1><p>10 批 · 47 个物块 · 51 条仿真轨迹</p><p>跟随视角　<em>橙色为目标与运动轨迹</em>　蓝色为夹爪 1　绿色为夹爪 2　灰色为环境。左上角显示世界坐标 X–Z 投影。底部标注仿真时间和慢放倍率。点击动图可单独打开。</p><nav>"""
    page+=''.join(f'<a href="#b{i}">{title}</a>' for i,title in enumerate(titles))+'</nav>'
    for i,title in enumerate(titles):
        page+=f'<h2 id="b{i}"><em>{i+1:02}</em>　{title}</h2><section>'
        for x in items:
            if x['batch']!=title:continue
            desc=' · '.join(tags[x[k]] for k in ['environment_kind','event_order','differential_case'] if x[k])
            page+=f'<article><a href="{x["gif"]}"><img loading="lazy" src="{x["gif"]}"><b>{x["asset_id"]}　{desc}</b><small>{x["episode_id"]}</small></a></article>'
        page+='</section>'
    (OUT/'index.html').write_text(page,encoding='utf8')
if __name__=='__main__':main()
