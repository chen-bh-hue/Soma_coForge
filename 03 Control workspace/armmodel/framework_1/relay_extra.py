"""Extra test case kept separate from the fixed 60-episode cohort."""
import csv,json
import numpy as np
import mujoco as mj
from PIL import Image,ImageDraw
from framework_1.rollout import OUT,ROOT,main as predict
from framework_1.compare_gifs import render,font,small
ID='cylinder-004-relay-after_second-free_block-01'
folder=OUT/'06_two_gripper_environment_v1'
def main():
    with open(ROOT/'datasets/catalog/episodes.csv',encoding='utf-8-sig') as f:
        row=next(r for r in csv.DictReader(f) if r['episode_id']==ID and r['split']=='test')
    with np.load(ROOT/row['file']) as d:
        t,s,g,pad=[d[k] for k in ('contact_time','contact_source','contact_gripper_id','contact_pad_id')]
        masks=[(s==0)&(g==k) for k in (0,1)]+[s==1]
        for m in masks[:2]:assert set(pad[m])=={0,1}
        intervals=[(float(min(t[m])),float(max(t[m]))) for m in masks]
        (a,b),(c,e),(f,h)=intervals
        assert b<c<e<f
        print(intervals)
    row.update(gif=ID+'.gif',contacts_s=intervals)
    predict([row],folder/'extra')
    out=folder/'extra'/row['gif']
    def detail(im,renderer,m,data,full,cam,q,time,pose):
        data.qpos[:]=q
        mj.mj_forward(m,data)
        cam.lookat[:]=pose[:3]+[0,0,.035 if time<e else 0]
        cam.distance=.405 if time<e else .29
        cam.azimuth=48
        renderer.update_scene(data,camera=cam,scene_option=full)
        renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
        rgb=renderer.render()
        rgb[(rgb==0).all(2)]=[14,23,37]
        size=364
        panel=Image.new('RGB',(im.width+size,im.height),'#192b42')
        panel.paste(im)
        panel.paste(Image.fromarray(rgb[:,98:462]),(560,38))
        pen=ImageDraw.Draw(panel)
        stage=('Approach' if time<a else 'Gripper 1' if time<=b else 'Transfer' if time<c else 'Gripper 2' if time<=e else 'Released' if time<f else 'IMPACT' if time<=h else 'After impact')
        pen.text((576,10),'MuJoCo   /   Close-up',font=font,fill='#ffad45')
        pen.text((910,10),f'{time*1000:.0f} ms',font=font,anchor='ra',fill='white')
        pen.text((576,381),stage,font=font,fill='#ffad45')
        pen.text((910,382),'G1     G2     Collision',anchor='ra',font=small,fill='white')
        pen.line((576,416,909,416),fill='#63748d',width=4)
        for (l,r),color in zip(intervals,['#78b6ff','#52dfbf','#ffa344']):
            pen.line((576+l*333/.88,416,576+r*333/.88,416),fill=color,width=10)
        x=576+333*time/.88
        pen.line((x,406,x,426),fill='white',width=2)
        return panel
    with np.load(out.with_suffix('.npz')) as d:
        render(row,out,d['prediction'],d['truth'],recursive=True,detail=detail)
    with Image.open(out) as gif:
        assert gif.n_frames==177
        gif.seek(104)
        gif.convert('RGB').save(out.with_suffix('.png'))
        gif.seek(176);gif.load()
    index=OUT/'index.html'
    html=index.read_text('utf8')
    start=html.index('<section>',html.index('id="b5"'))+9
    url=out.relative_to(OUT).as_posix()
    if url not in html:
        card=f'<article><a href="{url}"><img loading="lazy" src="{url}"><b>补充案例 · 圆柱二次释放后撞击自由物块</b><small>左侧为递推对比，右侧为真值近景。第二爪末次接触 425.5 ms，碰撞开始 519.5 ms。此例单独展示，不计入原 60 条统计。</small></a></article>'
        index.write_text(html[:start]+card+html[start:],'utf8')
if __name__=='__main__':main()
