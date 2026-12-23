"""Validate the comparison set and build its offline viewer."""
import json
from PIL import Image
from framework_1.compare_gifs import OUT,titles,tags
import numpy as np

def main():
    items=json.loads((OUT/'manifest.json').read_text('utf8'))
    assert len(items)==60 and all(x['split']=='test' for x in items)
    html="""<!doctype html><html lang="zh"><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>MuJoCo · 预测轨迹对照</title>
<style>body{background:#0d1624;color:#eff5ff;font:15px/1.65 system-ui;margin:3vw auto;width:92%;max-width:1720px}h1{font-size:clamp(24px,3vw,40px);margin:.3em 0}p,small{color:#afc1d7}a{color:inherit;text-decoration:none}nav{display:flex;flex-wrap:wrap;gap:8px}nav a{padding:7px 12px;border:1px solid #394962;border-radius:7px}nav a:hover{color:#ffb862}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,400px),1fr));gap:18px}article{background:#182538;border-radius:12px;overflow:hidden;padding-bottom:14px}img{width:100%;display:block}b,small{display:block;margin:9px 14px 0;overflow-wrap:anywhere}h2{margin-top:42px}em{color:#ffad45;font-style:normal}strong{color:#43efef}h2 a{float:right;font-size:14px;color:#afc1d7}</style>
<body id="top"><strong>RESIDUAL　 /　 TEST SET　 /　 +25 ms</strong>
<h1>MuJoCo 真实轨迹与模型预测</h1>
<p><em>橙色实体 · 仿真真值</em>　<strong>青色轮廓 · 预测位姿</strong>　灰色 · 存档夹爪和环境。轮廓透过遮挡显示，偏差未放大。</p>
<p>10 批 × 6 个留出物块。每次输入 20 帧真实历史，取第 5 步预测与同一时刻真值对齐，从 125 ms 开始显示。<br>左上为世界 X–Z 轨迹，底部为位置误差曲线，各条独立缩放。统计包含全部有效窗口，慢放动图抽帧并保留峰值。点击动图可单独打开。</p><nav>"""
    html+=''.join(f'<a href="#b{i}">{title}</a>' for i,title in enumerate(titles))+'</nav>'
    preview=Image.new('RGB',(6*224,10*175))
    for i,title in enumerate(titles):
        group=[r for r in items if r['batch']==title]
        assert len(set(x['asset_id'] for x in group))==6
        html+=f'<h2 id="b{i}"><a href="#top">返回目录 ↑</a><em>{i+1:02}</em>　{title}</h2><section>'
        for j,r in enumerate(group):
            f=OUT/r['gif']
            with np.load(f.with_suffix('.npz')) as d:
                assert np.allclose(d['time']-d['anchor_time'],.025)
                assert np.isclose(d['mm'].mean(),r['mean_mm'])
            with Image.open(f) as g:
                assert g.n_frames>1 and g.info['loop']==0
                g.seek(g.n_frames//2)
                preview.paste(g.convert('RGB').resize((224,175)),(224*j,175*i))
                g.seek(g.n_frames-1);g.load()
            desc=' · '.join(tags[r[k]] for k in ['environment_kind','event_order','differential_case'] if r[k])
            html+=f"""<article><a href="{r['gif']}"><img width="560" style="aspect-ratio:560/437" loading="lazy" alt="{r['episode_id']}" src="{r['gif']}"><b>{r['asset_id']}　{desc}</b><small>平均 {r['mean_mm']:.2f} mm　峰值 {r['peak_mm']:.2f} mm　平均转角误差 {r['mean_deg']:.2f}°</small><small>{r['episode_id']}</small></a></article>"""
        html+='</section>'
    (OUT/'index.html').write_text(html+'</body></html>',encoding='utf8')
    preview.save(OUT/'preview.png')
    print('windows',sum(x['windows'] for x in items),'GIF MB',sum(f.stat().st_size for f in OUT.glob('*/*.gif'))/1e6)
    print(max(items,key=lambda x:x['peak_mm'])['gif'])
if __name__=='__main__':main()
