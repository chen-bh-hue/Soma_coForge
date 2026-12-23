"""Summarize fixed-origin forecasts by elapsed time and check every animation."""
import json,csv
import numpy as np
from PIL import Image
from framework_1.rollout import OUT,PREVIOUS
from framework_1.compare_gifs import titles,tags
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    rows=json.loads((OUT/'manifest.json').read_text('utf8'))
    assert [r['gif'] for r in rows]==[r['gif'] for r in json.loads((PREVIOUS/'manifest.json').read_text('utf8'))]
    sequences=[]
    for r in rows:
        with np.load((OUT/r['gif']).with_suffix('.npz')) as z:
            assert np.array_equal(z['state'][:20],z['truth_state'][:20])
            assert np.isfinite(z['state']).all() and np.allclose(np.diff(z['time']),.005)
            assert np.allclose(np.linalg.norm(z['state'][:,3:7],axis=1),1,atol=1e-5)
            sequences.append(np.stack([z['mm'][19:],z['deg'][19:]],1))
    summary=[]
    for k in [1,5,10,20,40,60,100,200,400,600]:
        a=np.array([s[k] for s in sequences if len(s)>k])
        summary.append([k*5,len(a),*np.median(a,axis=0),*np.mean(a,axis=0)])
    with (OUT/'horizons.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['elapsed_ms','episodes','median_mm','median_deg','mean_mm','mean_deg']);writer.writerows(summary)
    print(np.round(summary,3),flush=True)
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    labels=['Free flight','Collision','Single catch','Catch + collision','Relay','Relay + collision','Single hold','Dual hold','Hold + collision','Differential']
    for i,name in enumerate(labels):
        group=sequences[i*6:i*6+6]
        n=min(map(len,group))
        for j,ax in enumerate(axes):
            ax.plot(np.arange(1,n)*.005,np.median([s[1:n,j] for s in group],0),label=name,lw=1.7)
            ax.set(xscale='log',yscale='log',xlabel='Time since last observation (s)',ylabel=['Median position error (mm)','Median orientation error (deg)'][j])
            ax.grid(alpha=.18)
    axes[1].legend(loc='center left',bbox_to_anchor=(1,0.5),frameon=False,fontsize=9)
    fig.savefig(OUT/'drift.png',dpi=160)
    fig.savefig(OUT/'drift.pdf')
    html=(PREVIOUS/'index.html').read_text('utf8').split('<body')[0].replace('MuJoCo · 预测轨迹对照','MuJoCo · 长时递推')
    html+='''<body id="top"><strong>RESIDUAL　 /　 TEST SET　 /　 200 Hz</strong><h1>长时递推 · 误差如何累积</h1>
<p><em>橙色实体为 MuJoCo 真值</em>　<strong>青色轮廓为模型预测</strong>　灰色夹爪与环境沿用实测轨迹。镜头自动拉远，圆环标出相距较远时的物块中心。</p>
<p>前 20 帧（0–95 ms）为真实历史，此后每隔 5 ms 回填一步模型预测。右上角从最后一次观测开始计时。左上角为世界 X–Z 投影，底部为位置误差，各图独立缩放。GIF 慢放，统计使用全部递推帧。</p><nav>'''
    html+=''.join(f'<a href="#b{i}">{title}</a>' for i,title in enumerate(titles))+'</nav>'
    html+='<h2>按递推时长统计</h2><p>两轴均为对数刻度。每条曲线取同一批 6 条轨迹的中位数，截到该批最短轨迹结束时刻。</p><img style="max-width:1200px" src="drift.png"><p><a href="horizons.csv">下载分时距统计 CSV</a>　·　<a href="../prediction_gifs/index.html">查看原 25 ms 滚动预测</a></p>'
    for i,title in enumerate(titles):
        group=rows[i*6:i*6+6]
        assert len(set(r['asset_id'] for r in group))==6
        html+=f'<h2 id="b{i}"><a href="#top">返回目录 ↑</a><em>{i+1:02}</em>　{title}</h2><section>'
        if i==5:
            extra=OUT/'06_two_gripper_environment_v1/extra/cylinder-004-relay-after_second-free_block-01.gif'
            if extra.exists():
                link=extra.relative_to(OUT).as_posix()
                html+=f'<article><a href="{link}"><img loading="lazy" src="{link}"><b>补充案例 · 圆柱二次释放后撞击自由物块</b><small>第二爪末次接触 425.5 ms，碰撞开始 519.5 ms。本例不计入原 60 条统计。</small></a></article>'
        for r in group:
            assert r['batch']==title
            with Image.open(OUT/r['gif']) as g:
                assert g.n_frames>10 and g.info['loop']==0
                g.seek(g.n_frames-1);g.load()
            desc=' · '.join(tags[r[k]] for k in ['environment_kind','event_order','differential_case'] if r[k])
            html+=f"""<article><a href="{r['gif']}"><img style="aspect-ratio:560/437" loading="lazy" alt="{r['episode_id']}" src="{r['gif']}"><b>{r['asset_id']}　{desc}</b><small>递推 {r['windows']*.005:.3f} s　末帧 {r['end_mm']/1000:.3f} m　{r['end_deg']:.1f}°</small><small>{r['episode_id']}</small></a></article>"""
        html+='</section>'
    (OUT/'index.html').write_text(html+'</body></html>',encoding='utf8')
if __name__=='__main__':main()
