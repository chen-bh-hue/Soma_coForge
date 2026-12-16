from pathlib import Path
import subprocess,fitz
from PIL import Image
p=Path(__file__).resolve().parent
pdf=Path('output/pdf/vision_dynamics.pdf').resolve()
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>腕相机局部观测下的刚体动力学世界模型</title>
<style>
@page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;font:10.6pt/1.68 "Microsoft YaHei";color:#203547;print-color-adjust:exact;-webkit-print-color-adjust:exact}
section{width:210mm;height:296.7mm;padding:13mm 17mm;position:relative;break-after:page}
section:last-of-type{break-after:auto}
header,footer{font:bold 9pt Arial,"Microsoft YaHei";color:#11766e;letter-spacing:1px;border-bottom:1.6pt solid;padding-bottom:9px}
footer{position:absolute;bottom:11mm;left:17mm;right:17mm;color:#546879;border:0;border-top:1px solid #c5d7d8;padding-top:9px}
span{float:right}
h1{font-size:20pt;line-height:1.32;margin:6mm 0 4mm;color:#10324a}
h2{font-size:13pt;margin:5mm 0 2mm;color:#086e68}
p{margin:2.6mm 0;text-align:justify}
table{width:100%;border-collapse:collapse;font-size:9.6pt;line-height:1.55}
th,td{padding:6px 9px;border-bottom:1px solid #dae5ea;text-align:left}
th{background:#163a50;color:white}tr:nth-child(even){background:#f1f6f8}
td:first-child{white-space:nowrap;font-weight:bold}
blockquote{background:#e6f5f1;margin:4mm 0;padding:2mm 4mm;border-left:3pt solid #139681}
blockquote p{margin:0}strong{color:#103d54}
math{font-family:"Cambria Math";font-size:1.08em}math[display=block]{margin:3mm auto;color:#094e5c}
ol,ul{padding-left:1.5em;margin:2mm 0}li{margin-bottom:2mm}ul{font-size:9.4pt}a{color:#066e76}
</style>"""
for i,b in enumerate((p/'body.html').read_text(encoding='utf8').split('<hr />'),1):
 if i==4:
  import re
  b=re.sub(r'<pre class="mermaid">.*?</pre>',"""<div style="display:grid;grid-template-columns:2fr 1fr 2fr 1fr 2fr;text-align:center;align-items:center;gap:6px;padding:10px 20px;color:#086e68;font-weight:bold;background:#f1f6f8"><div>夹爪 A 双指<br>夹爪 B 双指</div><div>↘<br>↗</div><div style="background:#116b70;color:white;padding:10px">目标刚体</div><div>↗ ↙<br>↘ ↖</div><div>环境表面<br>运动邻体</div></div>""",b,flags=re.S)
 html+=f'<section><header>SOMA &nbsp; / &nbsp; ROBOTICS<span>动力学世界模型　·　技术方案</span></header><main>{b}</main><footer>ARM MODEL　 /　 2026.12.16<span>0{i}　/　07</span></footer></section>'
html+="""
<script>for(let m of document.querySelectorAll('main')){let z=100;while(m.getBoundingClientRect().bottom>m.parentNode.getBoundingClientRect().top+1015&&z>70)m.style.zoom=(--z)+'%'}</script></html>"""
f=p/'view.html'
f.write_text(html,encoding='utf8')
subprocess.run([r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe','--headless=new','--disable-gpu','--no-first-run','--user-data-dir='+str(p/'edge'),'--no-pdf-header-footer','--print-to-pdf='+str(pdf),f.as_uri()],check=True)
import time;time.sleep(2)
d=fitz.open(pdf)
print(len(d),[len(page.get_text()) for page in d], len(d[-1].get_links()))
subprocess.run(['pdftoppm','-scale-to','800','-png',str(pdf),str(p/'page')],check=True)
out=Image.new('RGB',(4*287,2*405),'#ddd')
for i in range(7):
 im=Image.open(p/f'page-{i+1}.png')
 im.thumbnail((283,400))
 out.paste(im,(i%4*287,i//4*405))
out.save(p/'check.png')

