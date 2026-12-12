#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""会话指令注入审计 — DSH workspace-instruction baseline 的**体积 / 变体 / 溢出**三判据。

**为什么需要它**（2026-09-15 实测，第十四场）：DSH 的 `dsh-agent-instructions` 按
`maxBytes`（本项目配置 65,536 B）渲染 baseline；当候选文件总量超出预算时，同一会话内的
渲染结果会在多种子集之间**交替**（本场实测 3 种：`README.md` 单独 / 用户级 `AGENTS.md` +
项目 `AGENTS.md` 成对 / 带 `omitted` 的 compact 版），后果：① 每轮多喂 28–57 KB 文本、
② 前缀缓存被反复打断（当日账本 `inputTokens/calls` = **17.7K**，历史基线 1.5–2.1K）。

**判据**（退出码 0=全过 / 1=不过 / 2=数据不足）：

    J1 **变体唯一**：会话内 baseline 的文件集合签名只能有 1 种
    J2 **体积达标**：用户级 `~/.dsh/AGENTS.md` + 项目 `AGENTS.md` 磁盘字节 ≤ 32768
    J3 **无溢出**：注入帧内 `omitted` / compact 提示共 0 次

**口径（勿混）**：
    - **注入帧识别（v3，2026-09-17）**：按**注入消息**取文本 —— 帧内 `"source":{"kind":"agent-instructions"`
      关联的 `"text":"…"` 即注入正文（新渲染 = `<system-reminder>Workspace baseline instructions (…)</system-reminder>`）；
      旧字符串口径（`workspace instruction baseline replaces` 等）仍接受**但必须能解析出候选文件名**；
      v2 只认旧字符串 ⇒ 新渲染下「正文引用这些字符串的工具输出」被误当注入（实测：注入帧 1 / 变体 0 ⇒ J1 假 FAIL）；
    - 候选文件名两路来源：`Instructions from: <path>` 与 `Workspace baseline instructions (<a, b>)`；
    - **J3 计数口径（v3）**：`omitted` / compact 只在**带 `<system-reminder>` 标签且 ≤4000 字符的注入消息**内计数；
      旧会话（无注入消息结构）退回 v2 的「注入标记 ±（200 / 400）字符窗口」；**若本次会话已出现注入消息结构，
      则该退回路径整场禁用** —— 否则「打印本脚本源码 / 讨论这些字符串」的正文帧会被算成溢出
      （本场实测 v2 假阳性 omitted 14 / compact 10，v3 = 0）；
    - 无任何注入帧 ⇒ 退出码 2（数据不足）而非 FAIL；会话中改动被注入文件会打印「重载 N 次」警示（不计入 J1）；
    - 文件名只认候选表里的 `AGENTS.md` / `README.md`（含 `.local` 覆盖），并按是否含路径前缀归一化为
      `user:`（用户级）或 `proj:`（项目级）；
    - J2 量**磁盘字节**（确定性）；帧字节是**近似值**（JSONL 转义会膨胀），只看趋势，不当判据；
    - 内容恒等性由「J1 签名唯一 + J2 磁盘字节 + git 版本」共同保证，不另算 md5。
    - 回归对照（2026-09-17）：`--session b4f327d3` v2 = 3 变体 / v3 = 4 变体（真病理场，v3 更灵敏）；本场 v2 = 2 变体 + 溢出假阳性 / v3 = 1 变体 + 0 溢出。

**解码**：会话档为多帧 zstd（.jsonl.zstd），Python 标准库无 zstd ⇒ 按 magic 28 B5 2F FD 切帧后
交 `node -e` 逐帧解压（Node ≥ 22 的 zlib.zstdDecompressSync）；无 node ⇒ 退出码 2。

**`--usage`（2026-10-11 加 · 上下文闸门）**：报**当前上下文量** = 末次 `assistant/message`.`data.usage`
（优先 `totalTokens`；日志缺该字段时回退 `input + cacheRead + cacheWrite + output` 求和）÷ **声明窗口**
（`request/context`.`data.contextWindow`，实测 1,000,000；日志未声明才退回本文件常量）⇒ 占比。
**≥40% ⇒ 醒目告警 + 退出码 1**（该档语义：0=低于闸门 / 1=超闸门 / 2=数据不足 —— ⛔ 缺日志或解不出
usage 一律 rc=2 并打印原因，**绝不静默返回 0 占比**，硬约束 #93）。
定位口径与默认路径**不同（有意，⛔ 不合流）**：`--usage` 扫**全部布局**，按 `--session` > 本会话
（`DSH_SESSION_ID`，harness 注入）> 最新 mtime 选档，**选用依据打印在首行** —— 子会话落在裸
`<uuid>/` 目录（只认 `session-*/` 会报**别的会话**）；并发子代理各写各的日志时「最新 mtime」
也会漂到**兄弟会话**，那等于把别人的 token 当「我的上下文」（静默错答）⇒ 先认本会话、认不到才退回。
**M4（推进中落盘）= 本脚本只承载一句话**：跨 40% ⇒ **先落盘再切会话**（结论写 `docs/memory/`），
⛔ 不建新机制、⛔ 不改 `AGENTS.md`。

用法：
    python docs/analysis/session_inject_audit.py                 # 最新会话，摘要 ≤12 行
    python docs/analysis/session_inject_audit.py --session <id>  # 指定会话
    python docs/analysis/session_inject_audit.py --json          # 机器可读
    python docs/analysis/session_inject_audit.py --usage         # 上下文用量（≥40% 告警）
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

DSH_HOME = Path(os.environ.get("DSH_HOME") or (Path.home() / ".dsh"))
SESSIONS_ROOT = DSH_HOME / "sessions"
USER_AGENTS = DSH_HOME / "AGENTS.md"
PROJECT_AGENTS = Path("AGENTS.md")
MAX_BUDGET_BYTES = 32768
# --usage 分母：日志未声明 contextWindow 时的兜底（实测日志声明值 = 1,000,000 · DeepSeek 官方 CONTEXT LENGTH 1M）
CONTEXT_WINDOW_FALLBACK = 1_000_000
USAGE_GATE_PCT = 40.0  # 闸门：占比 ≥ 此值 ⇒ 醒目告警 + 退出码 1（M4：先落盘再切会话）

_NODE_DECODER = r'''
const fs=require("fs"),z=require("zlib");
const buf=fs.readFileSync(process.argv[1]);
const M=[0x28,0xb5,0x2f,0xfd];
const offs=[];
for(let i=0;i<buf.length-3;i++){if(buf[i]===M[0]&&buf[i+1]===M[1]&&buf[i+2]===M[2]&&buf[i+3]===M[3])offs.push(i);}
const INJ=/workspace instruction baseline replaces|Workspace instruction budget|Workspace instructions were omitted or truncated/;
const STRUCT=/"source":\s*\{\s*"kind":\s*"agent-instructions"/;
const RE_IF=/Instructions from: ([^\\\n"]{1,120})/g;
const RE_PAREN=/Workspace baseline instructions \(([^)]{1,300})\)/g;
const BASE=/^(AGENTS|README|CLAUDE)(\.local)?\.md$/;
function addFiles(t,set){
  let m;
  RE_IF.lastIndex=0;
  while((m=RE_IF.exec(t))!==null){
    const raw=m[1].trim(),b=raw.split("/").pop();
    if(!BASE.test(b))continue;
    set.add((raw.indexOf("/")>=0?"user:":"proj:")+b);
  }
  RE_PAREN.lastIndex=0;
  while((m=RE_PAREN.exec(t))!==null){
    for(const p of m[1].split(",")){
      const raw=p.trim(),b=raw.split("/").pop();
      if(!BASE.test(b))continue;
      set.add((raw.indexOf("/")>=0?"user:":"proj:")+b);
    }
  }
}
const frames=[];
const MSGKEY='"source":{"kind":"agent-instructions"';
let sawMsgAny=false;
function injMsgs(t){
  const out=[];
  let idx=0;
  while(true){
    const at=t.indexOf(MSGKEY,idx);
    if(at<0)break;
    idx=at+MSGKEY.length;
    const pre=t.slice(Math.max(0,at-65536),at);
    const tp=pre.lastIndexOf('"text":"');
    const txt=tp>=0?pre.slice(tp+8):'';
    out.push({txt:txt,tag:txt.startsWith('<system-reminder>'),len:txt.length});
  }
  return out;
}
for(let k=0;k<offs.length;k++){
  const s=buf.subarray(offs[k],(k+1<offs.length)?offs[k+1]:buf.length);
  let t=null;try{t=z.zstdDecompressSync(s).toString("utf8");}catch(e){continue;}
  const msgs=injMsgs(t);
  const sawMsg=msgs.length>0;
  if(sawMsg)sawMsgAny=true;
  const files=new Set();
  let reloads=0,omitted=0,compact=0;
  for(const m of msgs){
    addFiles(m.txt,files);
    if(!m.tag)continue;
    reloads+=(m.txt.match(/Updated instructions from: /g)||[]).length;
    if(m.len>4000)continue;
    omitted+=(m.txt.match(/omitted /g)||[]).length;
    compact+=(m.txt.match(/Workspace instructions were omitted or truncated/g)||[]).length;
  }
  if(!sawMsg)addFiles(t,files);
  const injected=sawMsg||(INJ.test(t)&&files.size>0);
  const trusted=injected&&files.size>0;
  if(trusted&&!sawMsg&&!sawMsgAny){
    let counted=false,m3;
    const SR=/<system-reminder>[\s\S]{0,4000}?<\/system-reminder>/g;
    while((m3=SR.exec(t))!==null){
      const blk=m3[0];
      if(!STRUCT.test(blk)&&!INJ.test(blk))continue;
      counted=true;
      omitted+=(blk.match(/omitted /g)||[]).length;
      compact+=(blk.match(/Workspace instructions were omitted or truncated/g)||[]).length;
    }
    if(!counted){
      const marker=STRUCT.test(t)?STRUCT:INJ;
      const spans=[];const re2=new RegExp(marker.source,"g");let m2;
      while((m2=re2.exec(t))!==null)spans.push([Math.max(0,m2.index-200),m2.index+400]);
      spans.sort((a,b)=>a[0]-b[0]);
      const segs=[];let cur=null;
      for(const sp of spans){
        if(cur&&sp[0]<=cur[1]){cur[1]=Math.max(cur[1],sp[1]);}
        else{if(cur)segs.push(cur);cur=[sp[0],sp[1]];}
      }
      if(cur)segs.push(cur);
      for(const sg of segs){
        const seg=t.slice(sg[0],sg[1]);
        omitted+=(seg.match(/omitted /g)||[]).length;
        compact+=(seg.match(/Workspace instructions were omitted or truncated/g)||[]).length;
      }
    }
  }
  frames.push({bytes:t.length,injected:injected,files:[...files].sort(),
    omitted:omitted,compact:compact,
    reloads:reloads,
    bases:injected?(t.match(/workspace instruction baseline replaces/g)||[]).length:0});
}
process.stdout.write(JSON.stringify({frames:frames}));
'''

# --usage 专用解码器：只回「末次 usage + 声明窗口」的结构化数值，⛔ 不回任何日志正文。
# ⚠️ argv：`node -e <script> <path>` ⇒ 路径在 process.argv[1]（与 `node <script> <path>` 的 argv[2] 不同）。
_NODE_USAGE_DECODER = r'''
const fs=require("fs"),z=require("zlib");
const buf=fs.readFileSync(process.argv[1]);
const M=[0x28,0xb5,0x2f,0xfd];
const offs=[];
for(let i=0;i<buf.length-3;i++){if(buf[i]===M[0]&&buf[i+1]===M[1]&&buf[i+2]===M[2]&&buf[i+3]===M[3])offs.push(i);}
let frames=0,badFrames=0,lines=0,badJson=0;
let win=null,model=null,provider=null,count=0,seqMax=-1,best=null;
for(let k=0;k<offs.length;k++){
  const s=buf.subarray(offs[k],(k+1<offs.length)?offs[k+1]:buf.length);
  let t=null;try{t=z.zstdDecompressSync(s).toString("utf8");}catch(e){badFrames++;continue;}
  frames++;
  for(const line of t.split("\n")){
    if(!line.trim())continue;
    lines++;
    let o;try{o=JSON.parse(line);}catch(e){badJson++;continue;}
    const d=(o&&o.data)||{};
    if(typeof d.contextWindow==="number")win=d.contextWindow;
    if(typeof d.model==="string")model=d.model;
    if(d.provider!==undefined&&d.provider!==null)
      provider=(typeof d.provider==="string")?d.provider:(d.provider.name||d.provider.id||null);
    const u=d.usage;
    if(!u)continue;
    count++;
    const hasTotal=(typeof u.totalTokens==="number");
    const sq=(typeof o.seq==="number")?o.seq:-1;
    if(sq>=seqMax){
      seqMax=sq;
      best={seq:sq,type:(o.type||null),total_tokens:hasTotal?u.totalTokens:
          ((u.inputTokens||0)+(u.outputTokens||0)+(u.cacheReadTokens||0)+(u.cacheWriteTokens||0)),
        total_source:hasTotal?"totalTokens":"sum",
        input_tokens:u.inputTokens||0,output_tokens:u.outputTokens||0,
        cache_read_tokens:u.cacheReadTokens||0,cache_write_tokens:u.cacheWriteTokens||0};
    }
  }
}
process.stdout.write(JSON.stringify({frames:frames,bad_frames:badFrames,lines:lines,bad_json:badJson,
  context_window:win,model:model,provider:provider,usage_records:count,last:best}));
'''


def find_session(project_token: str, session_id: str | None = None) -> Path | None:
    """定位会话档：优先显式 id，否则取该项目目录下最新的 session*/session*.jsonl.zstd。"""
    if not SESSIONS_ROOT.is_dir():
        return None
    cands: list[Path] = []
    for proj in SESSIONS_ROOT.iterdir():
        if not proj.is_dir() or project_token not in proj.name:
            continue
        cands.extend(proj.glob("session-*/session*.jsonl.zstd"))
    if not cands:
        return None
    if session_id:
        hit = [p for p in cands if session_id in str(p)]
        return hit[0] if hit else None
    return max(cands, key=lambda p: p.stat().st_mtime)


def find_recent_session(project_token: str, session_id: str | None = None) -> Path | None:
    """`--usage` 专用定位（优先级：`--session` > 本会话 `DSH_SESSION_ID` > 最新 mtime）。

    与 `find_session` 的差别是**有意**保留的：后者只认 `session-*/` 一层；子会话落在裸 `<uuid>/`
    目录 ⇒ 若沿用它会报**别的会话**的上下文，而痛点恰是「我当前会话还剩多少」。
    并发子代理各自写日志时「最新 mtime」会漂到**兄弟会话** ⇒ 故加一层 `DSH_SESSION_ID` 优先
    （该变量由 harness 注入；用户手工终端里通常没有 ⇒ 认不到就退回最新 mtime）。
    """
    if not SESSIONS_ROOT.is_dir():
        return None
    cands: list[Path] = []
    for proj in SESSIONS_ROOT.iterdir():
        if not proj.is_dir() or project_token not in proj.name:
            continue
        cands.extend(proj.glob("*/session*.jsonl.zstd"))
    if not cands:
        return None
    if session_id:
        hit = [p for p in cands if session_id in str(p)]
        return hit[0] if hit else None
    own = os.environ.get("DSH_SESSION_ID")
    if own:
        hit = [p for p in cands if own in str(p)]
        if hit:
            return max(hit, key=lambda p: p.stat().st_mtime)
    return max(cands, key=lambda p: p.stat().st_mtime)


def decode_frames(path: Path) -> list[dict] | None:
    node = shutil.which("node")
    if not node:
        return None
    proc = subprocess.run([node, "-e", _NODE_DECODER, str(path)],
                          capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        return json.loads(proc.stdout)["frames"]
    except (ValueError, KeyError):
        return None


def decode_usage(path: Path) -> dict | None:
    """解出「末次 usage + 声明窗口」；任何失败返回 None（调用方必须显式报错，⛔ 不得当成 0）。"""
    node = shutil.which("node")
    if not node:
        return None
    proc = subprocess.run([node, "-e", _NODE_USAGE_DECODER, str(path)],
                          capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        return json.loads(proc.stdout)
    except ValueError:
        return None


def _utf8_stdout() -> None:
    """stdout 自保：非 UTF-8 控制台（如管道里 GBK 代码页）下 ⚠️/❌ 会 UnicodeEncodeError，
    那会让「显式报错」自己炸掉 ⇒ 本函数必须在任何告警/报错打印之前调用。"""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def _usage_bail(as_json: bool, sess: Path | None, reason: str) -> int:
    """`--usage` 数据不足 ⇒ 显式可见（rc=2）；⛔ 不打印 0 占比、⛔ 不静默降级（硬约束 #93）。"""
    if as_json:
        print(json.dumps({"status": "insufficient-data", "session": str(sess) if sess else None,
                          "reason": reason, "gate_pct": USAGE_GATE_PCT},
                         ensure_ascii=False, indent=1))
        return 2
    print("❌ 数据不足（--usage）：" + reason)
    print("   会话档 = " + (str(sess) if sess else "(未定位)"))
    print("   ⛔ 不返回 0 占比 —— 保护失效必须显式可见（硬约束 #93）")
    return 2


def run_usage(sess: Path | None, as_json: bool, project: str,
              session_id: str | None = None) -> int:
    """`--usage`：末次 usage / 声明窗口 / 占比（≥闸门 ⇒ 醒目告警 + 退出码 1）。

    退出码取舍：与本脚本 J1/J2/J3 同族（0=好 / 1=坏 / 2=数据不足）⇒ 可直接进 `if` 判据、与既有
    CI/审计脚本口径一致；代价是超闸门时 `A && B` 会短路，需要放行的调用方得显式接 `|| true`。
    """
    _utf8_stdout()
    if sess is None or not sess.is_file():
        miss = f"，或 id 片段 {session_id!r} 未命中" if session_id else ""
        return _usage_bail(as_json, sess,
                           f"未定位到会话档（{SESSIONS_ROOT} 下无匹配 {project!r} 的 session*.jsonl.zstd{miss}）")
    if not shutil.which("node"):
        return _usage_bail(as_json, sess, "PATH 无 node（zstd 解帧需 Node ≥ 22 的 zlib.zstdDecompressSync）")
    info = decode_usage(sess)
    if info is None:
        return _usage_bail(as_json, sess, "解帧失败（node 报错 / 输出非 JSON / 该档非 zstd 多帧）")
    if not info.get("usage_records") or not info.get("last"):
        return _usage_bail(as_json, sess,
                           f"{info.get('frames', 0)} 帧内 0 条 usage 记录（无 assistant/message 用量）")

    last = info["last"]
    cur = last["total_tokens"]
    declared = info.get("context_window")
    if isinstance(declared, int) and declared > 0:
        window, wsrc = declared, "会话日志 request/context 声明"
    else:
        window, wsrc = CONTEXT_WINDOW_FALLBACK, "本文件缺省常量（日志未声明 contextWindow）"
    pct = cur * 100.0 / window
    gate_tokens = window * USAGE_GATE_PCT / 100.0
    over = pct >= USAGE_GATE_PCT
    src_note = "totalTokens" if last.get("total_source") == "totalTokens" else "四字段求和（日志无 totalTokens）"

    own = os.environ.get("DSH_SESSION_ID")
    if session_id:
        sel = "指定 --session"
    elif own and own in str(sess):
        sel = "本会话（DSH_SESSION_ID）"
    else:
        sel = "最新 mtime（环境无 DSH_SESSION_ID）"

    if as_json:
        print(json.dumps({"status": "over-gate" if over else "ok", "session": str(sess),
                          "selected_by": sel,
                          "frames": info.get("frames"), "usage_records": info.get("usage_records"),
                          "model": info.get("model"), "provider": info.get("provider"),
                          "current_tokens": cur, "current_tokens_source": src_note,
                          "context_window": window, "context_window_source": wsrc,
                          "gate_pct": USAGE_GATE_PCT, "gate_tokens": gate_tokens,
                          "ratio_pct": round(pct, 1), "over_gate": over, "last_usage": last},
                         ensure_ascii=False, indent=1))
        return 1 if over else 0

    print(f"会话 {Path(sess).parent.name}（{info.get('frames')} 帧 / usage {info.get('usage_records')} 条"
          f" / 模型 {info.get('model') or '未声明'} · 选用依据：{sel}）")
    print(f"当前 token = {cur:,}（末次 usage seq {last.get('seq')} · {last.get('type')} · {src_note}）")
    print(f"声明窗口 = {window:,}（来源：{wsrc}）")
    if over:
        print(f"占比 = {pct:.1f}% ≥ 闸门 {USAGE_GATE_PCT:.0f}%（= {gate_tokens:,.0f} token）")
        print(f"⚠️⚠️ 超闸门 —— 手抖风险区（已超 {cur - gate_tokens:,.0f} token）")
        print(f"M4：跨 {USAGE_GATE_PCT:.0f}% ⇒ 先落盘（结论写 docs/memory/）再切会话；"
              "⛔ 不要在超闸门会话里继续长任务。")
    else:
        print(f"占比 = {pct:.1f}% < 闸门 {USAGE_GATE_PCT:.0f}%（= {gate_tokens:,.0f} token）")
        print(f"✅ 低于闸门：余量 {gate_tokens - cur:,.0f} token（还可涨 {USAGE_GATE_PCT - pct:.1f} 个百分点）")
    return 1 if over else 0


def main() -> int:
    _utf8_stdout()
    ap = argparse.ArgumentParser(description="DSH 指令注入审计（J1 变体 / J2 体积 / J3 溢出）")
    ap.add_argument("--project", default="SRT", help="会话目录名包含的项目标记（默认 SRT）")
    ap.add_argument("--session", default=None, help="指定会话 id 片段")
    ap.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    ap.add_argument("--usage", action="store_true",
                    help="上下文用量：末次 usage / 声明窗口 / 占比"
                         f"（闸门 ≥{USAGE_GATE_PCT:.0f}%% ⇒ 醒目告警 + 退出码 1；0=低于 / 2=数据不足）；"
                         f"M4：跨 {USAGE_GATE_PCT:.0f}%% ⇒ 先落盘再切会话")
    args = ap.parse_args()

    if args.usage:  # 独立分支：默认路径（J1/J2/J3 三数 + 退出码）不经过这里
        return run_usage(find_recent_session(args.project, args.session), args.json, args.project,
                         args.session)

    proj_bytes = PROJECT_AGENTS.stat().st_size if PROJECT_AGENTS.is_file() else -1
    user_bytes = USER_AGENTS.stat().st_size if USER_AGENTS.is_file() else -1
    total = proj_bytes + user_bytes if min(proj_bytes, user_bytes) >= 0 else -1
    j2_ok = 0 <= total <= MAX_BUDGET_BYTES

    sess = find_session(args.project, args.session)
    frames = decode_frames(sess) if sess else None
    disk = {"project_agents": proj_bytes, "user_agents": user_bytes, "total": total}

    if frames is None:
        if args.json:
            print(json.dumps({"status": "insufficient-data", "session": str(sess) if sess else None,
                              "disk": disk, "j2_bytes_ok": j2_ok}, ensure_ascii=False, indent=1))
        else:
            print("数据不足：无法解码会话档（检查 node 是否在 PATH / 会话目录）")
            print("   会话档 = " + str(sess))
        return 2

    inj = [f for f in frames if f.get("injected")]
    if not inj:
        if args.json:
            print(json.dumps({"status": "insufficient-data", "session": str(sess), "frames": len(frames),
                              "injected_frames": 0, "disk": disk, "j2_bytes_ok": j2_ok},
                             ensure_ascii=False, indent=1))
        else:
            print(f"数据不足：会话档 {len(frames)} 帧内无注入帧（v3 口径见文件头「注入帧识别」）")
            print("   会话档 = " + str(sess))
        return 2
    variants: dict[str, dict] = {}
    omitted = compact = blocks = reloads = 0
    approx_max = 0
    for f in inj:
        omitted += f.get("omitted", 0)
        compact += f.get("compact", 0)
        blocks += f.get("bases", 0)
        reloads += f.get("reloads", 0)
        approx_max = max(approx_max, f.get("bytes", 0))
        if not f.get("files"):
            continue
        key = " + ".join(f["files"])
        v = variants.setdefault(key, {"frames": 0})
        v["frames"] += 1

    j1_ok = len(variants) == 1
    j3_ok = (omitted == 0 and compact == 0)
    ok = j1_ok and j2_ok and j3_ok

    if args.json:
        print(json.dumps({"status": "ok" if ok else "fail", "session": str(sess),
                          "frames": len(frames), "injected_frames": len(inj), "baseline_blocks": blocks,
                          "variants": variants, "omitted": omitted, "compact": compact, "reloads": reloads,
                          "approx_max_frame_bytes": approx_max, "disk": disk,
                          "j1_variant_unique": j1_ok, "j2_bytes_ok": j2_ok, "j3_no_overflow": j3_ok},
                         ensure_ascii=False, indent=1))
        return 0 if ok else 1

    print("会话 " + Path(sess).parent.name + f"（{len(frames)} 帧 / 注入帧 {len(inj)} / baseline 块 {blocks}）")
    print(f"J1 变体数 = {len(variants)}（{'PASS' if j1_ok else 'FAIL'} 要求 1）")
    for k, v in sorted(variants.items(), key=lambda kv: -kv[1]["frames"]):
        print(f"     - {k}  x{v['frames']} 帧")
    if reloads:
        print(f"     ℹ️ 会话中重载 {reloads} 次（改过被注入文件 ⇒ 前缀缓存作废一次；"
              f"2026-09-27 起纪律 = 「发现与事实不符 ⇒ 立即改」，重载属预期行为）")
    print(f"J2 磁盘字节 = {proj_bytes}（项目）+ {user_bytes}（用户）= {total}"
          f"（{'PASS' if j2_ok else 'FAIL'} 要求 ≤{MAX_BUDGET_BYTES}）")
    print(f"J3 溢出 = omitted {omitted} / compact {compact}（{'PASS' if j3_ok else 'FAIL'} 要求 0）")
    print(f"近似最大帧字节 = {approx_max}（仅趋势；JSONL 转义会膨胀）")
    print(("三判据全过" if ok else "判据未过") + f"（{sum(1 for x in (j1_ok, j2_ok, j3_ok) if x)}/3）")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
