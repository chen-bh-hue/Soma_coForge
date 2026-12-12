# -*- coding: utf-8 -*-
"""生成/校验采集切分（train / val / test / L1 封存），写 `<session>/split.json`。

用途：把「按摆位切、两档光照同侧、L1 只跑一次」变成机读文件，供 C16 训练与 C17 评测读。
读者：采集收尾、训练管线、评测。
更新时机：切分规则或封存口径变化时（与 `C18-采集清单.md` 同步）。

    # 自动：每类留 2 个摆位当 val，其余 train
    python3 tools/soma/make_split.py data/soma/2026-12-15-a --val-per-class 2

    # 显式计划（推荐正式采集用）：pair 名 → 切分；L1 单独列出并封存
    python3 tools/soma/make_split.py data/soma/2026-12-15-a --plan split-plan.json

    # split-plan.json：
    # {"train": ["p01", "p02"], "val": ["p11"], "test": ["p12"], "l1": ["L1-p01", ...]}

规则（机读检查，不过就退出非 0）：
  1. 每个 `pair`（同一摆位的开/关两档）只能进一个切分 —— 光照必须同侧；
  2. 显式计划必须**恰好覆盖**所有 pair，不能漏、不能重；
  3. `l1` 里的 pair 会算 SHA256 封存；封存后再改切分必须加 `--force`。
  4. 自动模式：`--l1-prefix`（默认 `L1`）开头的 pair 进 L1；其余每类最后
     `--val-per-class` 个 pair 进 val，剩下 train。

退出码：0 正常；4 参数/文件问题；5 校验失败（缺覆盖/切分冲突）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
import time

SCHEMA = 'srt-split/1'
LIGHT_SUFFIX_RE = re.compile(r'^(.+)-(on|off)$')
SPLITS = ('train', 'val', 'test', 'l1')


def log(msg):
    print('[make_split] ' + msg, flush=True)


def pair_of(entry):
    """摆位名 → pair（去掉 -on/-off）；manifest 有 pair 字段就用它。"""
    if entry.get('pair'):
        return str(entry['pair'])
    m = LIGHT_SUFFIX_RE.match(str(entry.get('id', '')))
    return m.group(1) if m else str(entry.get('id', ''))


def load_manifest(session_dir):
    p = pathlib.Path(session_dir) / 'manifest.json'
    if not p.exists():
        raise FileNotFoundError('缺 %s（先采集再看切分）' % p)
    man = json.loads(p.read_text(encoding='utf-8'))
    if not man.get('placements'):
        raise ValueError('%s 里没有 placements' % p)
    return man


def group_pairs(man):
    """pair → {'placements': [id], 'classes': set, 'lights': set, 'n_frames': int}。"""
    groups = {}
    for e in man['placements']:
        pid = pair_of(e)
        g = groups.setdefault(pid, {'placements': [], 'classes': set(), 'lights': set(),
                                    'n_frames': 0})
        g['placements'].append(e['id'])
        g['classes'].update(c for c in e.get('classes', []) if c)
        g['lights'].update(v.get('light') for v in e.get('views', []) if v.get('light'))
        g['n_frames'] += int(e.get('n_frames', 0))
    return groups


def auto_split(groups, val_per_class, l1_prefix='L1'):
    """`l1_prefix` 开头的 pair 进 L1；其余每类最后 val_per_class 个 pair 留作 val。"""
    assign = {pid: ('l1' if pid.startswith(l1_prefix) else 'train') for pid in groups}
    by_class = {}
    for pid, g in groups.items():
        if assign[pid] == 'l1':
            continue
        for c in g['classes'] or {'_unlabeled'}:
            by_class.setdefault(c, []).append(pid)
    for c, pids in sorted(by_class.items()):
        picked = sorted(pids)[-int(val_per_class):] if val_per_class > 0 else []
        for pid in picked:
            assign[pid] = 'val'
    return assign


def check_plan(plan, groups):
    """显式计划：split → [pair]；返回 assign 与错误列表。"""
    errs = []
    assign = {}
    for split in SPLITS:
        for pid in plan.get(split, []):
            if pid not in groups:
                errs.append('计划里的 pair %r 不在清单中' % pid)
                continue
            if pid in assign:
                errs.append('pair %r 重复出现（%s / %s）' % (pid, assign[pid], split))
                continue
            assign[pid] = split
    missing = sorted(set(groups) - set(assign))
    if missing:
        errs.append('计划没覆盖这些 pair：%s' % missing)
    return assign, errs


def check_lights(groups, assign):
    """同一 pair 的两档光照必须落在同一侧（assign 以 pair 为单位，天然成立）；缺档只告警。"""
    warns = []
    for pid, g in sorted(groups.items()):
        lights = {x for x in g['lights'] if x}
        if len(lights) > 1:                 # 单光照是常态；混档才告警
            warns.append('%s 混了光照档 %s' % (pid, sorted(lights)))
    return warns


def sha256_dir(d):
    """目录内所有文件（跳过 derived/）的 SHA256，按相对路径排序拼接。"""
    h = hashlib.sha256()
    files = sorted(p for p in pathlib.Path(d).rglob('*')
                   if p.is_file() and 'derived' not in p.parts)
    for p in files:
        h.update(str(p.relative_to(d)).replace('\\', '/').encode('utf-8'))
        h.update(p.read_bytes())
    return h.hexdigest()


def seal(session_dir, groups, assign):
    """L1 封存：逐 pair 算哈希。返回 {pair: sha256}。"""
    out = {}
    for pid, split in sorted(assign.items()):
        if split != 'l1':
            continue
        for name in groups[pid]['placements']:
            out[name] = sha256_dir(pathlib.Path(session_dir) / name)
    return out


def summary(groups, assign):
    per_class = {}
    for pid, split in assign.items():
        for c in groups[pid]['classes'] or ['_unlabeled']:
            d = per_class.setdefault(c, {s: 0 for s in SPLITS})
            d[split] += 1
    counts = {s: 0 for s in SPLITS}
    for pid, split in assign.items():
        counts[split] += 1
    return {'pairs': counts, 'by_class': per_class}


def main(argv=None):
    ap = argparse.ArgumentParser(description='生成/校验采集切分（train/val/test/L1 封存）')
    ap.add_argument('session_dir')
    ap.add_argument('--plan', default=None, help='显式切分 JSON：{"train":[pair],"val":[],"test":[],"l1":[]}')
    ap.add_argument('--val-per-class', type=int, default=2, help='自动模式：每类留几个 pair 作 val')
    ap.add_argument('--l1-prefix', default='L1', help='自动模式：以此开头的 pair 进 L1 并封存')
    ap.add_argument('--force', action='store_true', help='已有封存时也允许改切分')
    args = ap.parse_args(argv)

    session_dir = pathlib.Path(args.session_dir)
    try:
        man = load_manifest(session_dir)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as e:
        log(str(e))
        return 4
    groups = group_pairs(man)

    if args.plan:
        try:
            plan = json.loads(pathlib.Path(args.plan).read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as e:
            log('读不到计划 %s：%s' % (args.plan, e))
            return 4
        assign, errs = check_plan(plan, groups)
        source = 'plan'
    else:
        assign = auto_split(groups, args.val_per_class, args.l1_prefix)
        errs, source = [], 'auto'
    warns = check_lights(groups, assign)
    for w in warns:
        log('⚠ ' + w)
    if errs:
        for e in errs:
            log('✗ ' + e)
        return 5

    out_path = session_dir / 'split.json'
    old = None
    if out_path.exists():
        try:
            old = json.loads(out_path.read_text(encoding='utf-8'))
        except json.JSONDecodeError:
            old = None
    sealed = seal(session_dir, groups, assign)
    if old and old.get('sealed') and old['sealed'].get('sha256'):
        changed = [k for k, v in sealed.items()
                   if k in old['sealed']['sha256'] and old['sealed']['sha256'][k] != v]
        if changed:
            log('⚠ L1 封存哈希变了：%s（封存后数据被改过？只跑一次的意义就没了）' % changed)
    if old and old.get('sealed') and not args.force:
        old_l1 = set(old['sealed'].get('l1_pairs', []))
        new_l1 = {p for p, s in assign.items() if s == 'l1'}
        if old_l1 != new_l1:
            log('✗ 已有 L1 封存（%s），改切分要加 --force' % sorted(old_l1))
            return 5

    doc = {'schema': SCHEMA, 'session': man.get('session') or session_dir.name,
           'created': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'source': source,
           'val_per_class': args.val_per_class,
           'splits': {s: sorted(p for p, v in assign.items() if v == s) for s in SPLITS},
           'pairs': {p: assign[p] for p in sorted(assign)},
           'placements': {name: assign[pid] for pid, g in groups.items()
                          for name in g['placements']},
           'checks': {'coverage': True, 'lights_same_side': True,
                      'summary': summary(groups, assign)},
           'sealed': {'l1_pairs': sorted(p for p, v in assign.items() if v == 'l1'),
                      'sha256': sealed}}
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding='utf-8')
    s = doc['checks']['summary']['pairs']
    log('切分写入 %s：train %d / val %d / test %d / l1 %d 个 pair（%s）'
        % (out_path, s['train'], s['val'], s['test'], s['l1'], source))
    if sealed:
        log('L1 封存 %d 个摆位（SHA256 已写）' % len(sealed))
    return 0


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    sys.exit(main(sys.argv[1:]))
