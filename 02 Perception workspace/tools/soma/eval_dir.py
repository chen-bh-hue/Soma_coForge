# -*- coding: utf-8 -*-
"""对已采集的一批帧跑分类器并统计准确率：`python tools/soma/eval_dir.py <帧目录> [台账]`

用途：明天/以后改判定逻辑后的**离线回归**，不用进实验室。

    python3 tools/soma/eval_dir.py data/soma/2026-11-20-raw data/soma/2026-11-20-manifest.json

约定：每个子目录是一帧采集（含 d0.png..d2.png，16UC1 毫米）；台账是旧采集脚本
capture v1（2026-12-11 已删，git `09da370` 可查）写的 manifest.json（seq → class）。
判定用 3 帧中位，与车端运行时一致。
"""

import json
import pathlib
import sys

import cv2
import numpy as np

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))

import classify  # noqa: E402

K = (475.484, 319.592, 475.484, 199.504)   # 2 号机械臂车 depth camera_info


def load_frames(d):
    fs = sorted(pathlib.Path(d).glob('d*.png'))
    if not fs:
        return None
    arrs = [cv2.imread(str(f), cv2.IMREAD_UNCHANGED) for f in fs]
    return np.median(np.stack(arrs, 0), 0).astype(np.uint16)


def main(argv):
    root = pathlib.Path(argv[0] if argv else 'data/soma/2026-11-20-raw')
    man_path = pathlib.Path(argv[1] if len(argv) > 1 else 'data/soma/2026-11-20-manifest.json')
    man = {}
    if man_path.exists():
        for x in json.loads(man_path.read_text(encoding='utf-8')):
            man[x['seq']] = (x.get('class') or [])

    rows = []
    for d in sorted(root.glob('s*')):
        seq = int(d.name[1:])
        depth = load_frames(d)
        if depth is None:
            continue
        r = classify.identify(depth, K)
        want = man.get(seq, [])
        got = r.get('class', [])
        rows.append((seq, want, got, r))

    n = len(rows)
    labeled = [x for x in rows if x[1]]
    correct = [x for x in labeled if x[2] == x[1]]
    rejected = [x for x in rows if not x[2]]
    wrong = [x for x in labeled if x[2] and x[2] != x[1]]

    print('%-5s %-6s %-8s %-6s %s' % ('seq', '真值', '判定', 'IoU', '备注'))
    for seq, want, got, r in rows:
        tag = ''
        if not want:
            tag = '（负样本 / 未标注）'
        elif got == want:
            tag = 'OK'
        elif not got:
            tag = '拒绝'
        else:
            tag = '错判'
        print('%-5d %-6s %-8s %-6s %s' % (
            seq, '/'.join(want) or '-', '/'.join(got) or '拒绝',
            r.get('iou', '-'), tag))

    print()
    print('总帧 %d | 有标注 %d | 正确 %d | 拒绝 %d | 错判 %d' % (
        n, len(labeled), len(correct), len(rejected), len(wrong)))
    if labeled:
        print('有标注帧的准确率 = %d/%d = %.1f%%' % (
            len(correct), len(labeled), 100.0 * len(correct) / len(labeled)))
    if rejected:
        print('拒绝的帧: %s' % [x[0] for x in rejected])
    if wrong:
        print('错判的帧: %s' % [(x[0], x[1], x[2]) for x in wrong])
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
