# -*- coding: utf-8 -*-
"""从 output/cube.json 取第一条方案，写出装配演示 HTML（夹爪样式同沙发完整演示）。"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "output" / "cube.json"
OUT = ROOT / "output" / "cube_demo.html"
TXT = ROOT / "output" / "cube_第一种方案.txt"

TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>立方体第一种方案</title>
<style>
  body { margin: 0; font-family: "Segoe UI", "Microsoft YaHei", sans-serif; background: #f4f1ea; color: #241f1a; }
  main { max-width: 1180px; margin: 0 auto; padding: 20px; }
  .stage { display: flex; gap: 12px; align-items: flex-start; }
  .stage canvas:first-child { flex: 1; min-width: 0; }
  figure { margin: 0; width: 240px; flex: none; }
  figcaption { margin-top: 6px; text-align: center; }
  @media (max-width: 720px) {
    .stage { flex-direction: column; }
    figure { width: 100%; }
  }
  h1 { font-size: 22px; font-weight: 500; margin: 0 0 6px; }
  p { margin: 0 0 12px; }
  canvas { width: 100%; height: auto; background: #fffdf8; border: 1px solid #d9d1c4; }
  .row { display: flex; gap: 8px; align-items: center; margin-top: 12px; flex-wrap: wrap; }
  button { font: inherit; padding: 6px 12px; background: #fff; border: 1px solid #b7ad9f; }
  ol { display: flex; gap: 8px; padding: 0; margin: 12px 0 0; list-style: none; flex-wrap: wrap; }
  li { padding: 4px 8px; background: #fff; border: 1px solid #d9d1c4; }
  li.on { border-color: #241f1a; font-weight: 500; }
</style>
</head>
<body>
<main>
  <h1>立方体第一种方案</h1>
  <p id="status">准备放入</p>
  <div class="stage">
  <canvas id="view" width="960" height="620" aria-label="立方体第一种方案的装配动画"></canvas>
  <figure>
    <canvas id="target" width="280" height="620" aria-label="目标外形"></canvas>
    <figcaption>目标外形</figcaption>
  </figure>
  </div>
  <div class="row">
    <button id="toggle" type="button">暂停</button>
    <button id="replay" type="button">重播</button>
  </div>
  <ol id="order"></ol>
</main>
<script>
const STEPS = __STEPS__;
const COLOR = {A:"#c44b4b", V:"#e09a3e", T:"#c9b24a", P:"#3c9a6a", B:"#3d78c2", Z:"#8b5cb8", L:"#c46a3a"};
const MOVE = 1100;
const HOLD = 700;
const TRAVEL = 2.6;
const canvas = document.getElementById("view");
const ctx = canvas.getContext("2d");
const status = document.getElementById("status");
const order = document.getElementById("order");
STEPS.forEach((step, i) => {
  const li = document.createElement("li");
  li.textContent = (i + 1) + " " + step.part;
  order.appendChild(li);
});

function shade(hex, amount) {
  const n = parseInt(hex.slice(1), 16);
  const ch = (shift) => Math.max(0, Math.min(255, ((n >> shift) & 255) + amount));
  return "rgb(" + ch(16) + "," + ch(8) + "," + ch(0) + ")";
}
function add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function scale(a, k) { return [a[0] * k, a[1] * k, a[2] * k]; }
function cross(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function wristOf(approach) {
  return approach[2] === 0 ? [0, 0, 1] : [1, 0, 0];
}
function iso(x, y, z) {
  return [480 + (x - y) * 64, 300 + (x + y) * 32 - z * 58];
}
function face(pts, fill) {
  ctx.beginPath();
  ctx.moveTo(pts[0][0], pts[0][1]);
  pts.slice(1).forEach((p) => ctx.lineTo(p[0], p[1]));
  ctx.closePath();
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.strokeStyle = "rgba(36,31,26,0.35)";
  ctx.lineWidth = 1;
  ctx.stroke();
}
function paintBlocks(blocks) {
  const faces = [];
  blocks.forEach((item) => {
    if (item.corners) {
      const c = item.corners;
      const p = (i) => iso(c[i][0], c[i][1], c[i][2]);
      const quads = [[0, 2, 6, 4], [1, 5, 7, 3], [0, 4, 5, 1], [2, 3, 7, 6], [0, 1, 3, 2], [4, 5, 7, 6]];
      quads.forEach((quad) => {
        const pts = quad.map((i) => p(i));
        const mid = quad.reduce((sum, i) => add(sum, c[i]), [0, 0, 0]);
        const normal = cross(sub(c[quad[1]], c[quad[0]]), sub(c[quad[2]], c[quad[0]]));
        const light = dot(normal, [1, -1, 2]);
        faces.push({
          pts,
          depth: (mid[0] + mid[1] + mid[2]) / 4,
          color: shade(item.color, light >= 0 ? 26 : -30)
        });
      });
      return;
    }
    const sx = item.sx || 1, sy = item.sy || 1, sz = item.sz || 1;
    const r = (dx, dy, dz) => iso(item.x + dx * sx, item.y + dy * sy, item.z + dz * sz);
    faces.push(
      { pts: [r(0, 1, 0), r(1, 1, 0), r(1, 1, 1), r(0, 1, 1)], depth: item.depth + 0.2, color: shade(item.color, -28) },
      { pts: [r(1, 0, 0), r(1, 1, 0), r(1, 1, 1), r(1, 0, 1)], depth: item.depth + 0.1, color: shade(item.color, -14) },
      { pts: [r(0, 0, 1), r(1, 0, 1), r(1, 1, 1), r(0, 1, 1)], depth: item.depth + 0.3, color: item.marked ? "#fff6d8" : shade(item.color, 28) }
    );
  });
  faces.sort((a, b) => a.depth - b.depth);
  faces.forEach((one) => face(one.pts, one.color));
}
function voxel(x, y, z, color, marked) {
  return { x: x, y: y, z: z, sx: 1, sy: 1, sz: 1, color: color, marked: !!marked, depth: x + y + z };
}
function ground() {
  for (let x = 0; x < 3; x++) {
    for (let y = 0; y < 3; y++) {
      face([iso(x, y, 0), iso(x + 1, y, 0), iso(x + 1, y + 1, 0), iso(x, y + 1, 0)], "#efe8dc");
    }
  }
}
function same(a, b) {
  return a[0] === b[0] && a[1] === b[1] && a[2] === b[2];
}
function motionText(v) {
  if (v[0] === 0 && v[1] === 0 && v[2] === -1) return "从正上方落入（重力）";
  const name = ["x", "y", "z"].find((_, i) => v[i] !== 0);
  return "沿 " + name + (v[name === "x" ? 0 : name === "y" ? 1 : 2] > 0 ? " 增大" : " 减小") + " 放入";
}
function isDrop(step) {
  const m = step.motion;
  return m[0] === 0 && m[1] === 0 && m[2] === -1;
}
function offsetAlong(path, amount) {
  const off = [0, 0, 0];
  let left = amount;
  path.forEach((dir) => {
    const take = Math.min(1, Math.max(0, left));
    off[0] += dir[0] * take;
    off[1] += dir[1] * take;
    off[2] += dir[2] * take;
    left -= 1;
  });
  return off;
}
const ARM = { finger: "#6d737c", wrist: "#3e4650" };
function gripperAt(cell, approach, wrist) {
  const u = approach;
  const w = wrist;
  const v = cross(w, u);
  const center = add(cell, [0.5, 0.5, 0.5]);
  function box(origin, du, dv, dw, color) {
    const corners = [];
    for (let c = 0; c < 2; c++) {
      for (let b = 0; b < 2; b++) {
        for (let a = 0; a < 2; a++) {
          corners.push(add(origin, add(add(scale(u, a * du), scale(v, b * dv)), scale(w, c * dw))));
        }
      }
    }
    const mid = corners.reduce((sum, p) => add(sum, p), [0, 0, 0]);
    return { corners: corners, color: color, depth: (mid[0] + mid[1] + mid[2]) / 8 };
  }
  const fw = 0.58, fh = 0.82, ft = 0.22;
  const fingers = [-1, 1].map((side) => {
    const start = side > 0 ? 0.5 : -0.5 - ft;
    const origin = add(center, add(add(scale(u, start), scale(v, -fw / 2)), scale(w, -fh / 2)));
    return box(origin, ft, fw, fh, ARM.finger);
  });
  const palm = box(
    add(center, add(add(scale(w, 0.42), scale(u, -0.58)), scale(v, -0.24))),
    1.16, 0.48, 1.05, ARM.wrist
  );
  const forearm = box(
    add(center, add(add(scale(w, 1.4), scale(u, -0.18)), scale(v, -0.16))),
    0.36, 0.32, 1.2, ARM.wrist
  );
  return fingers.concat([palm, forearm]);
}
function addGripper(blocks, step, shift, retreatAmount) {
  const off = offsetAlong(step.retreat, retreatAmount);
  const grasp = [
    step.grasp[0] - step.motion[0] * shift + off[0],
    step.grasp[1] - step.motion[1] * shift + off[1],
    step.grasp[2] - step.motion[2] * shift + off[2]
  ];
  gripperAt(grasp, step.approach, wristOf(step.approach)).forEach((item) => blocks.push(item));
}

let placed = [];
let step = 0;
let phase = "move";
let since = performance.now();
let playing = true;
let done = false;

function frame(now) {
  const elapsed = now - since;
  let shift = 0;
  if (!done && phase === "move") shift = TRAVEL * (1 - Math.min(1, elapsed / MOVE));
  const current = done ? null : STEPS[step];
  const blocks = placed.slice();
  if (current && phase === "move") {
    current.cells.forEach((cell) => {
      const x = cell[0] - current.motion[0] * shift;
      const y = cell[1] - current.motion[1] * shift;
      const z = cell[2] - current.motion[2] * shift;
      blocks.push(voxel(x, y, z, COLOR[current.part], same(cell, current.grasp)));
    });
  }
  if (current) {
    const release = Math.max(1, current.retreat.length);
    const retreatAmount = phase === "hold" ? release * Math.min(1, elapsed / (release * 180)) : 0;
    addGripper(blocks, current, shift, retreatAmount);
  }
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ground();
  paintBlocks(blocks);
  [...order.children].forEach((li, i) => li.classList.toggle("on", !done && i === step));
  if (done) status.textContent = "七块都已放好";
  else if (phase === "hold") status.textContent = "第 " + (step + 1) + " 步 " + current.part + " 已放下，夹爪沿规划路径退出";
  else if (isDrop(current)) status.textContent = "第 " + (step + 1) + " 步 末块 " + current.part + " 移到正上方后落入，夹住 (" + current.grasp.join(",") + ")";
  else status.textContent = "第 " + (step + 1) + " 步 放入 " + current.part + "，夹住 (" + current.grasp.join(",") + ")，" + motionText(current.motion);
  if (playing && !done) {
    if (phase === "move" && elapsed >= MOVE) {
      current.cells.forEach((cell) => placed.push(voxel(cell[0], cell[1], cell[2], COLOR[current.part], false)));
      phase = "hold";
      since = now;
    } else if (phase === "hold" && elapsed >= Math.max(HOLD, current.retreat.length * 180)) {
      step += 1;
      if (step >= STEPS.length) done = true;
      else { phase = "move"; since = now; }
    }
  }
  requestAnimationFrame(frame);
}
document.getElementById("toggle").onclick = () => {
  playing = !playing;
  document.getElementById("toggle").textContent = playing ? "暂停" : "继续";
  since = performance.now();
};
document.getElementById("replay").onclick = () => {
  placed = [];
  step = 0;
  phase = "move";
  done = false;
  playing = true;
  since = performance.now();
  document.getElementById("toggle").textContent = "暂停";
};
if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
  STEPS.forEach((item) => item.cells.forEach((cell) => placed.push(voxel(cell[0], cell[1], cell[2], COLOR[item.part], false))));
  done = true;
}
function drawTarget() {
  const board = document.getElementById("target");
  const pen = board.getContext("2d");
  const blocks = [];
  STEPS.forEach((item) => item.cells.forEach((cell) => {
    blocks.push({ x: cell[0], y: cell[1], z: cell[2], color: COLOR[item.part], depth: cell[0] + cell[1] + cell[2] });
  }));
  const s = 30;
  function project(x, y, z) {
    return [(x - y) * s, (x + y) * s * 0.48 - z * s];
  }
  const pts = [];
  blocks.forEach((block) => {
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]].forEach((d) => {
      pts.push(project(block.x + d[0], block.y + d[1], block.z + d[2]));
    });
  });
  const minX = Math.min.apply(null, pts.map((p) => p[0]));
  const maxX = Math.max.apply(null, pts.map((p) => p[0]));
  const minY = Math.min.apply(null, pts.map((p) => p[1]));
  const maxY = Math.max.apply(null, pts.map((p) => p[1]));
  const ox = (board.width - (maxX - minX)) / 2 - minX;
  const oy = (board.height - (maxY - minY)) / 2 - minY;
  function at(x, y, z) {
    const p = project(x, y, z);
    return [p[0] + ox, p[1] + oy];
  }
  function poly(corners, fill) {
    pen.beginPath();
    pen.moveTo(corners[0][0], corners[0][1]);
    corners.slice(1).forEach((p) => pen.lineTo(p[0], p[1]));
    pen.closePath();
    pen.fillStyle = fill;
    pen.fill();
    pen.strokeStyle = "rgba(36,31,26,0.35)";
    pen.stroke();
  }
  blocks.sort((a, b) => a.depth - b.depth);
  blocks.forEach((block) => {
    const p = (dx, dy, dz) => at(block.x + dx, block.y + dy, block.z + dz);
    poly([p(0, 1, 0), p(1, 1, 0), p(1, 1, 1), p(0, 1, 1)], shade(block.color, -28));
    poly([p(1, 0, 0), p(1, 1, 0), p(1, 1, 1), p(1, 0, 1)], shade(block.color, -14));
    poly([p(0, 0, 1), p(1, 0, 1), p(1, 1, 1), p(0, 1, 1)], shade(block.color, 28));
  });
}
drawTarget();
requestAnimationFrame(frame);
</script>
</body>
</html>
"""


def first_steps(raw: dict) -> list[dict]:
    node = raw["tree"][0]
    steps = []
    while True:
        steps.append(
            {
                "part": node["part"],
                "cells": node["cells"],
                "grasp": node["grasp"],
                "approach": node["approach"],
                "motion": node["motion"],
                "retreat": node["retreat"],
                "grasps": node["grasps"],
            }
        )
        children = node.get("children") or []
        if not children:
            break
        node = children[0]
    return steps


def main() -> None:
    raw = json.loads(PLAN.read_text(encoding="utf-8"))
    steps = first_steps(raw)
    html = TEMPLATE.replace("__STEPS__", json.dumps(steps, ensure_ascii=False))
    OUT.write_text(html, encoding="utf-8")
    lines = [
        "立方体第一种方案（方案树第一条）",
        f"填法总数 {raw['fillings']}，可行方案 {raw['plans']}",
        "顺序：" + "-".join(step["part"] for step in steps),
        "",
    ]
    for index, step in enumerate(steps, start=1):
        drop = step["motion"] == [0, 0, -1]
        tag = "  [重力落入]" if drop else ""
        lines.append(
            f"{index}. {step['part']}{tag}  cells={step['cells']}  "
            f"grasp={step['grasp']}  approach={step['approach']}  "
            f"motion={step['motion']}  grasps={step['grasps']}"
        )
    TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT)
    print(TXT)
    print("顺序", [step["part"] for step in steps])
    print("末步", steps[-1]["part"], "approach", steps[-1]["approach"], "motion", steps[-1]["motion"])


if __name__ == "__main__":
    main()
