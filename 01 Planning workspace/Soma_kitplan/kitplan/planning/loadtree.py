# -*- coding: utf-8 -*-
"""从 output/*.json 读回方案树，供在线状态与仿真使用。"""

from __future__ import annotations

import json
from pathlib import Path

from kitplan.parts.catalog import Cell
from kitplan.planning.feasibility import BuildStep
from kitplan.planning.plantree import PlanNode, PlanTree


def _cell(raw: list[int]) -> Cell:
    return (int(raw[0]), int(raw[1]), int(raw[2]))


def _ingest(parent: PlanNode, items: list[dict]) -> None:
    for item in items:
        cells = frozenset(_cell(cell) for cell in item["cells"])
        key = (str(item["part"]), cells)
        child = PlanNode()
        child.completions = int(item["completions"])
        parent.children[key] = child
        parent.steps[key] = BuildStep(
            str(item["part"]),
            cells,
            int(item["grasps"]),
            _cell(item["approach"]),
            _cell(item["grasp"]),
            _cell(item["motion"]),
            tuple(_cell(move) for move in item.get("retreat") or ()),
        )
        _ingest(child, item.get("children") or [])


def load_plan_tree(path: Path) -> PlanTree:
    raw = json.loads(path.read_text(encoding="utf-8"))
    root = PlanNode()
    root.completions = int(raw["plans"])
    _ingest(root, raw.get("tree") or [])
    return PlanTree(root, int(raw["plans"]), [])


def first_sequence(tree: PlanTree) -> tuple[str, ...]:
    """导出顺序下的第一条完整方案（只取零件名，用于固定方案基线）。"""
    node = tree.root
    parts: list[str] = []
    while node.children:
        key = next(iter(sorted(node.children, key=lambda item: (item[0], sorted(item[1])))))
        parts.append(key[0])
        node = node.children[key]
    return tuple(parts)
