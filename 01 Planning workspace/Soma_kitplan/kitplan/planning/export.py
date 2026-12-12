# -*- coding: utf-8 -*-
"""把方案树写成文件。输入留在 cases/，旧填法留在 data/，结果放在 output/。"""

from __future__ import annotations

import json
from pathlib import Path

from kitplan.parts.catalog import Cell
from kitplan.parts.soma import ROOT
from kitplan.planning.pipeline import World
from kitplan.planning.plantree import PlanNode

OUTPUT = ROOT / "output"


def _xyz(cell: Cell) -> list[int]:
    return [cell[0], cell[1], cell[2]]


def _children(node: PlanNode) -> list[dict]:
    found = []
    order = sorted(node.children, key=lambda key: (key[0], sorted(key[1])))
    for key in order:
        step = node.steps[key]
        child = node.children[key]
        found.append(
            {
                "part": step.part,
                "cells": [_xyz(cell) for cell in sorted(step.cells)],
                "grasp": _xyz(step.grasp),
                "approach": _xyz(step.approach),
                "motion": _xyz(step.motion),
                "retreat": [_xyz(move) for move in step.retreat],
                "grasps": step.grasps,
                "completions": child.completions,
                "children": _children(child),
            }
        )
    return found


def write_plan_tree(world: World, case_path: Path) -> Path:
    dest = OUTPUT / f"{case_path.stem}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": world.task.name,
        "source": case_path.as_posix(),
        "fillings": world.fillings,
        "plans": world.tree.plans,
        "nodes": world.tree.root.size(),
        "tree": _children(world.tree.root),
    }
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return dest
