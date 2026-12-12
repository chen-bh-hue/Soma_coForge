# -*- coding: utf-8 -*-
"""装配方案给出目标位姿，再根据来料朝向计算两台臂的调整步骤。

来料只有 24 种朝向之一。目标位姿来自装配方案：零件朝向、夹哪一格、两指方向、手腕方向。
手腕垂直于两指，贴在被夹格子上。夹爪只能从上方或四个侧面伸入。持有时只能绕手腕转 90°。换一只手时，两只夹爪的占格不能重叠。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path

from kitplan.parts.catalog import Cell
from kitplan.parts.soma import PIECES, ROTATIONS, _apply
from kitplan.planning.feasibility import _wrist_axis

AXES: tuple[Cell, ...] = (
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
)
Ori = tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]
ORIS: tuple[Ori, ...] = tuple(
    tuple(tuple(row) for row in mat) for mat in ROTATIONS  # type: ignore[misc]
)
ORI_INDEX = {mat: i for i, mat in enumerate(ORIS)}

_POS = {
    (1, 0, 0): ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
    (0, 1, 0): ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),
    (0, 0, 1): ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
}


def _add(a: Cell, b: Cell) -> Cell:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _neg(a: Cell) -> Cell:
    return (-a[0], -a[1], -a[2])


def _dot(a: Cell, b: Cell) -> int:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _mul(a: Ori, b: Ori) -> Ori:
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )  # type: ignore[return-value]


def _transpose(mat: Ori) -> Ori:
    return tuple(tuple(mat[j][i] for j in range(3)) for i in range(3))  # type: ignore[return-value]


def _rot90(axis: Cell) -> Ori:
    sign = 1 if sum(axis) > 0 else -1
    base = _POS[(abs(axis[0]), abs(axis[1]), abs(axis[2]))]
    return base if sign > 0 else _transpose(base)


@dataclass(frozen=True)
class Grip:
    """夹爪相对零件的朝向。cell 是被夹的格，approach 是两指连线，wrist 指向手腕。"""

    cell: Cell
    approach: Cell
    wrist: Cell

    def volume(self) -> frozenset[Cell]:
        return frozenset(
            (
                _add(self.cell, self.approach),
                _add(self.cell, _neg(self.approach)),
                _add(self.cell, self.wrist),
            )
        )


@dataclass(frozen=True)
class Pose:
    """一种位姿：零件朝向的编号，以及使用哪一种夹爪朝向。"""

    orientation: int
    grip: int


@dataclass(frozen=True)
class Action:
    kind: str
    quarter: int = 0
    grip: int = -1


def grips_of(part: str) -> tuple[Grip, ...]:
    cubes = set(PIECES[part]["cubes"])
    found: list[Grip] = []
    for cell in PIECES[part]["cubes"]:
        for approach in AXES:
            for wrist in AXES:
                if _dot(approach, wrist) != 0:
                    continue
                grip = Grip(cell, approach, wrist)
                if grip.volume() & cubes:
                    continue
                found.append(grip)
    return tuple(found)


# 夹爪只能从上方或四个侧面伸入，不能从下方往上抓。
ARM_DIRECTIONS = {(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1)}


def _arm_direction(orientation: int, grip: Grip) -> Cell:
    return _apply(ORIS[orientation], grip.wrist)


def _neighbors(part: str) -> tuple[tuple[Grip, ...], dict[Pose, tuple[tuple[Pose, Action], ...]]]:
    grips = grips_of(part)
    volumes = [grip.volume() for grip in grips]
    handoff = [
        [j for j, other in enumerate(volumes) if i != j and volumes[i].isdisjoint(other)]
        for i in range(len(grips))
    ]
    graph: dict[Pose, list[tuple[Pose, Action]]] = {}
    for orientation in range(len(ORIS)):
        world = ORIS[orientation]
        for index, grip in enumerate(grips):
            pose = Pose(orientation, index)
            edges: list[tuple[Pose, Action]] = []
            for sign in (1, -1):
                axis = _apply(world, grip.wrist)
                if sign < 0:
                    axis = _neg(axis)
                turned = _mul(_rot90(axis), world)  # type: ignore[arg-type]
                edges.append((Pose(ORI_INDEX[turned], index), Action("roll", sign, index)))
            for other in handoff[index]:
                if _apply(world, grips[other].wrist) not in ARM_DIRECTIONS:
                    continue
                edges.append((Pose(orientation, other), Action("handoff", 0, other)))
            graph[pose] = tuple(edges)
    return grips, graph


_CACHE: dict[str, tuple[tuple[Grip, ...], dict[Pose, tuple[tuple[Pose, Action], ...]]]] = {}


def _graph(part: str):
    if part not in _CACHE:
        _CACHE[part] = _neighbors(part)
    return _CACHE[part]


def plan(part: str, start: Pose, goal: Pose) -> list[Action] | None:
    """从一种位姿调到另一种。到不了时返回 None。"""
    _, graph = _graph(part)
    if start not in graph or goal not in graph:
        return None
    if start == goal:
        return []
    previous: dict[Pose, tuple[Pose, Action]] = {}
    queue: deque[Pose] = deque([start])
    seen = {start}
    while queue:
        pose = queue.popleft()
        for nxt, action in graph[pose]:
            if nxt in seen:
                continue
            seen.add(nxt)
            previous[nxt] = (pose, action)
            if nxt == goal:
                steps: list[Action] = []
                cursor: Pose | None = goal
                while cursor != start:
                    parent, act = previous[cursor]
                    steps.append(act)
                    cursor = parent
                steps.reverse()
                return steps
            queue.append(nxt)
    return None


def coverage(part: str) -> dict[str, int]:
    """这一块的全部位姿里，有多少对可以互相调到。"""
    grips, graph = _graph(part)
    states = list(graph)
    reached = 0
    farthest = 0
    for start in states:
        dist = {start: 0}
        queue = deque([start])
        while queue:
            pose = queue.popleft()
            for nxt, _action in graph[pose]:
                if nxt in dist:
                    continue
                dist[nxt] = dist[pose] + 1
                farthest = max(farthest, dist[nxt])
                queue.append(nxt)
        reached += len(dist)
    count = len(states)
    return {
        "grips": len(grips),
        "poses": count,
        "pairs": count * count,
        "reachable": reached,
        "longest": farthest,
    }


def make_pose(part: str, orientation: int, cell: Cell, approach: Cell, wrist: Cell) -> Pose:
    """用朝向编号和夹爪朝向组成一种位姿。夹不到时抛出 ValueError。"""
    if part not in PIECES:
        raise ValueError(f"没有零件 {part}")
    if orientation < 0 or orientation >= len(ORIS):
        raise ValueError(f"朝向编号要在 0 到 {len(ORIS) - 1} 之间")
    grips = grips_of(part)
    grip = Grip(cell, approach, wrist)
    if grip not in grips:
        raise ValueError(f"夹{cell} 两指{approach} 手腕{wrist} 夹不到")
    return Pose(orientation, grips.index(grip))


def plan_arrival(part: str, orientation: int, goal: Pose) -> list[Action] | None:
    """零件以某个朝向到来，还没有被夹住。选出第一步夹法，再调到目标位姿。"""
    if orientation < 0 or orientation >= len(ORIS):
        raise ValueError(f"朝向编号要在 0 到 {len(ORIS) - 1} 之间")
    grips, _graph_of = _graph(part)
    best: list[Action] | None = None
    for index, grip in enumerate(grips):
        if _arm_direction(orientation, grip) not in ARM_DIRECTIONS:
            continue
        tail = plan(part, Pose(orientation, index), goal)
        if tail is None:
            continue
        steps = [Action("grasp", 0, index), *tail]
        if best is None or len(steps) < len(best):
            best = steps
    return best


def assembly_pose(part: str, cells: list[Cell], grasp: Cell, approach: Cell) -> Pose:
    """装配方案里的占格和夹取，换成位姿调整用的目标位姿。"""
    placed = {tuple(cell) for cell in cells}
    grasp = tuple(grasp)
    approach = tuple(approach)
    wrist = _wrist_axis(approach)
    cubes = PIECES[part]["cubes"]
    for index, mat in enumerate(ORIS):
        rotated = [_apply(mat, point) for point in cubes]
        anchor = rotated[0]
        for target in placed:
            shift = (target[0] - anchor[0], target[1] - anchor[1], target[2] - anchor[2])
            moved = {_add(point, shift) for point in rotated}
            if moved != placed:
                continue
            inverse = _transpose(mat)
            origin = _neg(shift)
            local_grasp = _apply(inverse, _add(grasp, origin))
            local_approach = _apply(inverse, approach)
            local_wrist = _apply(inverse, wrist)
            return make_pose(part, index, local_grasp, local_approach, local_wrist)
    raise ValueError(f"{part} 的占格对不上零件库里的任何朝向")


def adjust_to_assembly(
    part: str,
    arrival: int,
    cells: list[Cell],
    grasp: Cell,
    approach: Cell,
) -> tuple[Pose, list[Action] | None]:
    """来料只有朝向。目标位姿来自装配方案的这一步。"""
    goal = assembly_pose(part, cells, grasp, approach)
    return goal, plan_arrival(part, arrival, goal)


def describe(part: str, steps: list[Action] | None) -> list[str]:
    """把调整方案写成可以照着做的句子。"""
    if steps is None:
        return ["这两姿态之间没有调整方案"]
    if not steps:
        return ["已经在目标位姿上"]
    grips = grips_of(part)
    lines: list[str] = []
    for index, action in enumerate(steps, start=1):
        if action.kind == "roll":
            turn = "正转 90°" if action.quarter > 0 else "反转 90°"
            lines.append(f"{index}. 持有的机械臂腕部{turn}")
        else:
            grip = grips[action.grip]
            verb = "夹起" if action.kind == "grasp" else "另一台机械臂接住"
            lines.append(
                f"{index}. {verb}：夹{grip.cell}，两指{grip.approach}，手腕{grip.wrist}"
            )
    return lines


def _root_steps(path: Path) -> list[dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if "tree" in raw:
        return raw["tree"]
    from kitplan.planning.pipeline import build_plan_tree

    world = build_plan_tree(path)
    found = []
    order = sorted(world.tree.root.children, key=lambda item: (item[0], sorted(item[1])))
    for key in order:
        step = world.tree.root.steps[key]
        found.append(
            {
                "part": step.part,
                "cells": [list(cell) for cell in sorted(step.cells)],
                "grasp": list(step.grasp),
                "approach": list(step.approach),
                "motion": list(step.motion),
                "retreat": [list(move) for move in step.retreat],
            }
        )
    return found


def main() -> None:
    print("装配方案给出目标位姿。来料只填零件和当前朝向。")
    while True:
        text = input("装配方案或案例文件: ").strip().strip('"').strip("'")
        path = Path(text)
        if not path.is_file():
            print(f"找不到文件: {text}")
            continue
        part = input("来料零件(V/L/T/Z/A/B/P): ").strip().upper()
        if part not in PIECES:
            print("没有这种零件。")
            continue
        try:
            arrival = int(input("来料朝向编号(0-23): ").strip())
            chosen = next((item for item in _root_steps(path) if item["part"] == part), None)
            if chosen is None:
                print("这棵方案树的第一步不能放这种零件。")
                continue
            goal, steps = adjust_to_assembly(
                part,
                arrival,
                [tuple(cell) for cell in chosen["cells"]],
                tuple(chosen["grasp"]),
                tuple(chosen["approach"]),
            )
        except ValueError as exc:
            print(exc)
            continue
        grip = grips_of(part)[goal.grip]
        print(
            f"装配目标: 朝向{goal.orientation} 夹{grip.cell} "
            f"两指{grip.approach} 手腕{grip.wrist}"
        )
        print(f"放入方向 {tuple(chosen['motion'])}")
        print(f"退出路径 {chosen['retreat']}")
        print("调整方案:")
        for line in describe(part, steps):
            print(line)
        break


if __name__ == "__main__":
    main()
