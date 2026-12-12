# -*- coding: utf-8 -*-
"""硬条件：沿某条轴向抽得出去，夹爪前后有空位，放下后有支撑。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from kitplan.parts.soma import ORDER

from kitplan.planning.filling import Filling
from kitplan.parts.catalog import Cell
from kitplan.task.voxel import VoxelTask

# 六个轴向都可以抽，也可以把夹爪伸进来。桌面在 z=0 以下，不能穿过去。
AXES: tuple[Cell, ...] = (
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
)


@dataclass(frozen=True)
class BuildStep:
    part: str
    cells: frozenset[Cell]
    grasps: int
    approach: Cell
    grasp: Cell
    motion: Cell
    retreat: tuple[Cell, ...]


def _owner(filling: Filling, present: int) -> dict[Cell, str]:
    owner: dict[Cell, str] = {}
    for bit, name in enumerate(ORDER):
        if present & (1 << bit):
            for cell in filling.cells_of(name):
                owner[cell] = name
    return owner


def _span(task: VoxelTask) -> int:
    xs = [cell[0] for cell in task.cells]
    ys = [cell[1] for cell in task.cells]
    zs = [cell[2] for cell in task.cells]
    return max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)) + 1


def _ray_clear(
    owner: dict[Cell, str],
    name: str,
    origin: Cell,
    direction: Cell,
    span: int,
) -> bool:
    x, y, z = origin
    dx, dy, dz = direction
    for step in range(1, span + 1):
        nxt = (x + step * dx, y + step * dy, z + step * dz)
        if nxt[2] < 0:
            return False
        other = owner.get(nxt)
        if other and other != name:
            return False
    return True


def _can_translate(
    owner: dict[Cell, str],
    name: str,
    cells: frozenset[Cell],
    direction: Cell,
    span: int,
) -> bool:
    return all(_ray_clear(owner, name, cell, direction, span) for cell in cells)


def _pinch(
    owner: dict[Cell, str],
    name: str,
    cell: Cell,
    approach: Cell,
    extract: Cell,
    span: int,
) -> bool:
    ax, ay, az = approach
    outer = (cell[0] - ax, cell[1] - ay, cell[2] - az)
    inner = (cell[0] + ax, cell[1] + ay, cell[2] + az)
    for side in (outer, inner):
        if side[2] < 0 or owner.get(side):
            return False
        if not _ray_clear(owner, name, side, extract, span):
            return False
    return True


def _best_hold(
    owner: dict[Cell, str],
    name: str,
    cells: frozenset[Cell],
    span: int,
    bounds: tuple[int, int, int, int, int],
) -> tuple[int, Cell, Cell, Cell, tuple[Cell, ...]] | None:
    """可夹格数、夹爪朝向、夹住的那一格、抽出方向、退出路径。"""
    occupied = set(owner)
    best: tuple[int, Cell, Cell, Cell, tuple[Cell, ...]] | None = None
    known: dict[tuple[Cell, Cell], tuple[Cell, ...] | None] = {}
    for extract in AXES:
        if not _can_translate(owner, name, cells, extract, span):
            continue
        for approach in AXES:
            spots = sorted(
                cell for cell in cells if _pinch(owner, name, cell, approach, extract, span)
            )
            if not spots or (best is not None and len(spots) <= best[0]):
                continue
            chosen: Cell | None = None
            path: tuple[Cell, ...] | None = None
            for cell in spots:
                if not _wrist_clear(owner, name, cell, approach, extract, span):
                    continue
                key = (cell, approach)
                if key not in known:
                    known[key] = _retreat(occupied, cell, approach, bounds, span)
                if known[key] is not None:
                    chosen = cell
                    path = known[key]
                    break
            if chosen is None or path is None:
                continue
            best = (len(spots), approach, chosen, extract, path)
    return best


def _wrist_axis(approach: Cell) -> Cell:
    """手腕在两指中间，贴着被夹格子，不和物块重叠。水平夹取时在正上方。"""
    if approach[2] == 0:
        return (0, 0, 1)
    return (1, 0, 0)


def _body(grasp: Cell, approach: Cell, offset: Cell) -> tuple[Cell, Cell, Cell]:
    ax, ay, az = approach
    wx, wy, wz = _wrist_axis(approach)
    x, y, z = grasp[0] + offset[0], grasp[1] + offset[1], grasp[2] + offset[2]
    return (
        (x - ax, y - ay, z - az),
        (x + ax, y + ay, z + az),
        (x + wx, y + wy, z + wz),
    )


def _wrist_clear(
    owner: dict[Cell, str],
    name: str,
    cell: Cell,
    approach: Cell,
    extract: Cell,
    span: int,
) -> bool:
    wrist = _body(cell, approach, (0, 0, 0))[2]
    if wrist[2] < 0 or owner.get(wrist):
        return False
    return _ray_clear(owner, name, wrist, extract, span)


def _outside(body: tuple[Cell, Cell, Cell], bounds: tuple[int, int, int, int, int]) -> bool:
    minx, maxx, miny, maxy, maxz = bounds
    return all(
        cell[0] < minx or cell[0] > maxx or cell[1] < miny or cell[1] > maxy or cell[2] > maxz
        for cell in body
    )


def _retreat(
    occupied: set[Cell],
    grasp: Cell,
    approach: Cell,
    bounds: tuple[int, int, int, int, int],
    span: int,
) -> tuple[Cell, ...] | None:
    """两指和手腕一起平移，直到离开外形，且不进入已放好的格子。"""
    limit = span + 3
    start = (0, 0, 0)
    if any(cell[2] < 0 or cell in occupied for cell in _body(grasp, approach, start)):
        return None
    if _outside(_body(grasp, approach, start), bounds):
        return ()
    queue: deque[Cell] = deque([start])
    previous: dict[Cell, Cell | None] = {start: None}
    moved: dict[Cell, Cell] = {}
    while queue:
        current = queue.popleft()
        if abs(current[0]) + abs(current[1]) + abs(current[2]) >= limit:
            continue
        for direction in AXES:
            nxt = (current[0] + direction[0], current[1] + direction[1], current[2] + direction[2])
            if nxt in previous or max(abs(nxt[0]), abs(nxt[1]), abs(nxt[2])) > limit:
                continue
            body = _body(grasp, approach, nxt)
            if any(cell[2] < 0 or cell in occupied for cell in body):
                continue
            previous[nxt] = current
            moved[nxt] = direction
            if _outside(body, bounds):
                path: list[Cell] = []
                node: Cell | None = nxt
                while node is not None and node != start:
                    path.append(moved[node])
                    node = previous[node]
                path.reverse()
                return tuple(path)
            queue.append(nxt)
    return None


def _supported(owner: dict[Cell, str]) -> bool:
    for x, y, z in owner:
        if z == 0:
            continue
        if (x, y, z - 1) not in owner:
            return False
    return True


def _drop_hold(
    owner: dict[Cell, str],
    name: str,
    cells: frozenset[Cell],
    span: int,
    bounds: tuple[int, int, int, int, int],
) -> tuple[int, Cell, Cell, Cell, tuple[Cell, ...]] | None:
    """末块正上方落入的逆操作：整块沿 +z 抽出，装配时再从上方落下。

    实心外形里双侧夹取空位往往不存在，因此放宽为：水平张开、手腕在正上方，
    外侧指尖与手腕不得进入其他块；抽出方向仍为 +z。
    不可再把 approach 设成竖直——否则一指会插入已放好的格子。
    """
    up: Cell = (0, 0, 1)
    if not _can_translate(owner, name, cells, up, span):
        return None
    others = {cell for cell, who in owner.items() if who != name}
    ranked: list[tuple[tuple[int, int, int], Cell, Cell, tuple[Cell, ...]]] = []
    for cell in sorted(cells, key=lambda item: (-item[2], item[0], item[1])):
        for approach in AXES:
            if approach[2] != 0:
                continue
            outer = (cell[0] - approach[0], cell[1] - approach[1], cell[2] - approach[2])
            inner = (cell[0] + approach[0], cell[1] + approach[1], cell[2] + approach[2])
            wrist = (cell[0], cell[1], cell[2] + 1)
            if outer[2] < 0 or outer in others or outer in cells:
                continue
            if inner[2] < 0 or inner in others:
                continue
            if wrist[2] < 0 or wrist in others or wrist in cells:
                continue
            path = _retreat(others, cell, approach, bounds, span)
            if path is None:
                continue
            # 优先双侧都不碰自身，再比顶面高度与退出步数
            score = (0 if inner in cells else 1, cell[2], -len(path))
            ranked.append((score, approach, cell, path))
    if not ranked:
        return None
    ranked.sort(key=lambda item: item[0], reverse=True)
    _, approach, cell, path = ranked[0]
    return (1, approach, cell, up, path)


def feasible_build(filling: Filling, task: VoxelTask) -> list[BuildStep] | None:
    """能把七块都抽完时，返回建造顺序（抽出顺序的逆序）。

    全满时若常规夹取抽不出，允许「重力落入」末块：先沿 +z 吊出。
    """
    bit = {name: 1 << i for i, name in enumerate(ORDER)}
    span = _span(task)
    xs = [cell[0] for cell in task.cells]
    ys = [cell[1] for cell in task.cells]
    zs = [cell[2] for cell in task.cells]
    bounds = (min(xs), max(xs), min(ys), max(ys), max(zs))
    options: list[list[str]] = []
    choices: list[dict[str, int]] = []
    openings: list[dict[str, Cell]] = []
    holds: list[dict[str, Cell]] = []
    pulls: list[dict[str, Cell]] = []
    exits: list[dict[str, tuple[Cell, ...]]] = []
    poses: list[dict[str, frozenset[Cell]]] = []
    full = (1 << len(ORDER)) - 1
    for mask in range(128):
        owner = _owner(filling, mask)
        ok: list[str] = []
        choice: dict[str, int] = {}
        opening: dict[str, Cell] = {}
        hold: dict[str, Cell] = {}
        pull: dict[str, Cell] = {}
        leave: dict[str, tuple[Cell, ...]] = {}
        pose: dict[str, frozenset[Cell]] = {}
        for name in ORDER:
            if not (mask & bit[name]):
                continue
            cells = filling.cells_of(name)
            found = _best_hold(owner, name, cells, span, bounds)
            # 仅全满的第一下（装配末块）允许重力落入 / +z 吊出
            if found is None and mask == full:
                found = _drop_hold(owner, name, cells, span, bounds)
            if found is None:
                continue
            rest = _owner(filling, mask ^ bit[name])
            if not _supported(rest):
                continue
            ok.append(name)
            choice[name] = found[0]
            opening[name] = found[1]
            hold[name] = found[2]
            pull[name] = found[3]
            leave[name] = found[4]
            pose[name] = cells
        options.append(ok)
        choices.append(choice)
        openings.append(opening)
        holds.append(hold)
        pulls.append(pull)
        exits.append(leave)
        poses.append(pose)

    best = {127: (0, 99)}
    parent: dict[int, tuple[int, str]] = {}
    for mask in range(127, -1, -1):
        if mask not in best:
            continue
        removed, worst = best[mask]
        for name in options[mask]:
            rest = mask ^ bit[name]
            step = choices[mask][name]
            new_worst = step if worst == 99 else min(worst, step)
            cand = (removed + 1, new_worst)
            old = best.get(rest)
            if old is None or cand > old:
                best[rest] = cand
                parent[rest] = (mask, name)
    end = max(best, key=lambda mask: best[mask])
    if best[end][0] != 7:
        return None
    build: list[BuildStep] = []
    mask = end
    while mask != 127:
        prev, name = parent[mask]
        ex, ey, ez = pulls[prev][name]
        build.append(
            BuildStep(
                name,
                poses[prev][name],
                choices[prev][name],
                openings[prev][name],
                holds[prev][name],
                (-ex, -ey, -ez),
                exits[prev][name],
            )
        )
        mask = prev
    return build
