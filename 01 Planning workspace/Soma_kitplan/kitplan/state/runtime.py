# -*- coding: utf-8 -*-
"""在线分配：只在方案树的后继里选，不临时发明新填法。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from kitplan.parts.catalog import Cell
from kitplan.planning.plantree import PlanNode, PlanTree, PoseKey
from kitplan.state.yard import Wip, Yard


@dataclass(frozen=True)
class Decision:
    action: str
    wip: int | None = None
    part: str = ""
    cells: frozenset[Cell] | None = None
    grasps: int = 0
    approach: Cell | None = None
    grasp: Cell | None = None
    motion: Cell | None = None
    retreat: tuple[Cell, ...] = ()


def pick_child(
    node: PlanNode,
    part: str,
    *,
    local_opt: bool,
    pending: Counter[str] | None = None,
) -> tuple[PoseKey, PlanNode] | None:
    """在节点后继里为该零件选一个落点。"""
    matches = [(key, child) for key, child in node.children.items() if key[0] == part]
    if not matches:
        return None
    if local_opt:
        bag = pending or Counter()

        def score(item: tuple[PoseKey, PlanNode]) -> tuple[int, int, int]:
            key, child = item
            nxt = {child_key[0] for child_key in child.children}
            return (
                len(nxt),
                sum(1 for name in nxt if bag[name] > 0),
                node.steps[key].grasps,
            )

        return max(matches, key=score)
    return max(matches, key=lambda item: node.steps[item[0]].grasps)


def on_arrival(
    tree: PlanTree,
    yard: Yard,
    part: str,
    *,
    local_opt: bool = False,
) -> Decision:
    """来了一块。能装到已有的一套上就装；否则在完工优先约束下才新开一套。

    多套都能装时：进度更深优先（先完成、清场），同进度则更早开的一套优先。
    落点：local_opt 时最大化放完后可接种类；否则按夹爪分。
    """
    yard.arrived.add(part)
    candidates: list[tuple[int, int, int, PoseKey, PlanNode]] = []
    for index, wip in enumerate(yard.wips):
        picked = pick_child(wip.node, part, local_opt=local_opt)
        if picked is None:
            continue
        key, child = picked
        candidates.append((len(wip.placed), -index, index, key, child))
    if candidates:
        _, _, index, key, child = max(candidates)
        wip = yard.wips[index]
        step = wip.node.steps[key]
        wip.node = child
        wip.placed = wip.placed + (part,)
        if wip.done:
            yard.wips.pop(index)
            yard.finished += 1
            return Decision(
                "finish",
                index,
                part,
                key[1],
                step.grasps,
                step.approach,
                step.grasp,
                step.motion,
                step.retreat,
            )
        return Decision(
            "place",
            index,
            part,
            key[1],
            step.grasps,
            step.approach,
            step.grasp,
            step.motion,
            step.retreat,
        )
    if yard.occupied >= yard.capacity:
        return Decision("wait", part=part)
    if yard.wips:
        deepest = max(len(wip.placed) for wip in yard.wips)
        if deepest < len(yard.wips):
            return Decision("wait", part=part)
    picked = pick_child(tree.root, part, local_opt=local_opt)
    if picked is None:
        return Decision("wait", part=part)
    key, child = picked
    step = tree.root.steps[key]
    yard.wips.append(Wip(child, (part,)))
    return Decision(
        "start",
        yard.occupied - 1,
        part,
        key[1],
        step.grasps,
        step.approach,
        step.grasp,
        step.motion,
        step.retreat,
    )
