# -*- coding: utf-8 -*-
"""交给机械臂的一步。不含关节轨迹。"""

from __future__ import annotations

from dataclasses import dataclass

from kitplan.parts.catalog import Cell
from kitplan.state.runtime import Decision


@dataclass(frozen=True)
class Placement:
    part: str
    cells: tuple[Cell, ...]
    grasp: Cell
    approach: Cell
    motion: Cell
    retreat: tuple[Cell, ...]


def to_placement(decision: Decision) -> Placement | None:
    if (
        decision.action not in {"place", "start", "finish"}
        or decision.cells is None
        or decision.grasp is None
        or decision.approach is None
        or decision.motion is None
    ):
        return None
    return Placement(
        decision.part,
        tuple(sorted(decision.cells)),
        decision.grasp,
        decision.approach,
        decision.motion,
        decision.retreat,
    )
