# -*- coding: utf-8 -*-
"""状态空间：已经运到的零件，以及每一套半成品停在方案树的哪个节点。"""

from __future__ import annotations

from dataclasses import dataclass, field

from kitplan.planning.plantree import PlanNode


@dataclass
class Wip:
    node: PlanNode
    placed: tuple[str, ...] = ()

    @property
    def done(self) -> bool:
        return not self.node.children and bool(self.placed)


@dataclass
class Yard:
    capacity: int
    wips: list[Wip] = field(default_factory=list)
    arrived: set[str] = field(default_factory=set)
    finished: int = 0

    @property
    def occupied(self) -> int:
        return len(self.wips)
