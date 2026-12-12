# -*- coding: utf-8 -*-
"""软代价。硬条件没过的方案不会进到这里。"""

from __future__ import annotations

from kitplan.planning.feasibility import BuildStep


def worst_grasp(steps: list[BuildStep]) -> int:
    """最难一步还剩几个可夹格子。"""
    return min(step.grasps for step in steps)
