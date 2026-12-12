# -*- coding: utf-8 -*-
"""设备空间：谁来装，装配区同时允许多少只手臂。夹爪从哪一侧伸入由倒序抓取决定。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Workstation:
    name: str
    arms_in_cell: int = 1
