"""组件①：程序化策略（当前最优启发式）。

这是会被 HL loop 反复重写的文件。每次定版后，把它快照到 policy_versions/。
约定：暴露 POLICY_VERSION（字符串）和 act(obs, rng) -> action。

== v0：随机合法动作（基线）==
只避免立刻反向，不做任何避撞/寻路。预期分数很低，作为阶梯起点。
"""
from __future__ import annotations

import random

import features as F

POLICY_VERSION = "v0-random"


def act(obs, rng: random.Random) -> int:
    return rng.choice(F.legal_actions(obs))
