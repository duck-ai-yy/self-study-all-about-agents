"""组件①：程序化策略（当前最优启发式）。

这是会被 HL loop 反复重写的文件。每次定版后，把它快照到 policy_versions/。
约定：暴露 POLICY_VERSION（字符串）和 act(obs, rng) -> action。

== v1：朝食物贪心 ==
在合法动作里选能最大缩短到食物曼哈顿距离的那个。不做任何避撞/活路检查。
预期：能吃到食物，但会一头撞进自己身体。
"""
from __future__ import annotations

import random

import features as F

POLICY_VERSION = "v1-greedy"


def act(obs, rng: random.Random) -> int:
    head = obs.snake[0]
    legal = F.legal_actions(obs)
    best, best_d = [], None
    for a in legal:
        nxt = F.next_cell(head, a)
        d = F.manhattan(nxt, obs.food)
        if best_d is None or d < best_d:
            best, best_d = [a], d
        elif d == best_d:
            best.append(a)
    return rng.choice(best)
