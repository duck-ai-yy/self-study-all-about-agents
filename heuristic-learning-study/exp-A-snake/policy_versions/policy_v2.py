"""组件①：程序化策略（当前最优启发式）。

这是会被 HL loop 反复重写的文件。每次定版后，把它快照到 policy_versions/。
约定：暴露 POLICY_VERSION（字符串）和 act(obs, rng) -> action。

== v2：贪心 + 立即避撞 ==
先把会立刻撞墙/撞身的动作滤掉，再在剩下的里朝食物贪心。
预期：不再"一步送死"，但仍可能把自己绕进死胡同（局部安全、全局困死）。
"""
from __future__ import annotations

import random

import features as F

POLICY_VERSION = "v2-greedy-safe"


def act(obs, rng: random.Random) -> int:
    head = obs.snake[0]
    legal = F.legal_actions(obs)
    safe = [a for a in legal if F.immediate_safe(obs, a)]
    candidates = safe if safe else legal  # 无路可走时随便走（必死）
    best, best_d = [], None
    for a in candidates:
        nxt = F.next_cell(head, a)
        d = F.manhattan(nxt, obs.food)
        if best_d is None or d < best_d:
            best, best_d = [a], d
        elif d == best_d:
            best.append(a)
    return rng.choice(best)
