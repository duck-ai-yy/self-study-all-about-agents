"""组件①：程序化策略（当前最优启发式）。

这是会被 HL loop 反复重写的文件。每次定版后，把它快照到 policy_versions/。
约定：暴露 POLICY_VERSION（字符串）和 act(obs, rng) -> action。

== v3：BFS 最短路 + 空间回退 ==
用 BFS 找到一条绕开身体、到食物的最短路径，走它的第一步。
找不到路时，退而走"洪水填充可达空间最大"的安全方向（尽量别把自己困死）。
预期：吃食物更稳，但吃下食物后可能把自己封进小空间——需要'吃完还能活'的检查。
"""
from __future__ import annotations

import random

import features as F

POLICY_VERSION = "v3-astar"


def _safe_actions(obs):
    legal = F.legal_actions(obs)
    return [a for a in legal if F.immediate_safe(obs, a)]


def _max_space_action(obs, candidates):
    """在候选动作里选走完之后可达空间最大的（保命回退）。"""
    head = obs.snake[0]
    body = set(obs.snake)
    tail = obs.snake[-1]
    best, best_area = [], None
    for a in candidates:
        nxt = F.next_cell(head, a)
        b = body - {tail}            # 走一步后尾巴让位
        area = F.flood_fill_area(obs, nxt, b)
        if best_area is None or area > best_area:
            best, best_area = [a], area
        elif area == best_area:
            best.append(a)
    return best


def act(obs, rng: random.Random) -> int:
    head = obs.snake[0]
    body = set(obs.snake)
    path = F.bfs_path(obs, head, obs.food, body)
    if path and len(path) >= 2:
        return F.action_between(head, path[1])

    safe = _safe_actions(obs)
    if not safe:
        return rng.choice(F.legal_actions(obs))  # 必死
    return rng.choice(_max_space_action(obs, safe))
