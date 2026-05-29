"""组件①：程序化策略（当前最优启发式）。

这是会被 HL loop 反复重写的文件。每次定版后，把它快照到 policy_versions/。
约定：暴露 POLICY_VERSION（字符串）和 act(obs, rng) -> action。

== v5：safe-A* + 反死循环拖延 ==
吃食物的判据同 v4（吃完仍能够到尾巴）。区别在"不能安全吃"时的拖延策略：
v4 走最短路追尾 → 会盘成紧致循环、永不吃食物而饿死。
v5 改为：在"走完仍能够到尾巴"的安全动作里，选可达空间最大的（拉开身体、
打破死循环），平手时离尾巴更远者优先。空间被打开后食物自然变得可安全到达。
预期：消除 starve 死循环，逼近终局填满。
"""
from __future__ import annotations

import random
from collections import deque

import features as F

POLICY_VERSION = "v5-no-loop"


def _simulate_path(obs, path):
    """沿 path 走（末端吃到食物 → 长度+1），返回走完后的 (snake_deque, body_set)。"""
    snake = deque(obs.snake)
    body = set(snake)
    for nxt in path[1:]:
        ate = (nxt == obs.food)
        snake.appendleft(nxt)
        body.add(nxt)
        if not ate:
            t = snake.pop()
            body.discard(t)
    return snake, body


def _can_reach_tail(obs, snake, body):
    """走完之后，新蛇头还能不能 BFS 到新尾巴（尾巴本身会让位，故从 body 里去掉）。"""
    head, tail = snake[0], snake[-1]
    return F.bfs_path(obs, head, tail, body - {tail}) is not None


def _stall_action(obs):
    """反死循环拖延：在'走完仍能够到尾巴'的安全动作里选可达空间最大者，
    平手时离尾巴更远者优先（拉开身体、打破紧致循环）。"""
    head = obs.snake[0]
    body = set(obs.snake)
    tail = obs.snake[-1]
    safe = [a for a in F.legal_actions(obs) if F.immediate_safe(obs, a)]
    if not safe:
        return None

    scored = []
    for a in safe:
        nxt = F.next_cell(head, a)
        b = body - {tail}
        b.add(nxt)
        reaches_tail = F.bfs_path(obs, nxt, tail, b - {tail}) is not None
        area = F.flood_fill_area(obs, nxt, body - {tail})
        dist_tail = F.manhattan(nxt, tail)
        # 优先：能够到尾巴 > 空间大 > 离尾巴远
        scored.append((reaches_tail, area, dist_tail, a))
    scored.sort(reverse=True)
    return scored[0][3]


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
        snake_after, body_after = _simulate_path(obs, path)
        if _can_reach_tail(obs, snake_after, body_after):
            return F.action_between(head, path[1])

    # 不能安全吃食物 → 反死循环拖延
    a = _stall_action(obs)
    if a is not None:
        return a
    return rng.choice(F.legal_actions(obs))  # 必死
