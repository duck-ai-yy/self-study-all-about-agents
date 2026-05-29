"""组件①：程序化策略（当前最优启发式）。

这是会被 HL loop 反复重写的文件。每次定版后，把它快照到 policy_versions/。
约定：暴露 POLICY_VERSION（字符串）和 act(obs, rng) -> action。

== v4：safe-A*（吃完要能够到尾巴）==
只在"沿最短路吃到食物后、新蛇头仍能 BFS 到自己尾巴"时才去吃；
否则跟着尾巴走（拖延，等空间打开）。够不到尾巴时退回最大空间方向。
预期：后期不再轻易把自己困死，分数大涨；瓶颈转为终局棋盘几乎填满时的空间管理。
"""
from __future__ import annotations

import random
from collections import deque

import features as F

POLICY_VERSION = "v4-safe-astar"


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


def _follow_tail_action(obs):
    """朝自己尾巴走（保命拖延）；够不到就走最大空间安全方向。"""
    head = obs.snake[0]
    body = set(obs.snake)
    tail = obs.snake[-1]
    path = F.bfs_path(obs, head, tail, body - {tail})
    safe = [a for a in F.legal_actions(obs) if F.immediate_safe(obs, a)]
    if path and len(path) >= 2:
        step = F.action_between(head, path[1])
        if step in safe:
            return step
    if safe:
        return _max_space_action(obs, safe)[0]
    return None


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

    # 不能安全吃食物 → 跟尾巴拖延 / 走最大空间
    a = _follow_tail_action(obs)
    if a is not None:
        return a
    return rng.choice(F.legal_actions(obs))  # 必死
