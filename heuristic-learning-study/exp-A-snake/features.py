"""组件②：状态表示 / 探测器。

把原始 Observation 加工成显式、可读的特征，供 policy 使用。
所有函数都是纯函数、无副作用，方便单测和回归。
"""
from __future__ import annotations

from collections import deque

from env import DIRS, OPPOSITE


def occupied(obs) -> set:
    """当前被蛇身占据的格子集合。"""
    return set(obs.snake)


def legal_actions(obs) -> list:
    """不会立刻反向的动作（贪吃蛇规则）。"""
    return [a for a in DIRS if a != OPPOSITE[obs.direction]]


def next_cell(cell, action):
    dr, dc = DIRS[action]
    return (cell[0] + dr, cell[1] + dc)


def in_bounds(obs, cell) -> bool:
    r, c = cell
    return 0 <= r < obs.height and 0 <= c < obs.width


def immediate_safe(obs, action) -> bool:
    """这一步走 action 会不会立刻撞墙/撞身（考虑尾巴会让位）。"""
    head = obs.snake[0]
    nxt = next_cell(head, action)
    if not in_bounds(obs, nxt):
        return False
    body = set(obs.snake)
    tail = obs.snake[-1]
    if nxt != obs.food:            # 不吃食物时尾巴会移走
        body.discard(tail)
    return nxt not in body


def manhattan(a, b) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def free_neighbors(obs, cell, body: set) -> list:
    out = []
    for a in DIRS:
        nb = next_cell(cell, a)
        if in_bounds(obs, nb) and nb not in body:
            out.append(nb)
    return out


def flood_fill_area(obs, start, body: set) -> int:
    """从 start 出发、绕开 body 的可达空格数（洪水填充）。
    用来估计'走这一步后还剩多大活动空间'，避免把自己围死。"""
    if not in_bounds(obs, start) or start in body:
        return 0
    seen = {start}
    q = deque([start])
    while q:
        cur = q.popleft()
        for nb in free_neighbors(obs, cur, body):
            if nb not in seen:
                seen.add(nb)
                q.append(nb)
    return len(seen)


def bfs_path(obs, start, goal, body: set):
    """BFS 最短路径（绕开 body）。返回从 start 到 goal 的格子列表或 None。"""
    if start == goal:
        return [start]
    seen = {start}
    q = deque([(start, [start])])
    while q:
        cur, path = q.popleft()
        for nb in free_neighbors(obs, cur, body):
            if nb == goal:
                return path + [nb]
            if nb not in seen:
                seen.add(nb)
                q.append((nb, path + [nb]))
    return None


def action_between(a, b) -> int:
    """从相邻格 a 到 b 对应的动作。"""
    dr, dc = b[0] - a[0], b[1] - a[1]
    for act, (ddr, ddc) in DIRS.items():
        if (ddr, ddc) == (dr, dc):
            return act
    raise ValueError(f"{a} and {b} are not adjacent")
