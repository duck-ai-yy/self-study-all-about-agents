"""Snake 环境：纯 stdlib，headless，seed 可控。

设计要点（对应实验设计 01 文档）：
- 绝对方向动作（0=上,1=右,2=下,3=左）；反向动作被忽略（贪吃蛇不能掉头）。
- 吃到食物 → 长度+1、score+1、在空格随机刷新食物。
- 撞墙/撞自己 → done(collision)。
- 填满棋盘 → done(win)。
- 长时间不吃 → done(starve)，用来暴露"原地转圈"失败模式。
- 每次 step() 记 1 个环境步；累计步数由 harness 统一管理。
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field

# 动作：上、右、下、左（行 row 向下为正）
DIRS = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}
OPPOSITE = {0: 2, 2: 0, 1: 3, 3: 1}


@dataclass
class StepResult:
    obs: "Observation"
    reward: float
    done: bool
    info: dict


@dataclass
class Observation:
    """显式、可读的观测（组件②状态表示的原料）。"""
    width: int
    height: int
    snake: list           # [(r,c), ...] 头在 [0]
    food: tuple           # (r,c)
    direction: int        # 当前朝向
    score: int
    steps: int


class SnakeEnv:
    def __init__(self, width: int = 12, height: int = 12,
                 starve_factor: int = 3, seed: int | None = None):
        self.width = width
        self.height = height
        # starve 上限：连续这么多步没吃到食物就判 starve
        self.starve_limit = starve_factor * width * height
        self._rng = random.Random(seed)
        self.reset(seed)

    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self._rng = random.Random(seed)
        r, c = self.height // 2, self.width // 2
        # 初始长度 3，朝右；身体在头左侧
        self.snake = deque([(r, c), (r, c - 1), (r, c - 2)])
        self._body_set = set(self.snake)
        self.direction = 1
        self.score = 0
        self.steps = 0
        self._since_food = 0
        self._spawn_food()
        return self._obs()

    def _spawn_food(self):
        free = [(r, c) for r in range(self.height) for c in range(self.width)
                if (r, c) not in self._body_set]
        self.food = self._rng.choice(free) if free else None

    def _obs(self) -> Observation:
        return Observation(self.width, self.height, list(self.snake),
                           self.food, self.direction, self.score, self.steps)

    def step(self, action: int) -> StepResult:
        self.steps += 1
        # 反向动作非法 → 保持原方向
        if action not in DIRS or action == OPPOSITE[self.direction]:
            action = self.direction
        self.direction = action

        dr, dc = DIRS[action]
        hr, hc = self.snake[0]
        nr, nc = hr + dr, hc + dc

        # 撞墙
        if not (0 <= nr < self.height and 0 <= nc < self.width):
            return StepResult(self._obs(), -1.0, True, {"reason": "wall"})

        ate = (nr, nc) == self.food
        # 撞自己：注意若不吃食物，尾巴会让出来（除非尾巴正好被吃后不动）
        tail = self.snake[-1]
        body_blocking = self._body_set - ({tail} if not ate else set())
        if (nr, nc) in body_blocking:
            return StepResult(self._obs(), -1.0, True, {"reason": "self"})

        # 移动头
        self.snake.appendleft((nr, nc))
        self._body_set.add((nr, nc))
        if ate:
            self.score += 1
            self._since_food = 0
            if len(self.snake) == self.width * self.height:
                return StepResult(self._obs(), 1.0, True, {"reason": "win"})
            self._spawn_food()
            reward = 1.0
        else:
            self._body_set.discard(tail)
            self.snake.pop()
            self._since_food += 1
            reward = 0.0

        if self._since_food >= self.starve_limit:
            return StepResult(self._obs(), reward, True, {"reason": "starve"})

        return StepResult(self._obs(), reward, False, {"reason": "ongoing"})
