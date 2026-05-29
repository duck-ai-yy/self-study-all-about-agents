"""组件③：反馈通道。跑完整 episode，收集结构化结果与可重演回放。

关键约束（照搬原文）：probe/debug/trial 的每一个真实环境步都要被计入。
这里 run_episode 返回 steps，由 run.py 汇总进 cumulative_env_steps。
"""
from __future__ import annotations

import random

from env import SnakeEnv


def run_episode(width, height, seed, policy, record=False, max_steps=None):
    """跑一局。policy 需提供 act(obs, rng)->action。

    返回 dict：score, steps, reason, seed, policy_version, [actions]
    record=True 时记录动作序列，便于定种子回放。
    """
    env = SnakeEnv(width=width, height=height, seed=seed)
    obs = env.reset(seed)
    # 策略内部随机性用独立 rng，与环境食物刷新的 rng 解耦但同样可复现
    pol_rng = random.Random(seed ^ 0x5DEECE66)
    actions = []
    done = False
    res = None
    while not done:
        a = policy.act(obs, pol_rng)
        if record:
            actions.append(a)
        res = env.step(a)
        obs, done = res.obs, res.done
        if max_steps is not None and env.steps >= max_steps:
            break
    out = {
        "seed": seed,
        "score": obs.score,
        "steps": obs.steps,
        "reason": res.info["reason"] if res else "none",
        "policy_version": getattr(policy, "POLICY_VERSION", "unknown"),
    }
    if record:
        out["actions"] = actions
    return out


def replay(width, height, seed, actions):
    """用记录的动作序列重演一局，返回逐步轨迹（用于可视化失败回放）。"""
    env = SnakeEnv(width=width, height=height, seed=seed)
    obs = env.reset(seed)
    frames = [(_snapshot(obs))]
    for a in actions:
        res = env.step(a)
        frames.append(_snapshot(res.obs))
        if res.done:
            frames[-1]["reason"] = res.info["reason"]
            break
    return frames


def _snapshot(obs):
    return {
        "snake": list(obs.snake),
        "food": obs.food,
        "score": obs.score,
        "steps": obs.steps,
    }


def render_ascii(width, height, snapshot) -> str:
    """把一帧渲染成 ASCII，便于在日志/终端看失败现场。"""
    grid = [["." for _ in range(width)] for _ in range(height)]
    snake = snapshot["snake"]
    for (r, c) in snake:
        grid[r][c] = "o"
    if snake:
        hr, hc = snake[0]
        grid[hr][hc] = "H"
    food = snapshot["food"]
    if food:
        grid[food[0]][food[1]] = "*"
    border = "+" + "-" * width + "+"
    body = "\n".join("|" + "".join(row) + "|" for row in grid)
    return f"{border}\n{body}\n{border}  score={snapshot['score']} steps={snapshot['steps']}"
