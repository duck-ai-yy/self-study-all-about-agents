"""组件⑤：回归测试（stdlib unittest，无需 pytest）。

分两类：
  1. 环境机制不变量（env 必须稳定，否则所有 trial 失效）。
  2. golden cases：随 HL loop 增长——每修一个失败模式，就在这里钉一个测试，
     防止后续版本把它改崩。

运行： python -m unittest discover -s tests
"""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import features as F  # noqa: E402
import policy  # noqa: E402
from env import SnakeEnv  # noqa: E402


class TestEnvMechanics(unittest.TestCase):
    def test_eat_grows(self):
        env = SnakeEnv(6, 6, seed=1)
        obs = env.reset(1)
        env.food = (obs.snake[0][0], obs.snake[0][1] + 1)  # 头右边放食物
        before = len(env.snake)
        res = env.step(1)  # 向右
        self.assertEqual(res.obs.score, 1)
        self.assertEqual(len(env.snake), before + 1)

    def test_wall_collision_ends(self):
        env = SnakeEnv(6, 6, seed=1)
        env.reset(1)
        for _ in range(10):
            res = env.step(1)  # 一直向右必撞墙
            if res.done:
                break
        self.assertTrue(res.done)
        self.assertEqual(res.info["reason"], "wall")

    def test_reverse_is_ignored(self):
        env = SnakeEnv(6, 6, seed=1)
        env.reset(1)  # 朝右
        res = env.step(3)  # 试图向左掉头 -> 应被忽略，仍向右
        self.assertEqual(res.obs.direction, 1)

    def test_no_food_on_snake(self):
        env = SnakeEnv(6, 6, seed=7)
        for _ in range(5):
            env.reset(7)
            self.assertNotIn(env.food, set(env.snake))


class TestPolicyInvariants(unittest.TestCase):
    """对当前 policy.py 的通用不变量。"""

    def _rollout_actions(self, width, height, seed, n=200):
        env = SnakeEnv(width, height, seed=seed)
        obs = env.reset(seed)
        rng = random.Random(seed)
        acts = []
        for _ in range(n):
            a = policy.act(obs, rng)
            acts.append((obs, a))
            res = env.step(a)
            obs = res.obs
            if res.done:
                break
        return acts

    def test_only_legal_actions(self):
        """策略不能输出立刻反向的非法动作。"""
        for seed in range(5):
            for obs, a in self._rollout_actions(8, 8, seed):
                self.assertIn(a, F.legal_actions(obs))

    def test_no_suicide_when_safe_exists(self):
        """golden(v2)：只要存在不会立刻撞死的动作，策略就不能选送死动作。
        v2 修复'一步送死'后钉下，防止后续版本回退。"""
        for seed in range(8):
            for obs, a in self._rollout_actions(10, 10, seed, n=300):
                safe = [x for x in F.legal_actions(obs)
                        if F.immediate_safe(obs, x)]
                if safe:
                    self.assertTrue(
                        F.immediate_safe(obs, a),
                        msg=f"seed={seed} 选了送死动作 {a}，但有安全动作 {safe}")


if __name__ == "__main__":
    unittest.main()
