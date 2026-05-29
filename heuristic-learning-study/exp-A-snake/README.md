# 实验 A：Snake 上的 HL loop 忠实小复现

在一个**零重依赖的纯 Python 贪吃蛇**上，忠实复现翁家翌
[Learning Beyond Gradients](https://trinkle23897.github.io/learning-beyond-gradients/)
描述的 Heuristic Learning loop：维护一整套 Heuristic System，靠"跑→看失败→改代码→回归"
迭代出强策略，**全程不训练神经网络**。

## 结果一句话

棋盘 12×12（理论上限 141），30 个固定评估 seed，median 分数阶梯：

```
v0 随机        0
v1 贪心        8
v2 贪心+避撞   21
v3 BFS最短路   38.5
v4 吃完够到尾  71
v5 反死循环    139   (max 141 命中上限, ceiling_ratio 0.986)
```

对照原文 Breakout 的 `387→507→839→864`：**每一跃都由上一版回放里的真实失败模式触发**。

![sample efficiency](sample_efficiency.png)

## 6 组件 → 文件

| 组件 | 文件 |
|---|---|
| ① 程序化策略 | `policy.py`（当前最优）+ `policy_versions/`（版本归档，可 diff/回滚）|
| ② 状态表示 | `features.py`（探测器：避撞、BFS、洪水填充可达空间）|
| ③ 反馈通道 | `harness.py`（跑 episode、计步、回放、ASCII 渲染）|
| ④ 实验记录 | `trials.jsonl`（每局一行）+ `summary.csv`（按版本聚合）|
| ⑤ 记忆/回归 | `replays/`（定种子失败回放）+ `tests/`（golden 回归测试）|
| ⑥ 更新机制 | `ITERATION_LOG.md`（每版"怎么死的→改了什么→指标变化"）|

## 复现

```bash
python3 run.py                       # 跑当前 policy.py，更新 trials/summary/曲线
python3 -m unittest discover -s tests # 跑回归测试
```

横轴口径照搬原文：所有 trial 的真实环境步都计入 `cumulative_env_steps`。

## 看失败现场（HL loop 的关键动作）

```bash
python3 -c "import json,harness; d=json.load(open('replays/worst_v4-safe-astar.json')); \
f=harness.replay(d['width'],d['height'],d['seed'],d['actions']); \
print(harness.render_ascii(d['width'],d['height'],f[-1]))"
```

## 体会到的几点（详见 ../00-理解笔记.md 末节）

- "维护 loop"远胜"写 policy"：分数靠**失败模式驱动**的迭代涨上来，不是靠一次写对。
- 解决一个失败会**暴露下一个**：v4 修好困死，立刻冒出 starve 死循环——和 Breakout 完全同构。
- 回归测试 = 工程化的"抗遗忘"：v2 钉的 golden case 后来真的拦下了一次人为退化。
