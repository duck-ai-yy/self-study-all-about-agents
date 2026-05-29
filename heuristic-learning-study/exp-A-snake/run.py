"""HL loop 入口。

跑当前 policy.py 在固定评估 seed 上的若干局，写：
  - trials.jsonl  : 每局一行（累积，所有版本的历史都留着）
  - summary.csv   : 按 policy_version 聚合
  - sample_efficiency.png : median score vs cumulative_env_steps
  - replays/worst_<version>.json : 最差一局的回放（失败现场）

用法： python run.py [--seeds N] [--width W] [--height H]
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import statistics

import harness

HERE = os.path.dirname(os.path.abspath(__file__))
TRIALS = os.path.join(HERE, "trials.jsonl")
SUMMARY = os.path.join(HERE, "summary.csv")
PLOT = os.path.join(HERE, "sample_efficiency.png")
REPLAY_DIR = os.path.join(HERE, "replays")


def append_trials(rows):
    with open(TRIALS, "a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_trials():
    if not os.path.exists(TRIALS):
        return []
    with open(TRIALS) as f:
        return [json.loads(line) for line in f if line.strip()]


def rebuild_summary(width, height, ceiling):
    """按 policy_version 聚合所有历史 trial；cumulative_env_steps 按版本首次出现顺序累加。"""
    trials = load_trials()
    order, groups = [], {}
    for t in trials:
        v = t["policy_version"]
        if v not in groups:
            groups[v] = []
            order.append(v)
        groups[v].append(t)

    rows, cum = [], 0
    for v in order:
        g = groups[v]
        scores = [t["score"] for t in g]
        steps_sum = sum(t["steps"] for t in g)
        cum += steps_sum
        rows.append({
            "policy_version": v,
            "episodes": len(g),
            "median_score": statistics.median(scores),
            "mean_score": round(statistics.mean(scores), 2),
            "min_score": min(scores),
            "max_score": max(scores),
            "ceiling_ratio": round(statistics.median(scores) / ceiling, 3),
            "version_env_steps": steps_sum,
            "cumulative_env_steps": cum,
        })
    with open(SUMMARY, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def save_worst_replay(width, height, version):
    """重跑评估 seed，记录动作，存下分数最低的一局作为失败现场。"""
    pol = importlib.import_module("policy")
    importlib.reload(pol)
    worst = None
    for seed in EVAL_SEEDS:
        r = harness.run_episode(width, height, seed, pol, record=True)
        if worst is None or r["score"] < worst["score"]:
            worst = r
    os.makedirs(REPLAY_DIR, exist_ok=True)
    path = os.path.join(REPLAY_DIR, f"worst_{version}.json")
    with open(path, "w") as f:
        json.dump({"width": width, "height": height, **worst}, f)
    return worst, path


def plot(rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # 离线降级：只留 csv
        print(f"[plot skipped: {e}]")
        return
    xs = [r["cumulative_env_steps"] for r in rows]
    ys = [r["median_score"] for r in rows]
    plt.figure(figsize=(7, 4))
    plt.plot(xs, ys, "o-", color="#2a7")
    for r in rows:
        plt.annotate(r["policy_version"],
                     (r["cumulative_env_steps"], r["median_score"]),
                     textcoords="offset points", xytext=(5, 5), fontsize=8)
    plt.xlabel("cumulative_env_steps")
    plt.ylabel("median score")
    plt.title("Snake HL: sample efficiency")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT, dpi=110)
    print(f"[plot -> {PLOT}]")


EVAL_SEEDS = list(range(100, 130))  # 固定 30 个评估 seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=12)
    ap.add_argument("--height", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=len(EVAL_SEEDS))
    args = ap.parse_args()

    seeds = EVAL_SEEDS[:args.seeds]
    ceiling = args.width * args.height - 3  # 初始长度 3

    pol = importlib.import_module("policy")
    version = pol.POLICY_VERSION
    print(f"running {version} on {len(seeds)} seeds, board {args.width}x{args.height}")

    rows = [harness.run_episode(args.width, args.height, s, pol) for s in seeds]
    append_trials(rows)

    summary = rebuild_summary(args.width, args.height, ceiling)
    worst, rpath = save_worst_replay(args.width, args.height, version)
    plot(summary)

    cur = summary[-1]
    print(f"  median={cur['median_score']} mean={cur['mean_score']} "
          f"min={cur['min_score']} max={cur['max_score']} "
          f"ceiling_ratio={cur['ceiling_ratio']}")
    print(f"  cumulative_env_steps={cur['cumulative_env_steps']}")
    print(f"  worst seed={worst['seed']} score={worst['score']} "
          f"reason={worst['reason']} -> {os.path.basename(rpath)}")


if __name__ == "__main__":
    main()
