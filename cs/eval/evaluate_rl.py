"""End-to-end Project 2 evaluation: train bandits on dev, evaluate on held-out test across seeds."""
import argparse
import json
from pathlib import Path
import numpy as np

from src.bandit import (
    ACTIONS,
    DEFAULT_COSTS,
    DEFAULT_WRONG_PENALTY,
    EpsilonGreedyBandit,
    LinUCBBandit,
    UCB1Bandit,
    compute_reward,
    offline_replay_from_logs,
)
from src.baseline import BM25Search, tokenize
from src.data import extract_functions, split
from src.embed import EmbeddingSearch
from src.hybrid import FeatureScaler, extract_context
from src.metrics import recall_at_k, reciprocal_rank


def _precompute_split(records, queries, bm25, embed, bm25_weight=0.15):
    """Compute BM25/Embed/Hybrid top rankings and context vectors once per split."""
    id_to_idx = {r["id"]: i for i, r in enumerate(records)}
    q_vecs = embed.model.encode([r["query"] for r in queries], normalize_embeddings=True, show_progress_bar=True)
    contexts = []
    hits_list = []
    ret_metrics = {"bm25": [], "embed": [], "hybrid": []}

    for qi, r in enumerate(queries):
        gold = id_to_idx[r["id"]]
        bs = np.asarray(bm25.bm25.get_scores(tokenize(r["query"])), dtype=float)
        es = np.asarray(embed.vecs @ q_vecs[qi], dtype=float)
        bn = (bs - bs.min()) / (bs.max() - bs.min() + 1e-8)
        en = (es - es.min()) / (es.max() - es.min() + 1e-8)
        hs = bm25_weight * bn + (1.0 - bm25_weight) * en

        b_top = np.argsort(-bs)[:10].tolist()
        e_top = np.argsort(-es)[:10].tolist()
        h_top = np.argsort(-hs)[:10].tolist()

        for name, top in (("bm25", b_top), ("embed", e_top), ("hybrid", h_top)):
            rr = 1.0 / (top.index(gold) + 1) if gold in top else 0.0
            ret_metrics[name].append((int(gold == top[0]), int(gold in top[:5]), rr))

        contexts.append(extract_context(bs, es, hs))
        hits_list.append({
            "bm25_k5": int(gold in b_top[:5]),
            "hybrid_k1": int(gold == h_top[0]),
            "hybrid_k5": int(gold in h_top[:5]),
            "abstain": 0,
        })

    summary_ret = {}
    for name, vals in ret_metrics.items():
        arr = np.asarray(vals, dtype=float)
        summary_ret[name] = {
            "n": len(vals),
            "recall@1": float(arr[:, 0].mean()),
            "recall@5": float(arr[:, 1].mean()),
            "mrr@10": float(arr[:, 2].mean()),
        }
    return np.asarray(contexts, dtype=float), hits_list, summary_ret


def _reward_matrix(hits_list, costs=None, wrong_penalty=DEFAULT_WRONG_PENALTY, abstain_reward=0.0):
    R = np.zeros((len(hits_list), len(ACTIONS)), dtype=float)
    for i, h in enumerate(hits_list):
        for ai, a in enumerate(ACTIONS):
            R[i, ai] = compute_reward(a, bool(h[a]), costs=costs,
                                      wrong_penalty=wrong_penalty, abstain_reward=abstain_reward)
    return R


def _run_learner_seed(learner_name, X_dev, R_dev, X_test, R_test, hits_test, seed,
                      epochs=8, noisy_feedback=False):
    rng = np.random.default_rng(seed)
    scaler = FeatureScaler().fit(X_dev)
    Xtr = scaler.transform(X_dev)
    Xte = scaler.transform(X_test)

    if learner_name == "linucb":
        learner = LinUCBBandit(n_features=Xtr.shape[1], alpha=0.5, alpha_min=0.05,
                               alpha_decay=0.9985, reg=2.0, warmup_rounds=20)
    elif learner_name == "ucb1":
        learner = UCB1Bandit(c=0.5)
    elif learner_name == "eps_greedy":
        learner = EpsilonGreedyBandit(epsilon=0.1, seed=seed)
    else:
        raise ValueError(learner_name)

    step_rewards = []
    for _ in range(epochs):
        for idx in rng.permutation(len(Xtr)):
            ctx = Xtr[idx]
            a = learner.select(ctx, explore=True)
            ai = ACTIONS.index(a)
            rw = R_dev[idx, ai]
            if noisy_feedback and a != "abstain":
                # Simulate imperfect developer click feedback (15% miss on true hit, 5% false accept)
                true_hit = rw > 0
                obs_hit = (rng.random() < 0.85) if true_hit else (rng.random() < 0.05)
                rw = compute_reward(a, obs_hit)
            learner.update(a, rw, ctx)
            step_rewards.append(float(R_dev[idx, ai]))

    chosen = [learner.select(Xte[i], explore=False) for i in range(len(Xte))]
    test_rewards = [R_test[i, ACTIONS.index(c)] for i, c in enumerate(chosen)]
    test_hits = [hits_test[i][c] for i, c in enumerate(chosen)]
    counts = {a: chosen.count(a) for a in ACTIONS}
    return {
        "mean_reward": float(np.mean(test_rewards)),
        "recall": float(np.mean(test_hits)),
        "abstain_rate": counts["abstain"] / max(len(chosen), 1),
        "counts": counts,
        "step_rewards": step_rewards,
        "learner": learner,
        "scaler": scaler,
    }


def _generate_plots(out_dir, curves, heldout_stats, linucb_counts, hacking_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    # 1. Learning curve (windowed moving average across 5 seeds)
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    win = 150
    kernel = np.ones(win) / win
    for name, label, color in [
        ("linucb", "LinUCB (Contextual)", "#1f77b4"),
        ("ucb1", "UCB1", "#ff7f0e"),
        ("eps_greedy", "Epsilon-Greedy", "#2ca02c"),
    ]:
        arr = np.asarray(curves[name], dtype=float)
        smoothed = np.array([np.convolve(row, kernel, mode="valid") for row in arr])
        mean = smoothed.mean(axis=0)
        std = smoothed.std(axis=0)
        xs = np.arange(len(mean)) + win
        ax.plot(xs, mean, label=label, color=color, linewidth=1.8)
        ax.fill_between(xs, mean - std, mean + std, color=color, alpha=0.18)
    ax.axhline(curves["fixed_hybrid_k5"], color="#555555", linestyle="--", linewidth=1.3, label="Fixed hybrid_k5 (dev)")
    ax.set_title("Online Bandit Learning Curve on Dev Stream (5 Seeds)")
    ax.set_xlabel("Interaction Step")
    ax.set_ylabel("Moving-Avg Reward (window=150)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / "learning_curve.png")
    plt.close(fig)

    # 2. Held-out test reward comparison
    fig, ax = plt.subplots(figsize=(7.8, 4.2), dpi=150)
    labels = ["Fixed\nabstain", "Fixed\nhybrid_k1", "Fixed\nbm25_k5", "Fixed\nhybrid_k5",
              "Eps-Greedy", "UCB1", "LinUCB\n(Ours)"]
    keys = ["fixed_abstain", "fixed_hybrid_k1", "fixed_bm25_k5", "fixed_hybrid_k5",
            "eps_greedy", "ucb1", "linucb"]
    means = [heldout_stats[k]["reward_mean"] for k in keys]
    stds = [heldout_stats[k].get("reward_std", 0.0) for k in keys]
    colors = ["#999999", "#b0c4de", "#8da0cb", "#66c2a5", "#a6d854", "#fc8d62", "#1f77b4"]
    bars = ax.bar(labels, means, yerr=stds, capsize=4, color=colors, edgecolor="#222222", linewidth=0.6)
    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, max(m, 0.0) + 0.012, f"{m:.3f}",
                ha="center", va="bottom", fontsize=8.5)
    ax.set_title("Held-Out Test Reward: Fixed Baselines vs RL Learners (5 Seeds)")
    ax.set_ylabel("Mean Reward per Query")
    ax.set_ylim(0.0, max(means) + 0.08)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / "heldout_comparison.png")
    plt.close(fig)

    # 3. Action distribution on held-out test
    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=150)
    act_means = [linucb_counts[a]["mean_pct"] * 100.0 for a in ACTIONS]
    act_stds = [linucb_counts[a]["std_pct"] * 100.0 for a in ACTIONS]
    bars = ax.bar(ACTIONS, act_means, yerr=act_stds, capsize=4,
                  color=["#8da0cb", "#66c2a5", "#1f77b4", "#bdbdbd"], edgecolor="#222222", linewidth=0.6)
    for b, m in zip(bars, act_means):
        ax.text(b.get_x() + b.get_width() / 2, m + 1.5, f"{m:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.set_title("LinUCB Action Routing on Held-Out Test Queries (5 Seeds)")
    ax.set_ylabel("Share of Queries (%)")
    ax.set_ylim(0, max(act_means) + 15)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / "action_distribution.png")
    plt.close(fig)

    # 4. Reward-hacking comparison
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    names = [r["label"] for r in hacking_rows]
    rw_vals = [r["reward"] for r in hacking_rows]
    rec_vals = [r["recall"] for r in hacking_rows]
    x = np.arange(len(names))
    w = 0.35
    ax.bar(x - w / 2, rw_vals, width=w, label="Mean Reward", color="#1f77b4")
    ax.bar(x + w / 2, rec_vals, width=w, label="True Recall (Usefulness)", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.5)
    ax.set_title("Reward-Hacking Analysis: Apparent Score vs True Search Recall")
    ax.set_ylabel("Score / Recall")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / "reward_hacking.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--out-dir", default="results")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = extract_functions(a.repo)
    dev, test = split(records, seed=42)

    # Save exact evaluation set metadata (query ids + split) for reproducibility
    eval_set = {
        "total_functions": len(records),
        "dev_count": len(dev),
        "test_count": len(test),
        "dev_queries": [{"id": r["id"], "query": r["query"]} for r in dev],
        "test_queries": [{"id": r["id"], "query": r["query"]} for r in test],
    }
    (out_dir / "eval_set.json").write_text(json.dumps(eval_set, indent=2), encoding="utf-8")

    bm25 = BM25Search(records)
    embed = EmbeddingSearch(records)

    print("Precomputing dev split features and rankings...")
    X_dev, hits_dev, ret_dev = _precompute_split(records, dev, bm25, embed)
    print("Precomputing held-out test split features and rankings...")
    X_test, hits_test, ret_test = _precompute_split(records, test, bm25, embed)

    R_dev = _reward_matrix(hits_dev)
    R_test = _reward_matrix(hits_test)

    # Fixed baselines on held-out test
    heldout_stats = {}
    for ai, act in enumerate(ACTIONS):
        heldout_stats[f"fixed_{act}"] = {
            "reward_mean": float(R_test[:, ai].mean()),
            "reward_std": 0.0,
            "recall_mean": float(np.mean([h[act] for h in hits_test])),
        }
    oracle_test = float(np.max(R_test, axis=1).mean())
    heldout_stats["oracle_upper_bound"] = {"reward_mean": oracle_test, "reward_std": 0.0}

    # Multi-seed RL evaluation
    curves = {"linucb": [], "ucb1": [], "eps_greedy": [], "fixed_hybrid_k5": float(R_dev[:, ACTIONS.index("hybrid_k5")].mean())}
    best_policy = None
    linucb_action_pcts = {act: [] for act in ACTIONS}

    for learner_name in ("eps_greedy", "ucb1", "linucb"):
        rews, recs_m, absts = [], [], []
        for s in a.seeds:
            res = _run_learner_seed(learner_name, X_dev, R_dev, X_test, R_test, hits_test, s, epochs=a.epochs)
            rews.append(res["mean_reward"])
            recs_m.append(res["recall"])
            absts.append(res["abstain_rate"])
            curves[learner_name].append(res["step_rewards"])
            if learner_name == "linucb":
                tot = sum(res["counts"].values())
                for act in ACTIONS:
                    linucb_action_pcts[act].append(res["counts"][act] / tot)
                if s == a.seeds[0]:
                    best_policy = (res["learner"], res["scaler"])
        heldout_stats[learner_name] = {
            "reward_mean": float(np.mean(rews)),
            "reward_std": float(np.std(rews)),
            "recall_mean": float(np.mean(recs_m)),
            "recall_std": float(np.std(recs_m)),
            "abstain_rate_mean": float(np.mean(absts)),
        }

    # Save trained LinUCB policy for live CLI (--method rl)
    best_policy[0].save(out_dir / "linucb_policy.json", scaler=best_policy[1])

    linucb_counts_summary = {
        act: {"mean_pct": float(np.mean(v)), "std_pct": float(np.std(v))}
        for act, v in linucb_action_pcts.items()
    }

    # Offline evaluation from logged exploration data on dev
    rng_log = np.random.default_rng(99)
    scaler_full = best_policy[1]
    X_dev_s = scaler_full.transform(X_dev)
    X_test_s = scaler_full.transform(X_test)
    logs = []
    for i in range(len(X_dev_s)):
        act = ACTIONS[int(rng_log.integers(len(ACTIONS)))]
        rw = float(R_dev[i, ACTIONS.index(act)])
        logs.append({
            "query_id": dev[i]["id"],
            "context": X_dev_s[i].tolist(),
            "action": act,
            "reward": rw,
        })
    log_path = out_dir / "bandit_logs_dev.jsonl"
    log_path.write_text("\n".join(json.dumps(row) for row in logs), encoding="utf-8")

    replay_results = {
        "linucb": offline_replay_from_logs(logs, lambda ctx: best_policy[0].select(ctx, explore=False)),
        "fixed_hybrid_k5": offline_replay_from_logs(logs, lambda ctx: "hybrid_k5"),
        "fixed_bm25_k5": offline_replay_from_logs(logs, lambda ctx: "bm25_k5"),
    }

    # Shifted condition: noisy training feedback (15% false negative, 5% false positive)
    noisy_rews = [
        _run_learner_seed("linucb", X_dev, R_dev, X_test, R_test, hits_test, s, epochs=a.epochs, noisy_feedback=True)["mean_reward"]
        for s in a.seeds
    ]
    shifted_conditions = {
        "noisy_feedback_linucb_reward_mean": float(np.mean(noisy_rews)),
        "noisy_feedback_linucb_reward_std": float(np.std(noisy_rews)),
    }

    # Reward-hacking analysis on dev -> test
    hacking_configs = [
        ("Healthy\n(Guarded)", DEFAULT_COSTS, DEFAULT_WRONG_PENALTY, 0.0),
        ("Hack 1:\nRefusal Collapse", DEFAULT_COSTS, 1.0, 0.10),
        ("Hack 2:\nCost Collapse", {"bm25_k5": 0.01, "hybrid_k1": 0.75, "hybrid_k5": 0.80, "abstain": 0.0}, DEFAULT_WRONG_PENALTY, 0.0),
        ("Hack 3:\nList Bloat", {"bm25_k5": 0.02, "hybrid_k1": 0.22, "hybrid_k5": 0.22, "abstain": 0.0}, DEFAULT_WRONG_PENALTY, 0.0),
    ]
    hacking_rows = []
    for label, costs, wpen, arew in hacking_configs:
        Rd = _reward_matrix(hits_dev, costs=costs, wrong_penalty=wpen, abstain_reward=arew)
        Rt = _reward_matrix(hits_test, costs=costs, wrong_penalty=wpen, abstain_reward=arew)
        r_res = _run_learner_seed("linucb", X_dev, Rd, X_test, Rt, hits_test, seed=0, epochs=a.epochs)
        hacking_rows.append({
            "label": label,
            "reward": r_res["mean_reward"],
            "recall": r_res["recall"],
            "abstain_rate": r_res["abstain_rate"],
            "counts": r_res["counts"],
        })

    _generate_plots(out_dir, curves, heldout_stats, linucb_counts_summary, hacking_rows)

    summary = {
        "seeds": a.seeds,
        "epochs": a.epochs,
        "retrieval_dev": ret_dev,
        "retrieval_test": ret_test,
        "heldout_test_rl": heldout_stats,
        "linucb_action_distribution": linucb_counts_summary,
        "offline_log_replay_dev": replay_results,
        "shifted_conditions": shifted_conditions,
        "reward_hacking_analysis": hacking_rows,
    }
    (out_dir / "results_rl.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Retrieval on Held-Out Test ===")
    for m, v in ret_test.items():
        print(f"  {m:7s} R@1={v['recall@1']:.3f}  R@5={v['recall@5']:.3f}  MRR@10={v['mrr@10']:.3f}")
    print("\n=== RL Held-Out Test Comparison (5 seeds) ===")
    for k, v in heldout_stats.items():
        print(f"  {k:20s} reward={v['reward_mean']:.4f} +/- {v.get('reward_std', 0.0):.4f}"
              + (f"  recall={v['recall_mean']:.3f}" if "recall_mean" in v else ""))
    print("\nLinUCB action mix:", {k: f"{v['mean_pct']*100:.1f}%" for k, v in linucb_counts_summary.items()})
    print("Offline log replay:", {k: f"{v['mean_reward']:.4f} (n={v['matched']})" for k, v in replay_results.items()})
    print("Noisy feedback LinUCB:", f"{shifted_conditions['noisy_feedback_linucb_reward_mean']:.4f} +/- {shifted_conditions['noisy_feedback_linucb_reward_std']:.4f}")


if __name__ == "__main__":
    main()
