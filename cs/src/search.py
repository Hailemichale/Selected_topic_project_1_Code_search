"""Command line search:  python -m src.search "parse a date" --repo path/to/code"""
import argparse
from pathlib import Path

from src.bandit import ACTION_K, LinUCBBandit, compute_reward
from src.baseline import BM25Search
from src.data import extract_functions


def build(method, records):
    if method == "bm25":
        return BM25Search(records)
    if method == "embed":
        from src.embed import EmbeddingSearch
        return EmbeddingSearch(records)
    if method == "hybrid":
        from src.hybrid import HybridSearch
        return HybridSearch(records)
    raise ValueError(f"unknown method: {method}")


def run_rl_search(query, records, policy_path="results/linucb_policy.json"):
    """Select retrieval strategy and depth k using a trained LinUCB policy."""
    from src.hybrid import HybridSearch

    hybrid = HybridSearch(records)
    raw_ctx, ranked = hybrid.rank_with_context(query, k=10)
    p = Path(policy_path)
    if p.exists():
        bandit, scaler = LinUCBBandit.load(p)
        ctx = scaler.transform(raw_ctx)
        action = bandit.select(ctx, explore=False)
        scores = bandit.predict_scores(ctx)
    else:
        # Fallback if no trained policy exists yet
        bandit, scaler = None, None
        ctx = raw_ctx
        action = "hybrid_k5"
        scores = {}

    if action == "abstain":
        return action, [], scores, bandit, scaler, ctx
    source = "bm25" if action.startswith("bm25") else "hybrid"
    k = ACTION_K[action]
    return action, ranked[source][:k], scores, bandit, scaler, ctx


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--method", default="embed", choices=["bm25", "embed", "hybrid", "rl"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--policy", default="results/linucb_policy.json")
    ap.add_argument("--feedback", action="store_true", help="Prompt for y/n feedback to update RL policy")
    a = ap.parse_args()

    records = extract_functions(a.repo)
    by_id = {r["id"]: r for r in records}

    if a.method == "rl":
        action, results, scores, bandit, scaler, ctx = run_rl_search(a.query, records, a.policy)
        print(f"[RL Decision] action={action}  predicted_rewards={ {k: round(v, 3) for k, v in scores.items()} }")
        if action == "abstain":
            print("No confident match found. Please refine your query with more specific terms.")
        else:
            for i, rid in enumerate(results, 1):
                print(f"{i}. {rid}")
                print("   " + by_id[rid]["code"].splitlines()[0])
        if a.feedback and bandit is not None:
            ans = input("Was the target function in these results? (y/n): ").strip().lower()
            rw = compute_reward(action, hit=(ans == "y"))
            bandit.update(action, rw, ctx)
            bandit.save(a.policy, scaler=scaler)
            print(f"Updated policy with reward={rw:.3f} -> saved to {a.policy}")
    else:
        for i, rid in enumerate(build(a.method, records).search(a.query, a.k), 1):
            print(f"{i}. {rid}")
            print("   " + by_id[rid]["code"].splitlines()[0])
