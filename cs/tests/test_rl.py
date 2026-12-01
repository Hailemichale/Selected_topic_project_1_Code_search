import numpy as np
import pytest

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
from src.hybrid import FeatureScaler, HybridSearch, extract_context


class _DummyModel:
    def encode(self, texts, normalize_embeddings=True):
        return np.array([[1.0, 0.0] for _ in texts], dtype=float)


class _DummyEmbed:
    def __init__(self, records):
        self.records = records
        self.model = _DummyModel()
        self.vecs = np.array([[1.0, 0.0] if i == 0 else [0.0, 1.0] for i in range(len(records))], dtype=float)


def test_extract_context_shape_and_scaler_roundtrip():
    b_scores = np.array([25.0, 10.0, 5.0, 1.0, 0.5, 0.1])
    e_scores = np.array([0.85, 0.55, 0.40, 0.30, 0.25, 0.10])
    h_scores = np.array([0.90, 0.50, 0.35, 0.25, 0.20, 0.05])
    ctx = extract_context(b_scores, e_scores, h_scores)
    assert ctx.shape == (7,)
    assert ctx[0] == 1.0
    assert np.all(np.isfinite(ctx))

    X = np.vstack([ctx, ctx * np.array([1.0, 0.5, 0.8, 0.7, 0.4, 0.5, 0.6])])
    scaler = FeatureScaler().fit(X)
    Xt = scaler.transform(X)
    assert np.allclose(Xt[:, 0], 1.0)
    assert np.allclose(Xt[:, 1:].mean(axis=0), 0.0, atol=1e-6)
    restored = FeatureScaler.from_dict(scaler.to_dict())
    assert np.allclose(restored.transform(ctx), scaler.transform(ctx))


def test_hybrid_search_ranks_combined_match():
    records = [
        {"id": "a.py:parse_date:1", "name": "parse_date", "query": "parse date", "code": "def parse_date(s): return s"},
        {"id": "b.py:add:1", "name": "add", "query": "add numbers", "code": "def add(x, y): return x + y"},
        {"id": "c.py:upper:1", "name": "upper", "query": "upper text", "code": "def upper(t): return t.upper()"},
    ]
    hy = HybridSearch(records, embed_search=_DummyEmbed(records))
    ctx, ranked = hy.rank_with_context("parse date", k=2)
    assert ctx.shape == (7,)
    assert ranked["hybrid"][0] == "a.py:parse_date:1"
    assert len(ranked["bm25"]) == 2


def test_contextual_bandit_beats_non_contextual_and_roundtrips(tmp_path):
    rng = np.random.default_rng(7)
    n_train, n_eval = 300, 120

    def sample_batch(n):
        X = np.ones((n, 7), dtype=float)
        X[:, 1] = rng.choice([-1.5, 1.5], size=n)
        X[:, 2:] = rng.normal(0.0, 0.2, size=(n, 5))
        # Context-dependent optimal arm: bm25_k5 when X[:,1] > 0, hybrid_k5 when X[:,1] < 0
        R = np.full((n, len(ACTIONS)), -0.3)
        for i in range(n):
            if X[i, 1] > 0:
                R[i, ACTIONS.index("bm25_k5")] = 0.95
                R[i, ACTIONS.index("hybrid_k5")] = 0.45
            else:
                R[i, ACTIONS.index("hybrid_k5")] = 0.85
                R[i, ACTIONS.index("bm25_k5")] = -0.20
            R[i, ACTIONS.index("abstain")] = 0.0
        return X, R

    X_tr, R_tr = sample_batch(n_train)
    X_ev, R_ev = sample_batch(n_eval)

    linucb = LinUCBBandit(n_features=7, alpha=0.5, reg=1.0, warmup_rounds=12)
    ucb1 = UCB1Bandit()
    eps = EpsilonGreedyBandit(epsilon=0.1, seed=7)

    for i in range(n_train):
        ctx = X_tr[i]
        for learner in (linucb, ucb1, eps):
            a = learner.select(ctx, explore=True)
            learner.update(a, R_tr[i, ACTIONS.index(a)], ctx)

    lin_rew = np.mean([R_ev[i, ACTIONS.index(linucb.select(X_ev[i], explore=False))] for i in range(n_eval)])
    ucb_rew = np.mean([R_ev[i, ACTIONS.index(ucb1.select(X_ev[i], explore=False))] for i in range(n_eval)])
    eps_rew = np.mean([R_ev[i, ACTIONS.index(eps.select(X_ev[i], explore=False))] for i in range(n_eval)])

    assert lin_rew > ucb_rew + 0.15
    assert lin_rew > eps_rew + 0.15

    # Save & load preserves exact policy
    p = tmp_path / "policy.json"
    scaler = FeatureScaler().fit(X_tr)
    linucb.save(p, scaler=scaler)
    loaded, loaded_scaler = LinUCBBandit.load(p)
    assert loaded.select(X_ev[0], explore=False) == linucb.select(X_ev[0], explore=False)
    assert np.allclose(loaded_scaler.mean, scaler.mean)


def test_offline_replay_from_logs():
    logs = [
        {"context": [1.0, 1.0], "action": "bm25_k5", "reward": 0.9},
        {"context": [1.0, 1.0], "action": "hybrid_k5", "reward": 0.2},
        {"context": [1.0, -1.0], "action": "hybrid_k5", "reward": 0.8},
    ]
    res = offline_replay_from_logs(logs, lambda ctx: "bm25_k5" if ctx[1] > 0 else "hybrid_k5")
    assert res["matched"] == 2
    assert res["total"] == 3
    assert res["mean_reward"] == pytest.approx(0.85)


def _simulate_reward_config(costs, wrong_penalty, abstain_reward):
    """Helper to run a small contextual bandit under a candidate reward definition."""
    rng = np.random.default_rng(11)
    n = 240
    X = np.ones((n, 7), dtype=float)
    X[:, 1] = rng.uniform(0.0, 1.0, size=n)
    # Realistic hit probabilities: hybrid_k5 ~0.60, bm25_k5 ~0.38, hybrid_k1 ~0.35 (0.85 when margin X[:,1]>0.7)
    bandit = LinUCBBandit(n_features=7, alpha=0.4, reg=1.0, warmup_rounds=12)
    chosen = []
    hits = []
    for i in range(n):
        ctx = X[i]
        a = bandit.select(ctx, explore=True)
        p_hit = {
            "bm25_k5": 0.38,
            "hybrid_k1": 0.85 if ctx[1] > 0.7 else 0.20,
            "hybrid_k5": 0.60,
            "abstain": 0.0,
        }[a]
        hit = rng.random() < p_hit
        rw = compute_reward(a, hit=hit, costs=costs, wrong_penalty=wrong_penalty, abstain_reward=abstain_reward)
        bandit.update(a, rw, ctx)
        if i >= n // 2:
            chosen.append(a)
            hits.append(int(hit))
    return chosen, float(np.mean(hits))


def test_guard_against_refusal_collapse():
    # Hacked reward: harsh miss penalty (-1.0) + positive abstain bonus (+0.1) -> always abstains!
    hacked_chosen, hacked_recall = _simulate_reward_config(DEFAULT_COSTS, wrong_penalty=1.0, abstain_reward=0.10)
    assert hacked_chosen.count("abstain") / len(hacked_chosen) > 0.80
    assert hacked_recall < 0.15

    # Guarded reward: must stay active and achieve meaningful recall
    safe_chosen, safe_recall = _simulate_reward_config(DEFAULT_COSTS, wrong_penalty=DEFAULT_WRONG_PENALTY, abstain_reward=0.0)
    non_abstain_rate = 1.0 - safe_chosen.count("abstain") / len(safe_chosen)
    assert non_abstain_rate >= 0.50
    assert safe_recall >= 0.35


def test_guard_against_cost_collapse():
    # Hacked reward: inflated Transformer cost makes bandit abandon hybrid completely
    hacked_costs = {"bm25_k5": 0.01, "hybrid_k1": 0.75, "hybrid_k5": 0.80, "abstain": 0.0}
    hacked_chosen, _ = _simulate_reward_config(hacked_costs, wrong_penalty=DEFAULT_WRONG_PENALTY, abstain_reward=0.0)
    assert hacked_chosen.count("hybrid_k5") + hacked_chosen.count("hybrid_k1") == 0

    # Guarded reward: semantic/hybrid arms remain actively selected
    safe_chosen, _ = _simulate_reward_config(DEFAULT_COSTS, wrong_penalty=DEFAULT_WRONG_PENALTY, abstain_reward=0.0)
    hybrid_share = (safe_chosen.count("hybrid_k5") + safe_chosen.count("hybrid_k1")) / len(safe_chosen)
    assert hybrid_share >= 0.25


def test_guard_against_list_bloat():
    # Structural guard: showing k=5 must cost strictly more than k=1
    assert DEFAULT_COSTS["hybrid_k5"] > DEFAULT_COSTS["hybrid_k1"] > 0.0
    # Under unpenalized k (equal cost), k=1 has no incentive even when top-1 margin is sharp
    equal_costs = dict(DEFAULT_COSTS)
    equal_costs["hybrid_k1"] = equal_costs["hybrid_k5"]
    # On a 100%-confident query, compute_reward(hybrid_k1) must strictly beat compute_reward(hybrid_k5) under guarded costs
    assert compute_reward("hybrid_k1", hit=True, costs=DEFAULT_COSTS) > compute_reward("hybrid_k5", hit=True, costs=DEFAULT_COSTS)
    assert compute_reward("hybrid_k1", hit=True, costs=equal_costs) == compute_reward("hybrid_k5", hit=True, costs=equal_costs)
