"""Reinforcement learning bandits and offline replay for adaptive code search."""
import json
from pathlib import Path
import numpy as np

from src.hybrid import FeatureScaler

ACTIONS = ["bm25_k5", "hybrid_k1", "hybrid_k5", "abstain"]
ACTION_K = {"bm25_k5": 5, "hybrid_k1": 1, "hybrid_k5": 5, "abstain": 0}
DEFAULT_COSTS = {
    "bm25_k5": 0.02,
    "hybrid_k1": 0.06,
    "hybrid_k5": 0.22,
    "abstain": 0.00,
}
DEFAULT_WRONG_PENALTY = 0.35


def compute_reward(action, hit, costs=None, wrong_penalty=DEFAULT_WRONG_PENALTY, abstain_reward=0.0):
    """Compute developer feedback reward: +1 for a hit, -wrong_penalty for a miss, minus action cost."""
    costs = DEFAULT_COSTS if costs is None else costs
    if action == "abstain":
        return float(abstain_reward)
    base = 1.0 if hit else -float(wrong_penalty)
    return float(base - costs[action])


class EpsilonGreedyBandit:
    """Non-contextual epsilon-greedy multi-armed bandit baseline."""

    def __init__(self, actions=None, epsilon=0.1, seed=0):
        self.actions = list(ACTIONS if actions is None else actions)
        self.epsilon = float(epsilon)
        self.rng = np.random.default_rng(seed)
        self.counts = np.zeros(len(self.actions), dtype=int)
        self.values = np.zeros(len(self.actions), dtype=float)

    def select(self, context=None, explore=True):
        if explore and self.rng.random() < self.epsilon:
            return self.actions[int(self.rng.integers(len(self.actions)))]
        return self.actions[int(np.argmax(self.values))]

    def update(self, action, reward, context=None):
        i = self.actions.index(action)
        self.counts[i] += 1
        self.values[i] += (float(reward) - self.values[i]) / self.counts[i]


class UCB1Bandit:
    """Non-contextual UCB1 multi-armed bandit baseline."""

    def __init__(self, actions=None, c=0.5):
        self.actions = list(ACTIONS if actions is None else actions)
        self.c = float(c)
        self.counts = np.zeros(len(self.actions), dtype=int)
        self.values = np.zeros(len(self.actions), dtype=float)
        self.step = 0

    def select(self, context=None, explore=True):
        if not explore:
            return self.actions[int(np.argmax(self.values))]
        unvisited = np.where(self.counts == 0)[0]
        if len(unvisited) > 0:
            return self.actions[int(unvisited[0])]
        t = max(self.step, 1)
        ucb = self.values + self.c * np.sqrt(2.0 * np.log(t) / self.counts)
        return self.actions[int(np.argmax(ucb))]

    def update(self, action, reward, context=None):
        i = self.actions.index(action)
        self.step += 1
        self.counts[i] += 1
        self.values[i] += (float(reward) - self.values[i]) / self.counts[i]


class LinUCBBandit:
    """Disjoint LinUCB contextual bandit (Li et al., 2010) with safe abstention arm."""

    def __init__(self, actions=None, n_features=7, alpha=0.5, alpha_min=0.05,
                 alpha_decay=0.9985, reg=2.0, warmup_rounds=20):
        self.actions = list(ACTIONS if actions is None else actions)
        self.n_features = int(n_features)
        self.alpha0 = float(alpha)
        self.alpha_min = float(alpha_min)
        self.alpha_decay = float(alpha_decay)
        self.reg = float(reg)
        self.warmup_rounds = int(warmup_rounds)

        self.A = {}
        self.b = {}
        self.pulls = {}
        for a in self.actions:
            if a == "abstain":
                self.A[a] = np.eye(1, dtype=float) * 0.1
                self.b[a] = np.zeros(1, dtype=float)
            else:
                self.A[a] = np.eye(self.n_features, dtype=float) * self.reg
                self.b[a] = np.zeros(self.n_features, dtype=float)
            self.pulls[a] = 0
        self.step = 0

    def _feat(self, action, context):
        if action == "abstain":
            return np.array([1.0], dtype=float)
        return np.asarray(context, dtype=float)

    def _theta(self, action):
        return np.linalg.solve(self.A[action], self.b[action])

    def predict_scores(self, context):
        return {a: float(self._theta(a) @ self._feat(a, context)) for a in self.actions}

    def select(self, context, explore=True):
        if explore and self.step < self.warmup_rounds:
            return self.actions[self.step % len(self.actions)]
        if not explore:
            scores = self.predict_scores(context)
            return max(self.actions, key=lambda a: scores[a])

        alpha = max(self.alpha_min, self.alpha0 * (self.alpha_decay ** self.step))
        ucb_scores = {}
        for a in self.actions:
            f = self._feat(a, context)
            theta = self._theta(a)
            if a == "abstain":
                unc = 1.0 / (1.0 + self.pulls[a])
            else:
                A_inv_f = np.linalg.solve(self.A[a], f)
                unc = float(np.sqrt(max(float(f @ A_inv_f), 0.0)))
            ucb_scores[a] = float(theta @ f + alpha * unc)
        return max(self.actions, key=lambda a: ucb_scores[a])

    def update(self, action, reward, context):
        f = self._feat(action, context)
        self.A[action] += np.outer(f, f)
        self.b[action] += float(reward) * f
        self.pulls[action] += 1
        self.step += 1

    def save(self, path, scaler=None):
        payload = {
            "actions": self.actions,
            "n_features": self.n_features,
            "alpha0": self.alpha0,
            "alpha_min": self.alpha_min,
            "alpha_decay": self.alpha_decay,
            "reg": self.reg,
            "warmup_rounds": self.warmup_rounds,
            "step": self.step,
            "pulls": self.pulls,
            "A": {a: self.A[a].tolist() for a in self.actions},
            "b": {a: self.b[a].tolist() for a in self.actions},
            "scaler": None if scaler is None else scaler.to_dict(),
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        bandit = cls(
            actions=data["actions"],
            n_features=data["n_features"],
            alpha=data["alpha0"],
            alpha_min=data["alpha_min"],
            alpha_decay=data["alpha_decay"],
            reg=data["reg"],
            warmup_rounds=data["warmup_rounds"],
        )
        bandit.step = int(data["step"])
        bandit.pulls = {k: int(v) for k, v in data["pulls"].items()}
        bandit.A = {a: np.asarray(data["A"][a], dtype=float) for a in bandit.actions}
        bandit.b = {a: np.asarray(data["b"][a], dtype=float) for a in bandit.actions}
        scaler = FeatureScaler.from_dict(data.get("scaler"))
        return bandit, scaler


def offline_replay_from_logs(logs, policy_fn):
    """Unbiased offline evaluation from logged interaction events (Li et al., 2010).

    Each log item must contain 'context', 'action', and 'reward'. Only rounds where
    policy_fn(context) matches the logged action are retained.
    """
    matched_rewards = []
    for entry in logs:
        ctx = np.asarray(entry["context"], dtype=float)
        if policy_fn(ctx) == entry["action"]:
            matched_rewards.append(float(entry["reward"]))
    n_matched = len(matched_rewards)
    return {
        "matched": n_matched,
        "total": len(logs),
        "match_rate": n_matched / max(len(logs), 1),
        "mean_reward": float(np.mean(matched_rewards)) if matched_rewards else 0.0,
    }
