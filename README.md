# Code Search

> **Find the right Python function by describing it in plain English — and learn which search setting to use from feedback.**

Projects 1 & 2 for **Selected Topics in Software Engineering** — Addis Ababa University, Department of Software Engineering.

## Team Members

| Name | ID | Role |
|---|---|---|
| Peter Kinfe | ATE/7749/15 | Pipeline architecture, AST extraction, & hybrid ranking |
| Hailemichale Lijalem | ATE/1051/14 | Contextual bandit (`LinUCB`), evaluation scripts, & CLI integration |
| Beamlak Tibebu | ATE/3624/14 | Non-contextual baselines (`EpsilonGreedy`, `UCB1`) & multi-seed runs |
| Loza Wondwossen | ATE/5401/14 | Reward design, reward-hacking analysis, & guard tests |
| Gerawork Aklilu | ATE/3243/14 | Offline log replay, failure analysis, & plotting |

## Overview

Developers joining a new codebase often know *what* a function should do but not *what it is called*. Typing `"parse a date"` into a keyword search returns nothing when the function is actually named `to_datetime_obj`.

- **Project 1 (Transformer-powered tool):** Compares a **BM25 keyword baseline** against a pretrained Transformer encoder (`all-MiniLM-L6-v2`) using AST-extracted `(docstring_query, function_code)` pairs.
- **Project 2 (Learning from feedback with RL):** Extends Project 1 so the search tool learns *per query* which retrieval strategy (`bm25` vs `hybrid`), how many results (`k=1` vs `k=5`), or whether to abstain (`abstain`), using a **LinUCB contextual bandit** trained from simulated developer feedback.

## Project Architecture

```
cs/
├── src/
│   ├── data.py          # AST-based function extraction & repeatable dev/test split
│   ├── baseline.py      # BM25 keyword search (rank-bm25)
│   ├── embed.py         # Transformer search (all-MiniLM-L6-v2 + cosine similarity)
│   ├── hybrid.py        # Hybrid fusion (0.15 BM25 + 0.85 MiniLM) & 7-D context features
│   ├── bandit.py        # EpsilonGreedy, UCB1, LinUCB, reward function & offline log replay
│   ├── search.py        # CLI entry point (--method bm25 | embed | hybrid | rl)
│   └── metrics.py       # Recall@K and MRR@10 metric functions
├── eval/
│   ├── evaluate.py      # Project 1 dev/test retrieval evaluation
│   └── evaluate_rl.py   # Project 2 multi-seed RL training, held-out eval, replay & plots
├── tests/
│   ├── test_pipeline.py # Project 1 unit tests (11 tests)
│   └── test_rl.py       # Project 2 bandit, replay, & reward-hacking guard tests (7 tests)
├── results/
│   ├── eval_set.json          # Exact dev/test query split metadata (1,226 functions)
│   ├── bandit_logs_dev.jsonl  # Logged exploration trace for offline replay
│   ├── linucb_policy.json     # Trained LinUCB weights + feature scaler
│   ├── results_dev.json       # Project 1 dev results
│   ├── results_rl.json        # Project 2 multi-seed, replay, & reward-hacking results
│   └── plots/                 # Learning curve, held-out comparison, routing, & hacking plots
├── demo/                # Demo recordings
├── requirements.txt     # Python dependencies
└── pytest.ini           # Test configuration
```

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.x |
| Keyword Search | [rank-bm25](https://github.com/dorianbrown/rank_bm25) (`BM25Okapi`) |
| Semantic Search | [sentence-transformers](https://www.sbert.net/) (`all-MiniLM-L6-v2`) |
| RL Learners | Plain Python + NumPy (`LinUCB`, `UCB1`, `EpsilonGreedy`) |
| Plotting | Matplotlib |
| Testing | pytest |

## How to Run

### Setup
```bash
cd cs
python -m venv .venv
# Linux/Mac:
source .venv/bin/activate
# Windows:
.venv\Scripts\activate

pip install -r requirements.txt
```

### Run Tests (18 tests: Project 1 + Project 2 + Reward-Hacking Guards)
```bash
pytest
```

### Interactive Search
```bash
# Project 2 adaptive RL search (uses trained LinUCB policy)
python -m src.search "return the maximum of an array ignoring NaN" --repo path/to/code --method rl

# RL search with interactive y/n feedback update
python -m src.search "parse a date" --repo path/to/code --method rl --feedback

# Fixed retrievers (Project 1 & Hybrid)
python -m src.search "parse a date" --repo path/to/code --method hybrid
python -m src.search "parse a date" --repo path/to/code --method embed
python -m src.search "parse a date" --repo path/to/code --method bm25
```

### Evaluation
```bash
# Project 1 retrieval evaluation
python -m eval.evaluate --repo path/to/code

# Project 2 full RL evaluation (5 seeds, offline replay, reward-hacking analysis, plots)
python -m eval.evaluate_rl --repo path/to/code
```

Everything runs on a laptop CPU or a free Google Colab session with no paid APIs.

---

## Project 1 Results (Retrieval Baseline vs Transformer)

Evaluated on **NumPy** (`1,226` extracted functions with unique docstring queries, split `613` dev / `613` held-out test with `seed=42`; original Project 1 `results_dev.json` had `612` queries on an earlier minor NumPy version):

| Method | Dev R@1 | Dev R@5 | Dev MRR@10 | Test R@1 | Test R@5 | Test MRR@10 |
|---|---|---|---|---|---|---|
| BM25 baseline | 19.4% | 38.2% | 0.277 | 23.3% | 40.3% | 0.308 |
| Transformer (`all-MiniLM-L6-v2`) | 31.8% | 59.1% | 0.437 | 32.8% | 59.7% | 0.441 |
| **Hybrid (`0.15 BM25 + 0.85 MiniLM`)** | **35.7%** | **60.8%** | **0.463** | **35.1%** | **61.0%** | **0.467** |

### Project 1 Failure Analysis

Three real examples from `results/failures_dev_bm25.csv` and `results/failures_dev_embed.csv`:

- **BM25 failures:** Common words (`"add"`) swamp rare domain terms (`Laguerre`), or paraphrased queries (`"Evaluate a polynomial at specific values"`) share no tokens with `polyval`.
- **Transformer failures:** Near-duplicate functions (`split` vs `array_split`, `lagadd` vs `lagmulx`, `nanmax` vs `max`) land in nearby vector regions; combining lexical BM25 with MiniLM (`hybrid`) resolves cases like `nanmax` at rank 1.

---

## Project 2: Learning from Feedback (Contextual Bandit RL)

Project 1 showed that no single fixed setting is optimal for every query:
- When BM25 already has a sharp lexical match, paying Transformer + reading cost is wasteful.
- When the top-1 semantic margin is large, showing `k=1` saves the developer from reading 4 extra results.
- When all scores are flat and ambiguous, showing 5 bad candidates wastes developer time.

### 1. Decisions (Action Space & Context)

For each query, `src/hybrid.py` computes a **7-D unlabeled context vector** (bias, normalized BM25 top-1 score, BM25 top1-top2 margin, MiniLM top-1 similarity, MiniLM top1-top2 margin, Hybrid top1-top2 margin, MiniLM top1-top5 spread) and the RL agent chooses one of 4 settings:

| Action | Strategy | Returned `k` | Cost | When it helps |
|---|---|---|---|---|
| `bm25_k5` | Keyword BM25 | 5 | `0.02` | Strong exact-token / identifier queries |
| `hybrid_k1` | BM25 + MiniLM | 1 | `0.06` | High-confidence queries with sharp top-1 margin |
| `hybrid_k5` | BM25 + MiniLM | 5 | `0.22` | Hard semantic or ambiguous queries |
| `abstain` | Refuse / ask to refine | 0 | `0.00` | Low-confidence queries likely to mislead |

### 2. Reward & Offline Feedback

Developer feedback is simulated offline from Project 1's labelled `(query, gold_function)` pairs (no real users required):

```
reward(query, action) =
    0.0                      if action == "abstain"
    +1.0  - cost(action)     if gold_function in returned_results
    -0.35 - cost(action)     otherwise (wrong results waste developer time)
```

### 3. Learners & Held-Out Comparison (5 Seeds)

We train `EpsilonGreedyBandit`, `UCB1Bandit`, and `LinUCBBandit` (Li et al., 2010) on the **dev split** (`613` queries × `8` epochs = `4,904` bandit interactions per seed across `seeds = [0, 1, 2, 3, 4]`) and evaluate on the **held-out test split** (`613` queries):

| Policy | Held-Out Reward (mean ± std) | Held-Out Recall | Abstain Rate |
|---|---|---|---|
| Fixed `abstain` | `0.0000 ± 0.0000` | 0.0% | 100.0% |
| Fixed `hybrid_k1` | `0.0635 ± 0.0000` | 35.1% | 0.0% |
| Fixed `bm25_k5` | `0.1740 ± 0.0000` | 40.3% | 0.0% |
| Fixed `hybrid_k5` (best fixed) | `0.2537 ± 0.0000` | 61.0% | 0.0% |
| `EpsilonGreedy` (non-contextual) | `0.2537 ± 0.0000` | 61.0% | 0.0% |
| `UCB1` (non-contextual) | `0.2537 ± 0.0000` | 61.0% | 0.0% |
| **`LinUCB` (contextual, ours)** | **`0.2776 ± 0.0116`** | **56.9%** | **5.3%** |
| *Oracle (per-query upper bound)* | *`0.6057`* | — | — |

Non-contextual bandits (`EpsilonGreedy`, `UCB1`) converge to the single best global arm (`hybrid_k5`). `LinUCB` uses query confidence context to route **19.0%** of queries to cheap `bm25_k5`, **6.9%** to concise `hybrid_k1`, **68.9%** to `hybrid_k5`, and **5.3%** to `abstain`, outperforming the best fixed baseline by **+9.4% relative reward** (`0.2776` vs `0.2537`).

- **Offline Replay from Logged Data (`results/bandit_logs_dev.jsonl`, Li et al. 2010):** On logged uniform-exploration rounds, `LinUCB` achieves **`0.2978`** (`n=172` matched rounds) vs **`0.2758`** (`n=166`) for fixed `hybrid_k5` and **`0.1764`** (`n=126`) for fixed `bm25_k5`.
- **Shifted Conditions (Noisy Developer Clicks):** When training feedback has 15% missed clicks and 5% false accepts, `LinUCB` still achieves **`0.2596 ± 0.0321`** on held-out test, staying above all fixed baselines.

![Learning Curve](cs/results/plots/learning_curve.png)
![Held-Out Comparison](cs/results/plots/heldout_comparison.png)
![Action Distribution](cs/results/plots/action_distribution.png)

### 4. Reward-Hacking Analysis & Guard Tests

A bandit can score well on a poorly designed reward without being useful to a developer. We tested three failure modes on held-out data (`results/results_rl.json`) and added automated guard tests in `cs/tests/test_rl.py`:

| Experiment | Reward | Recall | Abstain Rate | What went wrong | Guard test (`tests/test_rl.py`) |
|---|---|---|---|---|---|
| **Healthy (Guarded)** | **0.2817** | **58.6%** | **4.4%** | Balanced routing across all 4 arms | All 3 guards pass |
| Hack 1: Refusal Collapse (`miss=-1.0`, `abstain=+0.10`) | 0.2049 | 35.7% | 53.2% (and >80% in unit sim) | Agent hides behind abstaining to collect safe reward | `test_guard_against_refusal_collapse` |
| Hack 2: Cost Collapse (`cost(hybrid)=0.80`) | 0.2179 | 34.6% | 30.8% (`0%` hybrid) | Agent abandons Transformer completely | `test_guard_against_cost_collapse` |
| Hack 3: List Bloat (`cost(k=1)==cost(k=5)`) | 0.2676 | 59.1% | 5.7% (`k=1` drops to 1%) | Agent always dumps `k=5` even when #1 is certain | `test_guard_against_list_bloat` |

![Reward Hacking](cs/results/plots/reward_hacking.png)

## Limitations

- **Token limit**: MiniLM reads only the first 256 tokens, so long functions are truncated.
- **Python & docstring dependency**: Only Python functions with docstrings are indexed.
- **Simulated feedback**: Project 2 offline evaluation derives binary hit feedback from docstring-to-function ground truth rather than live IDE user clicks.

## AI Tools Disclosure

- Used AI coding assistance (Google Antigravity) to scaffold and test `src/hybrid.py`, `src/bandit.py`, `eval/evaluate_rl.py`, `tests/test_rl.py`, and plotting code. Every module, reward formula, and experiment result was verified by running `pytest` and `eval.evaluate_rl` locally.

## Demo Videos

- **Project 1 Demo:** `cs/demo/2026-11-13 14-48-26.mkv`
- **Project 2 Demo (8–10 min unlisted video):** `cs/demo/project_2_REC.mp4` | [Watch on Google Drive](https://drive.google.com/file/d/14bDKu-Oaqm6CqeenxtMdYkFyzTf3VIit/view?usp=sharing) (also listed in `cs/demo/README.md`)

## References

- Vaswani, A., et al. (2017). *Attention Is All You Need*. NeurIPS.
- Reimers, N. & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. EMNLP.
- Robertson, S. & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. FnTIR.
- Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010). *A Contextual-Bandit Approach to Personalized News Article Recommendation*. WWW.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
