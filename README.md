# Adaptive RAG Assistant for Software Project Documentation
## Project 2: Make Your Tool Learn from Feedback

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)]()
[![Transformer](https://img.shields.io/badge/Embeddings-SentenceTransformers-orange.svg)]()
[![Learning](https://img.shields.io/badge/Learning-Contextual%20LinUCB-purple.svg)]()

> **Selected Topics in Software Engineering — Course Project 2**
>
> This project extends a Transformer-powered Adaptive Retrieval-Augmented Generation (RAG) assistant for FastAPI documentation. It adds a feedback-learning layer that chooses retrieval depth and decides when to abstain from answering unsupported questions.

---

## 👥 Group Members

| No. | Name | Student ID |
|---:|---|---|
| 1 | Hlina Girum | ATE/3417/14 |
| 2 | Mistre Solomon | ATE/2545/14 |
| 3 | Ruth Biniam | ATE/0179/14 |
| 4 | Yabsra Mesfin | ATE/1814/14 |
| 5 | Yosef Ahmedin | ATE/2719/14 |
| 6 | Zerubabel Mesfin | ATE/0211/14 |

## 🎥 Video Demonstration

**Video Link:** [Watch the project demonstration](https://drive.google.com/file/d/1QJ8Zr9oMCflrMMPErNk8kduk7RV3VFW3/view?usp=sharing)

---

## 1. Project Overview

Software documentation changes frequently, and developer questions vary in complexity. A fixed retrieval strategy is inefficient: retrieving too few document chunks can miss important context, while retrieving too many increases resource cost and may introduce irrelevant information. Answering unsupported or out-of-domain questions can also cause hallucinations.

This project builds on the original Adaptive RAG assistant and introduces a **contextual bandit learning framework**. The learner uses features extracted from each query to select one of four actions:

- **ABSTAIN (k=0):** decline to answer when the query is unanswerable or outside the supported documentation.
- **RETRIEVE_1 (k=1):** retrieve one chunk for focused factual questions.
- **RETRIEVE_3 (k=3):** retrieve three chunks for standard questions.
- **RETRIEVE_5 (k=5):** retrieve five chunks for complex or multi-concept questions.

The system is evaluated offline using labeled developer queries and simulated feedback.

## 2. Main Features

### Adaptive RAG pipeline (Project 1 foundation)
- Transformer-based dense semantic retrieval using `sentence-transformers/all-MiniLM-L6-v2`.
- BM25 lexical retrieval as a non-Transformer baseline.
- Adaptive query routing for direct answers, standard retrieval, multi-hop retrieval, and rejection.
- Document relevance grading, query rewriting, and answer-grounding verification.
- FastAPI documentation corpus covering routing, validation, dependency injection, security, middleware, background tasks, error handling, and testing.

### Feedback learning (Project 2)
- Four retrieval/refusal actions: `ABSTAIN`, `RETRIEVE_1`, `RETRIEVE_3`, and `RETRIEVE_5`.
- Five query-context features, including query length, out-of-domain indicators, multi-hop complexity, and code-synthesis indicators.
- Three learning algorithms: **epsilon-greedy**, **UCB1**, and **Contextual LinUCB**.
- Fixed retrieval policies (`k=1`, `k=3`, and `k=5`) used as comparison baselines.
- A reward function balancing answer correctness, retrieval cost, safe refusal, missed retrieval, and hallucination risk.
- Reward-hacking experiment and a helpfulness/coverage guardrail to detect agents that overuse refusal.

## 3. System Architecture

```mermaid
flowchart TD
    A[Developer Query] --> B[Query Feature Extractor]
    B --> C[Contextual Bandit Policy]
    C --> D{Select Action}
    D -->|ABSTAIN k=0| E[Safe Refusal]
    D -->|RETRIEVE k=1, 3, or 5| F[Adaptive RAG Retrieval]
    F --> G[Dense Transformer Retriever]
    G --> H[Relevance Grading and Grounded Answer]
    E --> I[Feedback / Reward Calculation]
    H --> I
    I --> J[Bandit Policy Update]
    J --> C
```

The Streamlit application also exposes the original assistant, the Project 1 held-out benchmark, the Project 2 bandit-learning results, and the indexed documentation corpus through separate tabs.

## 4. Reward Function and Learning

The reward signal is designed to balance helpfulness and resource efficiency:

\[
R(q,a)=\text{Utility}(q,a)-\text{Cost}(a)-\text{Penalty}(q,a)
\]

The implementation rewards safe abstention on unanswerable queries, rewards successful retrieval on answerable queries, and penalizes false refusal, retrieval misses, and attempts to answer unsupported queries.

The contextual learner uses a five-dimensional query feature vector:
1. Constant bias.
2. Normalized query length.
3. Out-of-domain indicator.
4. Multi-hop complexity indicator.
5. Code-synthesis indicator.

### Compared policies

| Policy | Description |
|---|---|
| Fixed k=1 | Always retrieves one chunk |
| Fixed k=3 | Always retrieves three chunks |
| Fixed k=5 | Always retrieves five chunks |
| Epsilon-Greedy | Balances random exploration and best-known action |
| UCB1 | Uses upper-confidence bounds to balance exploration and exploitation |
| Contextual LinUCB | Uses query features to select an action based on context |

## 5. Project 2 Results

The recorded experiment compares all six policies over three random seeds (`42`, `123`, and `999`), with 150 training interaction steps per seed.

| Policy | Mean held-out reward | Decision accuracy | Mean cumulative reward |
|---|---:|---:|---:|
| Fixed k=1 | 0.1560 ± 0.0000 | 56.0% | 32.90 ± 4.37 |
| Fixed k=3 | 0.2080 ± 0.0000 | 68.0% | 39.60 ± 5.03 |
| Fixed k=5 | 0.1160 ± 0.0000 | 72.0% | 29.77 ± 2.60 |
| Epsilon-Greedy | 0.1427 ± 0.0189 | 61.3% | 32.06 ± 1.68 |
| UCB1 | 0.1467 ± 0.0434 | 70.7% | 24.41 ± 0.89 |
| **Contextual LinUCB** | **0.6931 ± 0.0162** | **90.7%** | **90.93 ± 8.06** |

**Main result:** Contextual LinUCB achieved a mean held-out reward of `0.6931` and decision accuracy of `90.7%` in the recorded experiment. The best fixed baseline by mean held-out reward was fixed `k=3`, at `0.2080`.

Results are stored in `reports/project2_results.json`; the experiment report and generated figures are in `reports/PROJECT2_REPORT.md` and `reports/figures/`.

## 6. Reward-Hacking Analysis

The project demonstrates a reward-specification failure called the **Always Abstain / Lazy Agent** exploit. If false refusals are penalized too lightly while retrieval mistakes and costs are heavily penalized, an agent can maximize its reward by refusing answerable questions.

The project includes:
- `FlawedHackedRewardFunction`, which models the vulnerable reward design.
- `GuardedRewardFunction`, which increases the penalty for refusing answerable questions.
- A coverage guardrail that checks whether the agent answers at least 75% of answerable queries.

The experiment records the hacked-agent and guarded-agent guardrail results in `reports/project2_results.json`.

## 7. Installation and Running

### Requirements
- Python 3.10 or newer.
- `pip`.
- Internet access may be required the first time the sentence-transformer model is downloaded.
- A Gemini API key is optional. Without it, the project is configured to use its local/offline generation path.

### Install dependencies

From the project root directory:

```bash
python -m pip install -r requirements.txt
```

### Launch the Streamlit application

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit in your browser. The application contains four tabs:
1. Interactive Q&A Assistant.
2. Project 1: Held-Out Evaluation Benchmark.
3. Project 2: Bandit Feedback Learning.
4. Documentation Corpus.

### Run the tests

```bash
 python -m pytest tests/test_learning.py tests/test_reward_hacking.py
```

### Re-run the Project 2 bandit experiments

```bash
python scripts/run_project2_experiments.py
```

This runs the six policy comparisons across the three configured seeds, performs the reward-hacking/guardrail experiment, saves `reports/project2_results.json`, and generates Project 2 plots.

### Re-run the Project 1 retrieval benchmark

```bash
python scripts/run_evaluation.py
```

### Generate the failure-analysis report

Run the benchmark first, then execute:

```bash
python scripts/run_failure_analysis.py
```

The report is written to `reports/failure_analysis.md`.

### Optional environment variable

Copy `.env.example` to `.env` and add a Gemini API key if you intend to use the optional cloud generation integration:

```text
GEMINI_API_KEY=your_api_key_here
```

Do not commit real API keys or other secrets.

## 8. Repository Structure

```text
adaptive_rag_assistant_Project2/
├── README.md
├── Project2_Report.pdf
├── app.py
├── requirements.txt
├── .env.example
├── data/
│   ├── raw_docs/                 # FastAPI documentation source files
│   ├── processed/                # Processed document chunks
│   └── benchmarks/               # Development and held-out query sets
├── src/
│   ├── adaptive_rag/              # Routing, retrieval, grading, rewriting, verification
│   ├── baseline/                  # BM25 baseline
│   ├── evaluation/                # Retrieval evaluation and metrics
│   ├── learning/                  # Actions, features, reward, environment, bandits, experiments
│   ├── models/                    # Embeddings and answer generation
│   ├── config.py
│   └── data_loader.py
├── tests/                         # Unit and integration tests
├── scripts/                       # Evaluation, experiment, plotting, and report scripts
└── reports/
    ├── PROJECT2_REPORT.md
    ├── project2_results.json
    ├── benchmark_results.json
    ├── failure_analysis.md
    └── figures/                   # Generated evaluation and Project 2 plots
```

## 9. Important Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit user interface |
| `src/learning/actions.py` | Defines the action space and query feature extraction |
| `src/learning/bandits.py` | Fixed, epsilon-greedy, UCB1, and contextual LinUCB policies |
| `src/learning/reward.py` | Main reward calculation |
| `src/learning/reward_hacking.py` | Flawed reward and guarded reward implementations |
| `src/learning/environment.py` | Offline feedback environment |
| `src/learning/experiment.py` | Multi-seed policy evaluation |
| `scripts/run_project2_experiments.py` | Runs Project 2 experiments and generates results |
| `reports/PROJECT2_REPORT.md` | Detailed Project 2 methodology and discussion |
| `Project2_Report.pdf` | PDF project report |

---

## 10. Conclusion

This project extends a documentation-focused Adaptive RAG assistant with contextual decision learning. Rather than applying one fixed retrieval depth to every query, the learning layer uses query context and simulated feedback to choose between abstention and different retrieval depths. The experiments compare contextual and non-contextual bandit policies, while the reward-hacking analysis highlights why a learning system must be evaluated for both reward and user-facing helpfulness.

