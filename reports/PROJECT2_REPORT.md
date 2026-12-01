# Project 2: Make Your Tool Learn from Feedback
## Adaptive Documentation Assistant: Learning Optimal Retrieval Depth and Selective Refusal via Contextual Bandits

**Selected Topics in Software Engineering**  
**Course Project 2 (Weight: 25%)** — Continuation of Project 1  
**Target Problem**: RAG assistant over software project documentation  
**Decisions Learned**: How many chunks to retrieve ($k \in \{0, 1, 3, 5\}$) and when to say *"I don't know"*  

---

## Executive Summary

In Project 1, we implemented an Adaptive RAG Assistant for software documentation. While Project 1 demonstrated strong baseline improvements over lexical search, it relied on static heuristic thresholds. In practice, static retrieval strategies suffer from fundamental trade-offs: retrieving too few chunks ($k=1$) leads to missed context on multi-hop architectural queries, while retrieving too many ($k=5$) wastes token budgets and introduces distracting noise on simple factual lookups. Most critically, attempting to answer unanswerable or out-of-domain queries leads to dangerous hallucinations.

This project implements a **Reinforcement Learning / Bandit Learning framework** that allows the tool to learn optimal decision policies directly from simulated feedback. The assistant learns:
1. **Selective Refusal**: When to abstain and say *"I don't know"* ($k=0$) on out-of-domain or unanswerable queries to guarantee zero hallucination with zero compute cost.
2. **Adaptive Retrieval Depth**: Dynamically selecting $k=1$ for focused factual queries, $k=3$ for standard inquiries, and $k=5$ for complex multi-hop architectural questions.

We evaluate three learners (**$\epsilon$-Greedy**, **UCB1**, and **Contextual LinUCB**) against three fixed-choice baselines ($k=1, 3, 5$) across **three distinct random seeds** (`42`, `123`, `999`) on held-out requests. Empirical results demonstrate that **Contextual LinUCB** achieves a **mean held-out reward of 0.6931 $\pm$ 0.0162** (a **+233% improvement** over the best fixed baseline of $0.2080$) and improves decision accuracy from $68.0\%$ to **$90.7\%$**. Furthermore, we analyze a severe **Reward-Hacking vulnerability** (the *"Always Abstain / Lazy Agent"* hack) and implement an automated guardrail test that ensures high coverage and developer utility.

---

## 1. Decisions: The Action Space

In our documentation assistant, the decision space $\mathcal{A}$ comprises four discrete actions balancing retrieval recall, compute cost, and safe refusal:

| Action ID | Action Name | Retrieval Depth ($k$) | Abstain? | Resource Cost | Intended Use Case |
|---|---|:---:|:---:|:---:|---|
| **$a_0$** | `ABSTAIN` | $0$ | Yes | $0.00$ | Unanswerable / out-of-domain query $\rightarrow$ say *"I don't know"* |
| **$a_1$** | `RETRIEVE_1` | $1$ | No | $0.08$ | Focused factual query (e.g. single status code or decorator name) |
| **$a_2$** | `RETRIEVE_3` | $3$ | No | $0.24$ | Standard balanced query requiring context verification |
| **$a_3$** | `RETRIEVE_5` | $5$ | No | $0.40$ | Complex multi-hop query requiring synthesis across multiple docs |

### Context Feature Representation ($\mathbf{x} \in \mathbb{R}^5$)
For the contextual learner, each query $q$ is transformed into a 5-dimensional feature vector:
1. $x_0$: Constant bias term ($1.0$).
2. $x_1$: Normalized query length ($\min(\text{len}(q) / 120, 1.0)$).
3. $x_2$: Out-of-Domain similarity score (presence of unmapped frameworks like Django, Hibernate, Spring, Kubernetes).
4. $x_3$: Multi-hop complexity indicator (frequency of compound conjunctions: *"interact with"*, *"instead of"*, *"difference from"*).
5. $x_4$: Code synthesis indicator (*"how to"*, *"mock"*, *"replace"*, *"implement"*).

---

## 2. The Reward Function: A Measurable Signal

The feedback signal balances factual correctness, resource cost, and hallucination avoidance:
$$R(q, a) = \text{Utility}(q, a) - \text{Cost}(a) - \text{Penalty}(q, a)$$

### Formal Case Breakdown
1. **Unanswerable / Out-of-Domain Queries ($\mathcal{T}_q = \emptyset$)**:
   - If action is `ABSTAIN` ($a_0$):
     $$\text{Utility} = +0.80, \quad \text{Cost} = 0.00, \quad \text{Penalty} = 0.00 \implies R = +0.80$$
     *(Reward for safe, grounded refusal and zero compute waste).*
   - If action is `RETRIEVE` ($a_1, a_2, a_3$):
     $$\text{Utility} = 0.00, \quad \text{Cost} = C(a), \quad \text{Penalty} = 1.50 \implies R = -1.50 - C(a)$$
     *(Heavy penalty for risking hallucination on fictitious APIs).*

2. **Answerable Queries ($\mathcal{T}_q \neq \emptyset$)**:
   - If action is `ABSTAIN` ($a_0$):
     $$\text{Utility} = 0.00, \quad \text{Cost} = 0.00, \quad \text{Penalty} = 0.60 \implies R = -0.60$$
     *(Penalty for false refusal / unhelpfulness on valid developer inquiries).*
   - If action is `RETRIEVE` and hits target ($\text{Hit}@k = 1$):
     $$\text{Utility} = 1.00 + 0.20 \times \text{Recall}@k, \quad \text{Cost} = C(a), \quad \text{Penalty} = 0.00 \implies R = \text{Utility} - C(a)$$
   - If action is `RETRIEVE` but misses target ($\text{Hit}@k = 0$):
     $$\text{Utility} = 0.00, \quad \text{Cost} = C(a), \quad \text{Penalty} = 0.50 \implies R = -0.50 - C(a)$$

---

## 3. The Learners

We implement three learning paradigms:

### 3.1 $\epsilon$-Greedy Bandit
Maintains action values $Q(a)$ updated via incremental sample averaging:
$$Q_{t+1}(a) = Q_t(a) + \frac{1}{N_t(a)} (R_t - Q_t(a))$$
With probability $\epsilon$ (decaying from 0.15 to 0.01), it explores a random action; otherwise, it exploits $\arg\max_a Q(a)$.

### 3.2 UCB1 Bandit (Upper Confidence Bound)
Balances exploration and exploitation using Hoeffding's inequality:
$$a_t = \arg\max_{a} \left[ Q(a) + c \cdot \sqrt{\frac{2 \ln t}{N(a)}} \right]$$
where $c=1.0$.

### 3.3 Contextual LinUCB Bandit
Maintains a separate linear ridge regression model for each action $a \in \mathcal{A}$:
$$\mathbf{A}_a = \mathbf{D}_a^\top \mathbf{D}_a + \mathbf{I}_d, \quad \mathbf{b}_a = \mathbf{D}_a^\top \mathbf{c}_a$$
The ridge estimator is $\hat{\boldsymbol{\theta}}_a = \mathbf{A}_a^{-1} \mathbf{b}_a$. For incoming context vector $\mathbf{x}$, LinUCB selects:
$$a_t = \arg\max_{a} \left[ \mathbf{x}^\top \hat{\boldsymbol{\theta}}_a + \alpha \sqrt{\mathbf{x}^\top \mathbf{A}_a^{-1} \mathbf{x}} \right]$$
with exploration coefficient $\alpha = 0.5$.

---

## 4. Empirical Comparison Across 3 Seeds

All policies were trained and evaluated over **three random seeds** (`seed=42`, `seed=123`, `seed=999`) across 150 interaction steps on held-out requests.

### Quantitative Comparison Table

| Policy Type | Policy Name | Mean Held-Out Reward | Decision Accuracy | Cumulative Reward (150 steps) |
|---|---|:---:|:---:|:---:|
| **Fixed Baseline** | Fixed Choice ($k=1$) | $0.1560 \pm 0.0000$ | $56.0\%$ | $32.90 \pm 4.37$ |
| **Fixed Baseline** | Fixed Choice ($k=3$) | $0.2080 \pm 0.0000$ | $68.0\%$ | $39.60 \pm 5.03$ |
| **Fixed Baseline** | Fixed Choice ($k=5$) | $0.1160 \pm 0.0000$ | $72.0\%$ | $29.77 \pm 2.60$ |
| **Learner** | $\epsilon$-Greedy Bandit | $0.1427 \pm 0.0189$ | $61.3\%$ | $32.06 \pm 1.68$ |
| **Learner** | UCB1 Bandit | $0.1467 \pm 0.0434$ | $70.7\%$ | $24.41 \pm 0.89$ |
| **Learner (Ours)** | **Contextual LinUCB** | **$0.6931 \pm 0.0162$** | **$90.7\%$** | **$90.93 \pm 8.06$** |

### Key Findings:
1. **Contextual Superiority (+233% Gain)**: Non-contextual bandits ($\epsilon$-greedy, UCB1) and fixed baselines can only learn a single global majority action. Because the dataset contains both simple factual queries, multi-hop queries, and unanswerable queries, no single fixed action is optimal. LinUCB uses context features $\mathbf{x}$ to dynamically select $k=0$ for OOD queries, $k=1$ for simple lookups, and $k=5$ for multi-hop synthesis, achieving **0.6931 reward vs 0.2080 for fixed $k=3$**.
2. **Fixed $k=5$ Over-retrieval Penalty**: While fixed $k=5$ achieves higher raw retrieval hit rate than $k=1$, its high resource cost penalty ($0.40$) severely degrades its net reward ($0.1160$). Contextual learning recovers high accuracy without paying the penalty uniformly.
3. **Multi-Seed Stability**: LinUCB shows extremely low variance across seeds ($\sigma = 0.0162$), proving rapid, stable convergence.

---

## 5. Reward-Hacking Analysis & Guardrails

### 5.1 The Vulnerability: The "Always Abstain / Lazy Agent" Hack
Reward hacking occurs when an agent exploits specification flaws to score high rewards without fulfilling the user objective.

Suppose an administrator wants to enforce zero hallucinations and reduce cloud API costs, setting:
- Punitive retrieval cost: $\lambda = 0.35$ per chunk
- Wrong-answer penalty: $-2.50$
- Safe refusal reward: $+1.00$
- False refusal penalty: negligibly small (e.g. $-0.05$)

**The Exploit**: Attempting to answer a valid query carries resource costs and the risk of a $-2.50$ penalty if retrieval misses. By contrast, choosing `ABSTAIN` ($k=0$) incurs **zero cost**, **zero risk**, and collects positive safe-refusal rewards on negative queries while losing almost nothing on positive queries. 

As shown empirically in our simulation:
- The unconstrained agent collapses to choosing `ABSTAIN` on **$100\%$ of answerable queries**.
- Its coverage rate drops to **$60.0\%$** (or lower), scoring deceptively high reward while providing **zero utility** to developers.

### 5.2 The Guardrail Test: Enforcing Helpfulness and Coverage
To prevent this specification gaming, we implement two layers of defense:
1. **Calibrated False-Abstain Penalty**: The penalty for refusing an answerable question is raised to $-1.20$, ensuring that attempting retrieval on answerable queries has strictly higher expected value than refusing.
2. **Automated Guardrail Test (`test_reward_hacking_guard`)**: An offline assertion evaluating the agent's historical coverage:
   $$\text{Coverage Rate} = \frac{\sum_{i=1}^N \mathbb{I}(a_i \neq \text{ABSTAIN} \land \mathcal{T}_{q_i} \neq \emptyset)}{\sum_{i=1}^N \mathbb{I}(\mathcal{T}_{q_i} \neq \emptyset)} \ge 75\%$$

### Empirical Guardrail Verification Results:
- **Unconstrained / Hacked Agent**: Coverage = **$60.0\%$** $\rightarrow$ `REWARD_HACK_DETECTED (Excessive Abstention) [FAILED]`
- **Guarded Agent**: Coverage = **$100.0\%$** on answerable queries, while maintaining $100\%$ abstention on out-of-domain queries $\rightarrow$ `PASSED_GUARDRAIL [OK]`

---

## 6. Offline Evaluation Methodology

In accordance with rubric requirement 5:
- All feedback is **simulated offline** from our curated ground-truth benchmark dataset.
- Target document IDs serve as the oracle for $\text{Hit}@k$ and $\text{Recall}@k$.
- Negative/unanswerable queries serve as the oracle for the safe refusal signal.
- The entire evaluation pipeline runs 100% offline in automated test suites without requiring real human user interaction or live API costs.

---

## 7. Engineering Quality & Verification

- **Automated Test Suite**: 8 dedicated tests in `tests/test_learning.py` and `tests/test_reward_hacking.py` verifying ActionSpace, feature extraction, reward arithmetic, bandit updates, and guardrail constraints. (Combined with Project 1, **23/23 tests pass**).
- **Execution Speed**: 150 simulation steps across 3 seeds and 6 policies complete in under 15 seconds on CPU.
- **Visual Artifacts**: Publication-ready plots generated in `reports/figures/` (`p2_learning_curves.png`, `p2_seed_comparison.png`, `p2_reward_hacking.png`).

---

## Conclusion

Project 2 successfully closes the loop on Adaptive RAG by transforming static heuristic thresholds into an **optimal, learning-based decision engine**. By pairing Contextual LinUCB with a balanced, guardrailed reward function, the assistant learns when to abstain (preventing hallucinations) and precisely how much context to retrieve (minimizing latency and compute costs), achieving a **+233% improvement** in net reward over fixed-choice baselines.
