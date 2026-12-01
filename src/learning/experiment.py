from pathlib import Path
from typing import List, Dict, Any, Tuple
import json
import numpy as np

from src.data_loader import Chunk
from src.adaptive_rag.retriever import DenseRetriever
from src.learning.actions import ActionSpace, Action, QueryFeatureExtractor
from src.learning.reward import RewardFunction
from src.learning.environment import OfflineRAGEnvironment
from src.learning.bandits import (
    BaseBandit, FixedPolicy, EpsilonGreedyBandit, UCB1Bandit, ContextualLinUCBBandit
)

class ExperimentRunner:
    """Orchestrates multi-seed comparative evaluations against fixed baselines on held-out requests."""

    SEEDS = [42, 123, 999]

    def __init__(self, chunks: List[Chunk], test_data_path: Path):
        self.chunks = chunks
        self.test_data = json.loads(Path(test_data_path).read_text(encoding="utf-8"))
        self.retriever = DenseRetriever(chunks)
        self.reward_fn = RewardFunction()
        self.env = OfflineRAGEnvironment(chunks=chunks, retriever=self.retriever, reward_fn=self.reward_fn)

    def run_policy_on_seed(self, policy: BaseBandit, seed: int, steps: int = 150) -> Dict[str, Any]:
        rng = np.random.default_rng(seed)
        policy.reset(seed)

        rewards = []
        action_history = []
        detailed_history = []

        for t in range(steps):
            idx = int(rng.integers(0, len(self.test_data)))
            query_item = self.test_data[idx]
            query = query_item["query"]
            context = self.env.get_features(query)

            action_id = policy.select_action(context)
            action = ActionSpace.get(action_id)

            reward, info = self.env.step(query_item, action)

            policy.update(action_id, reward, context)

            rewards.append(reward)
            action_history.append(action_id)
            info["is_abstain"] = action.is_abstain
            info["is_unanswerable"] = (len(query_item.get("relevant_doc_ids", [])) == 0)
            detailed_history.append(info)

        held_out_rewards = []
        held_out_actions = []
        correct_count = 0

        for item in self.test_data:
            context = self.env.get_features(item["query"])
            if isinstance(policy, EpsilonGreedyBandit):
                eval_action_id = int(np.argmax(policy.q_values))
            elif isinstance(policy, UCB1Bandit):
                eval_action_id = int(np.argmax(policy.q_values))
            elif isinstance(policy, ContextualLinUCBBandit):
                x = context.reshape(-1, 1)
                p_vals = [float(x.T @ (np.linalg.inv(policy.A[a]) @ policy.b[a])) for a in range(policy.num_actions)]
                eval_action_id = int(np.argmax(p_vals))
            else:
                eval_action_id = policy.select_action(context)

            action = ActionSpace.get(eval_action_id)
            reward, info = self.env.step(item, action)
            held_out_rewards.append(reward)
            held_out_actions.append(eval_action_id)
            if info.get("hit", False):
                correct_count += 1

        cum_rewards = np.cumsum(rewards).tolist()

        return {
            "seed": seed,
            "rewards": rewards,
            "cumulative_rewards": cum_rewards,
            "final_cumulative_reward": round(float(cum_rewards[-1]), 4),
            "mean_step_reward": round(float(np.mean(rewards)), 4),
            "action_distribution": [int(np.sum(np.array(action_history) == a)) for a in range(ActionSpace.num_actions())],
            "held_out_mean_reward": round(float(np.mean(held_out_rewards)), 4),
            "held_out_accuracy": round(float(correct_count / len(self.test_data)), 4),
            "held_out_actions": held_out_actions,
            "history": detailed_history
        }

    def run_all_comparisons(self, steps_per_seed: int = 150) -> Dict[str, Any]:
        policies_to_test = {
            "Fixed_k1": lambda s: FixedPolicy(fixed_action_id=1),
            "Fixed_k3": lambda s: FixedPolicy(fixed_action_id=2),
            "Fixed_k5": lambda s: FixedPolicy(fixed_action_id=3),
            "EpsilonGreedy": lambda s: EpsilonGreedyBandit(num_actions=ActionSpace.num_actions(), epsilon=0.15, seed=s),
            "UCB1": lambda s: UCB1Bandit(num_actions=ActionSpace.num_actions(), c=1.0, seed=s),
            "ContextualLinUCB": lambda s: ContextualLinUCBBandit(
                num_actions=ActionSpace.num_actions(),
                feature_dim=QueryFeatureExtractor.FEATURE_DIM,
                alpha=0.5,
                seed=s
            ),
        }

        all_results = {}

        for p_name, p_factory in policies_to_test.items():
            seed_runs = []
            for seed in self.SEEDS:
                policy_instance = p_factory(seed)
                run_res = self.run_policy_on_seed(policy_instance, seed=seed, steps=steps_per_seed)
                seed_runs.append(run_res)

            held_out_rewards = [r["held_out_mean_reward"] for r in seed_runs]
            held_out_accs = [r["held_out_accuracy"] for r in seed_runs]
            cum_rewards = [r["final_cumulative_reward"] for r in seed_runs]

            curves = np.array([r["cumulative_rewards"] for r in seed_runs])
            mean_curve = np.mean(curves, axis=0).tolist()
            std_curve = np.std(curves, axis=0).tolist()

            all_results[p_name] = {
                "mean_held_out_reward": round(float(np.mean(held_out_rewards)), 4),
                "std_held_out_reward": round(float(np.std(held_out_rewards)), 4),
                "mean_accuracy": round(float(np.mean(held_out_accs)), 4),
                "std_accuracy": round(float(np.std(held_out_accs)), 4),
                "mean_cumulative_reward": round(float(np.mean(cum_rewards)), 4),
                "std_cumulative_reward": round(float(np.std(cum_rewards)), 4),
                "learning_curve_mean": mean_curve,
                "learning_curve_std": std_curve,
                "seed_runs": seed_runs
            }

        return all_results
