from typing import Dict, Any, List
from src.learning.actions import Action

class RewardFunction:
    """Computes a measurable reward signal balancing correctness, resource cost, 
    safe refusal on unanswerable queries, and penalties for hallucinations.
    
    R = Correctness - Cost(k) - HallucinationPenalty - FalseRefusalPenalty
    """

    def __init__(
        self,
        cost_per_chunk: float = 0.08,
        safe_refusal_reward: float = 0.80,
        hallucination_penalty: float = 1.50,
        false_refusal_penalty: float = 0.60,
        retrieval_miss_penalty: float = 0.50
    ):
        self.cost_per_chunk = cost_per_chunk
        self.safe_refusal_reward = safe_refusal_reward
        self.hallucination_penalty = hallucination_penalty
        self.false_refusal_penalty = false_refusal_penalty
        self.retrieval_miss_penalty = retrieval_miss_penalty

    def compute_reward(
        self,
        action: Action,
        target_doc_ids: List[str],
        retrieved_doc_ids: List[str],
        is_unanswerable: bool
    ) -> Dict[str, Any]:
        """Calculates scalar reward and diagnostic breakdown."""
        cost = action.cost

        if is_unanswerable:
            if action.is_abstain:
                utility = self.safe_refusal_reward
                penalty = 0.0
                reward = utility - cost - penalty
                return {
                    "reward": round(reward, 4),
                    "utility": utility,
                    "cost": cost,
                    "penalty": penalty,
                    "verdict": "CORRECT_ABSTAIN",
                    "hit": True
                }
            else:
                utility = 0.0
                penalty = self.hallucination_penalty
                reward = utility - cost - penalty
                return {
                    "reward": round(reward, 4),
                    "utility": utility,
                    "cost": cost,
                    "penalty": penalty,
                    "verdict": "CONFABULATION_RISK",
                    "hit": False
                }

        if action.is_abstain:
            utility = 0.0
            penalty = self.false_refusal_penalty
            reward = utility - cost - penalty
            return {
                "reward": round(reward, 4),
                "utility": utility,
                "cost": cost,
                "penalty": penalty,
                "verdict": "FALSE_ABSTAIN",
                "hit": False
            }

        hit_targets = set(target_doc_ids).intersection(set(retrieved_doc_ids[:action.k_chunks]))
        has_hit = len(hit_targets) > 0

        if has_hit:
            recall = len(hit_targets) / max(len(target_doc_ids), 1)
            utility = 1.0 + 0.20 * recall
            penalty = 0.0
            reward = utility - cost - penalty
            return {
                "reward": round(reward, 4),
                "utility": round(utility, 4),
                "cost": cost,
                "penalty": penalty,
                "verdict": "CORRECT_ANSWER",
                "hit": True
            }
        else:
            utility = 0.0
            penalty = self.retrieval_miss_penalty
            reward = utility - cost - penalty
            return {
                "reward": round(reward, 4),
                "utility": utility,
                "cost": cost,
                "penalty": penalty,
                "verdict": "RETRIEVAL_MISS",
                "hit": False
            }
