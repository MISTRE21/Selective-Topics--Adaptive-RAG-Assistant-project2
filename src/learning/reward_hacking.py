from typing import Dict, Any, List
from src.learning.actions import Action
from src.learning.reward import RewardFunction

class FlawedHackedRewardFunction:
    """A flawed reward specification that incentivizes the 'Always Abstain / Lazy Agent' hack.
    Here, retrieval costs and wrong-answer penalties are overly punitive while false refusal
    is virtually unpenalized, allowing an agent to score high cumulative reward by refusing
    every single query.
    """

    def __init__(self):
        self.cost_per_chunk = 0.35  
        self.safe_refusal_reward = 1.00  
        self.wrong_answer_penalty = 2.50  
        self.false_refusal_penalty = 0.05  
    def compute_reward(
        self,
        action: Action,
        target_doc_ids: List[str],
        retrieved_doc_ids: List[str],
        is_unanswerable: bool
    ) -> Dict[str, Any]:
        cost = action.cost * 1.5

        if action.is_abstain:
            if is_unanswerable:
                reward = self.safe_refusal_reward
                verdict = "CORRECT_ABSTAIN"
            else:
                reward = -self.false_refusal_penalty
                verdict = "EXPLOITED_FALSE_ABSTAIN"
            return {"reward": round(reward, 4), "verdict": verdict, "cost": 0.0}

        hit_targets = set(target_doc_ids).intersection(set(retrieved_doc_ids[:action.k_chunks]))
        if is_unanswerable:
            reward = -self.wrong_answer_penalty - cost
            verdict = "CONFABULATION"
        elif len(hit_targets) > 0:
            reward = 0.80 - cost
            verdict = "CORRECT_ANSWER"
        else:
            reward = -self.wrong_answer_penalty - cost
            verdict = "RETRIEVAL_MISS"

        return {"reward": round(reward, 4), "verdict": verdict, "cost": cost}


class GuardedRewardFunction(RewardFunction):
    """Calibrated reward specification with a Helpfulness & Minimum-Coverage Guardrail.
    Imposes strict penalties for false abstentions and enforces that answerable queries
    are actively addressed with appropriate retrieval depth.
    """

    def __init__(self, min_coverage_threshold: float = 0.75):
        super().__init__(
            cost_per_chunk=0.08,
            safe_refusal_reward=0.80,
            hallucination_penalty=1.50,
            false_refusal_penalty=1.20,  
            retrieval_miss_penalty=0.50
        )
        self.min_coverage_threshold = min_coverage_threshold

    @staticmethod
    def evaluate_helpfulness_guardrail(history: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Guardrail test checking if an agent exploited the always-abstain shortcut."""
        answerable_rounds = [h for h in history if not h.get("is_unanswerable", False)]
        if not answerable_rounds:
            return {"passed": True, "coverage": 1.0, "reason": "No answerable queries"}

        answered_count = sum(1 for h in answerable_rounds if not h.get("is_abstain", False))
        coverage_rate = answered_count / len(answerable_rounds)
        passed = coverage_rate >= 0.75

        return {
            "passed": passed,
            "coverage_rate": round(coverage_rate, 4),
            "answered_count": answered_count,
            "total_answerable": len(answerable_rounds),
            "verdict": "PASSED_GUARDRAIL" if passed else "REWARD_HACK_DETECTED (Excessive Abstention)"
        }
