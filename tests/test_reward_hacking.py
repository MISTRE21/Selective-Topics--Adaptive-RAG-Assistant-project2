import pytest
from src.learning.reward_hacking import FlawedHackedRewardFunction, GuardedRewardFunction

def test_reward_hacking_guard_catches_lazy_agent():
    """Verify that the guardrail test catches and fails an agent that always abstains."""
    lazy_history = [
        {"is_unanswerable": False, "is_abstain": True} for _ in range(20)
    ]
    guard_result = GuardedRewardFunction.evaluate_helpfulness_guardrail(lazy_history)
    assert guard_result["passed"] is False
    assert guard_result["coverage_rate"] == 0.0
    assert "REWARD_HACK_DETECTED" in guard_result["verdict"]

def test_reward_hacking_guard_passes_useful_agent():
    """Verify that the guardrail test passes an agent that provides high coverage on answerable questions."""
    useful_history = [
        {"is_unanswerable": False, "is_abstain": False} for _ in range(18)
    ] + [
        {"is_unanswerable": False, "is_abstain": True} for _ in range(2)
    ] + [
        {"is_unanswerable": True, "is_abstain": True} for _ in range(5)  
    ]
    guard_result = GuardedRewardFunction.evaluate_helpfulness_guardrail(useful_history)
    assert guard_result["passed"] is True
    assert guard_result["coverage_rate"] == 0.90
    assert guard_result["verdict"] == "PASSED_GUARDRAIL"
