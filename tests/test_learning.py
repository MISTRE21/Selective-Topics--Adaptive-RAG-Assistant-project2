import pytest
import numpy as np
from src.learning.actions import ActionSpace, Action, QueryFeatureExtractor
from src.learning.reward import RewardFunction
from src.learning.bandits import EpsilonGreedyBandit, UCB1Bandit, ContextualLinUCBBandit, FixedPolicy

def test_action_space():
    assert ActionSpace.num_actions() == 4
    a0 = ActionSpace.get(0)
    assert a0.name == "ABSTAIN"
    assert a0.is_abstain is True
    assert a0.cost == 0.0

    a2 = ActionSpace.get(2)
    assert a2.name == "RETRIEVE_3"
    assert a2.k_chunks == 3
    assert a2.cost == 0.24

def test_feature_extractor():
    fe = QueryFeatureExtractor()
    features = fe.extract_features("How do I configure Hibernate entities in FastAPI?")
    assert len(features) == QueryFeatureExtractor.FEATURE_DIM
    assert features[0] == 1.0  
    assert features[2] == 1.0 

    features_normal = fe.extract_features("What is the status_code parameter?")
    assert features_normal[2] == 0.0 

def test_reward_function_unanswerable():
    rf = RewardFunction()
    a_abstain = ActionSpace.get(0)
    a_retrieve3 = ActionSpace.get(2)

    res_abstain = rf.compute_reward(a_abstain, target_doc_ids=[], retrieved_doc_ids=[], is_unanswerable=True)
    assert res_abstain["verdict"] == "CORRECT_ABSTAIN"
    assert res_abstain["reward"] == 0.80

    res_ret3 = rf.compute_reward(a_retrieve3, target_doc_ids=[], retrieved_doc_ids=["doc1"], is_unanswerable=True)
    assert res_ret3["verdict"] == "CONFABULATION_RISK"
    assert res_ret3["reward"] < 0

def test_reward_function_answerable():
    rf = RewardFunction()
    a_abstain = ActionSpace.get(0)
    a_retrieve1 = ActionSpace.get(1)

    res_false_abstain = rf.compute_reward(a_abstain, target_doc_ids=["doc_target"], retrieved_doc_ids=[], is_unanswerable=False)
    assert res_false_abstain["verdict"] == "FALSE_ABSTAIN"
    assert res_false_abstain["reward"] == -0.60

    res_hit = rf.compute_reward(a_retrieve1, target_doc_ids=["doc_target"], retrieved_doc_ids=["doc_target"], is_unanswerable=False)
    assert res_hit["verdict"] == "CORRECT_ANSWER"
    assert res_hit["reward"] > 0.80

def test_epsilon_greedy_bandit():
    bandit = EpsilonGreedyBandit(num_actions=4, epsilon=0.0, seed=42)
    a = bandit.select_action()
    bandit.update(a, reward=2.0)
    assert bandit.q_values[a] == 2.0
    assert bandit.select_action() == a

def test_linucb_bandit():
    bandit = ContextualLinUCBBandit(num_actions=4, feature_dim=5, alpha=0.5, seed=42)
    ctx = np.array([1.0, 0.2, 0.0, 0.1, 0.5])
    a = bandit.select_action(ctx)
    assert a in range(4)
    bandit.update(a, reward=1.0, context=ctx)
    assert bandit.action_counts[a] == 1
