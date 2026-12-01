import numpy as np
from typing import Dict, Any, List, Optional
from src.learning.actions import Action, ActionSpace

class BaseBandit:
    """Abstract base class for bandit decision policies."""
    def __init__(self, num_actions: int, seed: Optional[int] = None):
        self.num_actions = num_actions
        self.rng = np.random.default_rng(seed)
        self.action_counts = np.zeros(num_actions, dtype=int)
        self.total_steps = 0

    def select_action(self, context: Optional[np.ndarray] = None) -> int:
        raise NotImplementedError

    def update(self, action_id: int, reward: float, context: Optional[np.ndarray] = None):
        raise NotImplementedError

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.action_counts = np.zeros(self.num_actions, dtype=int)
        self.total_steps = 0


class FixedPolicy(BaseBandit):
    """Control baseline that always selects a fixed action (e.g. fixed k=1, 3, or 5)."""
    def __init__(self, fixed_action_id: int):
        super().__init__(num_actions=ActionSpace.num_actions())
        self.fixed_action_id = fixed_action_id

    def select_action(self, context: Optional[np.ndarray] = None) -> int:
        return self.fixed_action_id

    def update(self, action_id: int, reward: float, context: Optional[np.ndarray] = None):
        self.action_counts[action_id] += 1
        self.total_steps += 1


class EpsilonGreedyBandit(BaseBandit):
    """Multi-Armed Bandit using epsilon-greedy exploration."""
    def __init__(self, num_actions: int, epsilon: float = 0.15, decay: float = 0.995, seed: Optional[int] = None):
        super().__init__(num_actions, seed)
        self.epsilon = epsilon
        self.decay = decay
        self.q_values = np.zeros(num_actions, dtype=float)

    def select_action(self, context: Optional[np.ndarray] = None) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.num_actions))
        return int(np.argmax(self.q_values))

    def update(self, action_id: int, reward: float, context: Optional[np.ndarray] = None):
        self.action_counts[action_id] += 1
        self.total_steps += 1
        n = self.action_counts[action_id]
        self.q_values[action_id] += (reward - self.q_values[action_id]) / n
        self.epsilon = max(0.01, self.epsilon * self.decay)

    def reset(self, seed: Optional[int] = None):
        super().reset(seed)
        self.q_values = np.zeros(self.num_actions, dtype=float)


class UCB1Bandit(BaseBandit):
    """Upper Confidence Bound (UCB1) multi-armed bandit."""
    def __init__(self, num_actions: int, c: float = 1.0, seed: Optional[int] = None):
        super().__init__(num_actions, seed)
        self.c = c
        self.q_values = np.zeros(num_actions, dtype=float)

    def select_action(self, context: Optional[np.ndarray] = None) -> int:
        for a in range(self.num_actions):
            if self.action_counts[a] == 0:
                return a

        total_ln = np.log(self.total_steps + 1)
        ucb_values = self.q_values + self.c * np.sqrt(2.0 * total_ln / self.action_counts)
        return int(np.argmax(ucb_values))

    def update(self, action_id: int, reward: float, context: Optional[np.ndarray] = None):
        self.action_counts[action_id] += 1
        self.total_steps += 1
        n = self.action_counts[action_id]
        self.q_values[action_id] += (reward - self.q_values[action_id]) / n

    def reset(self, seed: Optional[int] = None):
        super().reset(seed)
        self.q_values = np.zeros(self.num_actions, dtype=float)


class ContextualLinUCBBandit(BaseBandit):
    """Contextual Linear Upper Confidence Bound (LinUCB) with disjoint models (Li et al., 2010)."""
    def __init__(self, num_actions: int, feature_dim: int, alpha: float = 0.5, seed: Optional[int] = None):
        super().__init__(num_actions, seed)
        self.feature_dim = feature_dim
        self.alpha = alpha
        self._init_models()

    def _init_models(self):
        self.A = [np.identity(self.feature_dim, dtype=float) for _ in range(self.num_actions)]
        self.b = [np.zeros((self.feature_dim, 1), dtype=float) for _ in range(self.num_actions)]

    def select_action(self, context: Optional[np.ndarray] = None) -> int:
        if context is None:
            context = np.ones(self.feature_dim, dtype=float)
        x = context.reshape(-1, 1)

        p_values = np.zeros(self.num_actions)
        for a in range(self.num_actions):
            A_inv = np.linalg.inv(self.A[a])
            theta_a = A_inv @ self.b[a]
            expected_payoff = float((x.T @ theta_a).item())
            variance = float((x.T @ A_inv @ x).item())
            confidence_bound = self.alpha * np.sqrt(max(0.0, variance))
            p_values[a] = expected_payoff + confidence_bound

        noise = self.rng.uniform(0, 1e-6, size=self.num_actions)
        return int(np.argmax(p_values + noise))

    def update(self, action_id: int, reward: float, context: Optional[np.ndarray] = None):
        if context is None:
            context = np.ones(self.feature_dim, dtype=float)
        x = context.reshape(-1, 1)

        self.action_counts[action_id] += 1
        self.total_steps += 1
        self.A[action_id] += x @ x.T
        self.b[action_id] += reward * x

    def reset(self, seed: Optional[int] = None):
        super().reset(seed)
        self._init_models()
