from dataclasses import dataclass
from typing import List, Dict, Any
import numpy as np
import re

@dataclass(frozen=True)
class Action:
    action_id: int
    name: str
    k_chunks: int
    is_abstain: bool
    cost: float  
    description: str

class ActionSpace:
    """Discrete decision space defining retrieval depth and selective refusal."""
    
    ACTIONS = [
        Action(
            action_id=0,
            name="ABSTAIN",
            k_chunks=0,
            is_abstain=True,
            cost=0.00,
            description="Say 'I do not know' / Refuse immediately without retrieval"
        ),
        Action(
            action_id=1,
            name="RETRIEVE_1",
            k_chunks=1,
            is_abstain=False,
            cost=0.08,
            description="Lightweight retrieval (k=1 chunk) for focused factual queries"
        ),
        Action(
            action_id=2,
            name="RETRIEVE_3",
            k_chunks=3,
            is_abstain=False,
            cost=0.24,
            description="Standard retrieval (k=3 chunks) for balanced queries"
        ),
        Action(
            action_id=3,
            name="RETRIEVE_5",
            k_chunks=5,
            is_abstain=False,
            cost=0.40,
            description="Deep retrieval (k=5 chunks) for multi-concept architectural queries"
        ),
    ]

    @classmethod
    def get(cls, action_id: int) -> Action:
        return cls.ACTIONS[action_id]

    @classmethod
    def num_actions(cls) -> int:
        return len(cls.ACTIONS)

    @classmethod
    def all_actions(cls) -> List[Action]:
        return cls.ACTIONS

class QueryFeatureExtractor:
    """Extracts informative numerical context features for contextual bandit decisions."""
    
    OOD_PATTERNS = [
        "django", "hibernate", "spring boot", "react", "kubernetes", 
        "@app.k8s_sidecar", "deprecated_cache_resolver", "angular", "vue", "laravel"
    ]
    
    COMPLEX_PATTERNS = [
        "both", "and also", "interact with", "simultaneously", "when should",
        "instead of", "difference from", "combined with", "across", "interplay"
    ]
    
    SYNTHESIS_PATTERNS = [
        "how to", "how do i", "how can i", "example", "mock", "replace",
        "implement", "custom", "define", "attach", "calculate"
    ]

    FEATURE_DIM = 5

    def extract_features(self, query: str) -> np.ndarray:
        q_lower = query.lower().strip()
        
        f0_bias = 1.0
        
        f1_len = min(len(query) / 120.0, 1.0)
        
        ood_matches = sum(1 for p in self.OOD_PATTERNS if p in q_lower)
        f2_ood = 1.0 if ood_matches > 0 else 0.0
        
        complex_matches = sum(1 for p in self.COMPLEX_PATTERNS if p in q_lower)
        f3_complex = min(complex_matches * 0.5, 1.0)
        
        synth_matches = sum(1 for p in self.SYNTHESIS_PATTERNS if p in q_lower)
        f4_synth = min(synth_matches * 0.33, 1.0)
        
        features = np.array([f0_bias, f1_len, f2_ood, f3_complex, f4_synth], dtype=np.float32)
        return features
