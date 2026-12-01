from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import json
import random
import numpy as np

from src.data_loader import Chunk, DocumentLoader
from src.adaptive_rag.retriever import DenseRetriever
from src.learning.actions import Action, ActionSpace, QueryFeatureExtractor
from src.learning.reward import RewardFunction

class OfflineRAGEnvironment:
    """Offline evaluation environment simulating developer feedback from labeled benchmarks."""

    def __init__(
        self,
        chunks: List[Chunk],
        retriever: Optional[DenseRetriever] = None,
        reward_fn: Optional[RewardFunction] = None,
        feature_extractor: Optional[QueryFeatureExtractor] = None
    ):
        self.chunks = chunks
        self.retriever = retriever or DenseRetriever(chunks)
        self.reward_fn = reward_fn or RewardFunction()
        self.feature_extractor = feature_extractor or QueryFeatureExtractor()

    def get_features(self, query: str) -> np.ndarray:
        return self.feature_extractor.extract_features(query)

    def step(self, query_item: Dict[str, Any], action: Action) -> Tuple[float, Dict[str, Any]]:
        """Simulates an interaction round for a given query and selected action."""
        query = query_item["query"]
        target_ids = query_item.get("relevant_doc_ids", [])
        is_unanswerable = (len(target_ids) == 0) or (query_item.get("category") == "unanswerable_negative")

        retrieved_ids = []
        if action.k_chunks > 0:
            retrieval_res = self.retriever.retrieve(query, top_k=action.k_chunks)
            retrieved_ids = [c[0].chunk_id for c in retrieval_res]

        reward_info = self.reward_fn.compute_reward(
            action=action,
            target_doc_ids=target_ids,
            retrieved_doc_ids=retrieved_ids,
            is_unanswerable=is_unanswerable
        )

        info = {
            "query_id": query_item.get("id"),
            "category": query_item.get("category"),
            "action_id": action.action_id,
            "action_name": action.name,
            "k_chunks": action.k_chunks,
            "retrieved_ids": retrieved_ids,
            "target_ids": target_ids,
            **reward_info
        }

        return reward_info["reward"], info

    @staticmethod
    def load_dataset(json_path: Path) -> List[Dict[str, Any]]:
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)
