"""
Small in-memory vector retriever with recency decay. Self-contained (no
LangChain) so the project has fewer moving parts 
LangChain setup but keeps the same recency + semantic hybrid scoring.
"""
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np


@dataclass
class MemDoc:
    text: str
    kind: str  # "factual" | "evaluative" | "reflection"
    meta: dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    last_accessed_at: float = field(default_factory=time.time)
    importance: float = 1.0
    embedding: Optional[np.ndarray] = None


class AgentRetriever:
    """k-NN retriever with recency-decayed semantic score."""

    def __init__(
        self,
        embed_fn: Callable[[str], np.ndarray],
        k: int = 5,
        decay_rate: float = 0.01,
    ):
        self.embed_fn = embed_fn
        self.k = k
        self.decay_rate = decay_rate
        self.docs: List[MemDoc] = []

    # ------------------------------------------------------------------
    def add(self, doc: MemDoc) -> None:
        if doc.embedding is None:
            doc.embedding = self.embed_fn(doc.text)
        self.docs.append(doc)

    def __len__(self) -> int:
        return len(self.docs)

    # ------------------------------------------------------------------
    def _recency(self, doc: MemDoc, now: float) -> float:
        hours_passed = max(0.0, (now - doc.last_accessed_at) / 3600.0)
        return (1.0 - self.decay_rate) ** hours_passed

    def search(self, query: str, k: Optional[int] = None) -> List[MemDoc]:
        if not self.docs:
            return []
        q = self.embed_fn(query)
        now = time.time()

        scores = []
        for d in self.docs:
            sim = float(np.dot(q, d.embedding) / (np.linalg.norm(q) * np.linalg.norm(d.embedding) + 1e-9))
            recency = self._recency(d, now)
            imp = d.importance / max(1.0, max(x.importance for x in self.docs))
            scores.append(sim + recency + imp)

        k = k or self.k
        idxs = np.argsort(scores)[::-1][:k]
        fetched = [self.docs[i] for i in idxs]
        for d in fetched:
            d.last_accessed_at = now
        return fetched
