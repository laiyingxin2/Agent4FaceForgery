"""
Stripped-down port of OASIS recsys.py.

Kept:
  * Reddit hot-score   (log10(|u-d|) + sign(u-d)*(t-t0)/45000)
  * Personalized rank  (user-bio vs post-content via SentenceTransformer
                        cosine similarity, optionally re-ranked by recency
                        and author follower count)

Dropped:
  * `openai` tool-call deps (the cause of CAMEL's incompatibility)
  * TfidfVectorizer-based fallback (not used by our Phase-2)
  * heapq tricks — our N is small (~20 agents), simple argsort is fine

The SentenceTransformer model is lazy-loaded on first use.
"""
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple


_EMBED_MODEL = None


def _get_embedder(name: str = "paraphrase-MiniLM-L6-v2"):
    """Lazy-load MiniLM. The caller's cwd / sys.path may contain a local
    `datasets.py` (user has one at LLaVA/datasets.py) that shadows the
    HuggingFace `datasets` package. We temporarily purge any sys.path entry
    containing that offending file so the real package resolves."""
    global _EMBED_MODEL
    if _EMBED_MODEL is not None:
        return _EMBED_MODEL

    import os
    import sys

    bad_path_markers = []
    for p in list(sys.path):
        candidate = os.path.join(p, "datasets.py")
        if os.path.isfile(candidate):
            bad_path_markers.append(p)

    orig_path = list(sys.path)
    orig_modules = {k: sys.modules[k] for k in list(sys.modules)
                    if k == "datasets" or k.startswith("datasets.")}
    # strip the poisoned `datasets` module if already imported
    for k in list(orig_modules):
        sys.modules.pop(k, None)
    sys.path = [p for p in sys.path if p not in bad_path_markers]

    try:
        from sentence_transformers import SentenceTransformer
        _EMBED_MODEL = SentenceTransformer(name)
    finally:
        sys.path = orig_path
        for k, v in orig_modules.items():
            sys.modules[k] = v
    return _EMBED_MODEL


# ---------------------------------------------------------------------------
def hot_score(likes: int, dislikes: int, timestamp: float,
              t_anchor: float = 1134028003.0) -> float:
    """Reddit hot-score (OASIS recsys.py:213-259)."""
    order = math.log10(max(abs(likes - dislikes), 1))
    sign = 1 if likes > dislikes else (-1 if likes < dislikes else 0)
    seconds = timestamp - t_anchor
    return round(order + sign * seconds / 45000.0, 7)


def rec_sys_hot_score(posts: Sequence[Dict[str, Any]],
                      top_k: int = 5) -> List[Dict[str, Any]]:
    """Return top-k posts ranked by Reddit hot-score.

    Each post dict must have: likes, dislikes, created_at (unix seconds).
    """
    scored = [
        (hot_score(p.get("likes", 0), p.get("dislikes", 0), p["created_at"]), p)
        for p in posts
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [p for _, p in scored[:top_k]]


# ---------------------------------------------------------------------------
def rec_sys_personalized(
    user_bio: str,
    posts: Sequence[Dict[str, Any]],
    top_k: int = 5,
    recency_weight: float = 0.2,
    follower_weight: float = 0.1,
    exclude_user_id: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Rank posts by cosine(user_bio, post.content) plus recency + follower.

    Parallels OASIS `rec_sys_personalized` but without the CAMEL/openai tool
    wrapper. If sentence_transformers is unavailable, falls back to random.
    """
    if exclude_user_id is not None:
        posts = [p for p in posts if p.get("user_id") != exclude_user_id]
    if not posts:
        return []
    try:
        model = _get_embedder()
        import numpy as np
        q = model.encode(user_bio or "", convert_to_numpy=True)
        corpus = model.encode([p.get("content", "") for p in posts], convert_to_numpy=True)
        q = q / (np.linalg.norm(q) + 1e-9)
        corpus = corpus / (np.linalg.norm(corpus, axis=1, keepdims=True) + 1e-9)
        sim = (corpus @ q).astype(float)

        now = time.time()
        rec = np.array([
            math.exp(-(now - p["created_at"]) / 86400.0)   # 1-day scale
            for p in posts
        ])
        fol = np.array([math.log1p(p.get("author_followers", 0)) for p in posts])
        score = sim + recency_weight * rec + follower_weight * fol
        order = np.argsort(score)[::-1][:top_k]
        return [posts[i] for i in order]
    except Exception as e:
        print(f"[recsys.personalized] fallback to random: {e}")
        import random
        return random.sample(list(posts), k=min(top_k, len(posts)))
