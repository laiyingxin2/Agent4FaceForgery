"""
Per-post verdict aggregation → claim_type (for δ Eq.6).

Aggregates signals in this priority order:

1. Explicit `label_post` actions (real | fake | uncertain) — weighted by
   (follower_count + 1).
2. Likes → real, Dislikes → fake (weak signal).
3. If no explicit labels, LLM classifies each comment into {real, fake,
   uncertain} and those votes are added (weighted by follower).

Returns claim_type ∈ {authentic, forged, uncertain} (mapping label_post.label
to the ThreadLabeler's vocabulary).
"""
import json
from typing import Any, Dict, List, Optional


# label_post.label → ThreadLabeler.claim_type
_LABEL_MAP = {
    "real": "authentic",
    "fake": "forged",
    "uncertain": "uncertain",
}


def _llm_classify_comment(llm_client, comment_text: str, post_caption: str,
                          retries: int = 1) -> str:
    """Best-effort LLM classification; returns real | fake | uncertain."""
    prompt = (
        "Given the social-media post caption and ONE comment on it, output "
        "ONE word telling whether the comment is arguing the image is "
        "REAL, FAKE, or UNCERTAIN. Output EXACTLY one word.\n\n"
        f"Caption: {post_caption[:200]}\n"
        f"Comment: {comment_text[:300]}\n"
        "Answer:"
    )
    for _ in range(retries + 1):
        try:
            resp = llm_client.chat(system=None, user=prompt,
                                   temperature=0.0, max_tokens=100).strip().lower()
            resp = resp.replace(".", "").replace(",", "").strip()
            first_tok = resp.split()[0] if resp else ""
            if first_tok in ("real", "authentic", "genuine", "true"):
                return "real"
            if first_tok in ("fake", "forged", "manipulated", "false"):
                return "fake"
        except Exception:
            pass
    return "uncertain"


def aggregate_verdict(platform, post_id: int, llm_client=None,
                      classify_comments: bool = True) -> Dict[str, Any]:
    """Return a structured verdict for a forgery post.

    Output dict:
      {
        "claim_type": "authentic|forged|uncertain",
        "votes":      {"authentic": X, "forged": Y, "uncertain": Z},
        "n_comments": ..., "n_likes": ..., "n_dislikes": ...,
        "top_supporting_comment": "...", "top_opposing_comment": "...",
        "confidence": float ∈ [0.5, 1.0]
      }
    """
    post = platform.get_post(post_id)
    if post is None:
        return {"claim_type": "uncertain", "votes": {}, "confidence": 0.5}

    comments = platform.get_comments(post_id)
    votes = {"authentic": 0, "forged": 0, "uncertain": 0}

    # ---------- 1. explicit label_post actions ----------
    label_rows = list(platform._conn.execute(
        "SELECT t.user_id, t.payload, u.followers_count "
        "FROM traces t LEFT JOIN users u ON t.user_id=u.id "
        "WHERE t.action='label_post' AND t.target_id=?", (post_id,)
    ))
    for r in label_rows:
        try:
            payload = json.loads(r["payload"] or "{}")
            lbl = payload.get("label", "uncertain").lower()
        except Exception:
            lbl = "uncertain"
        mapped = _LABEL_MAP.get(lbl, "uncertain")
        # Log-scale follower weight to avoid a single high-follower Auditor
        # dominating the vote. Matches OASIS's observation that super-users
        # broadcast but don't single-handedly shape outcome.
        import math
        weight = 1.0 + math.log1p(r["followers_count"] or 0)
        votes[mapped] += weight

    # ---------- 2. likes / dislikes ----------
    n_likes = post.get("likes", 0) or 0
    n_dislikes = post.get("dislikes", 0) or 0
    votes["authentic"] += n_likes
    votes["forged"] += n_dislikes

    # ---------- 3. comment classification ----------
    if classify_comments and llm_client is not None:
        for c in comments:
            cls = _llm_classify_comment(llm_client, c["content"] or "",
                                        post.get("content", ""))
            mapped = _LABEL_MAP.get(cls, "uncertain")
            weight = (c.get("likes", 0) + 1) * max(1, (c.get("author_followers", 1) or 1))
            # author_followers requires a join — fallback to 1
            votes[mapped] += weight

    # ---------- 4. resolve claim type ----------
    total = sum(votes.values()) or 1
    claim_type = max(votes, key=votes.get)
    confidence = votes[claim_type] / total

    # top supporting / opposing comment for interpretability
    top_sup, top_opp = None, None
    if comments:
        top_sup = sorted(comments, key=lambda c: -(c.get("likes", 0) or 0))[0]["content"]
        top_opp = sorted(comments, key=lambda c: (c.get("likes", 0) or 0))[0]["content"]

    return {
        "claim_type": claim_type,
        "votes": votes,
        "n_comments": len(comments),
        "n_likes": n_likes,
        "n_dislikes": n_dislikes,
        "top_supporting_comment": top_sup,
        "top_opposing_comment": top_opp,
        "confidence": max(0.5, confidence),
    }


def apply_eq6(y: int, claim_type: str) -> int:
    """Paper Eq. 6: δ=1 if claim disagrees with ground truth, else 0."""
    if y == 1 and claim_type == "authentic":
        return 1
    if y == 0 and claim_type == "forged":
        return 1
    return 0
