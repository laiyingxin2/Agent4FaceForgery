"""
Agent memory module (Phase 1, Memory Module).

Two memory types:
  * factual     — objective details of past edits, logged as structured JSON
  * evaluative  — subjective assessments (e.g. seam visibility, blend quality)

Supports three operations — retrieval, writing, and LLM-driven reflection.
Reflection is gated by an importance-accumulation threshold and emits a
``next_plan_bias`` JSON (prefer / avoid operator lists) that the creator's
action module consumes directly on the next round.
"""
import json
import time
from typing import Any, Dict, List, Optional

import numpy as np

from .prompts import CREATOR_REFLECT_PROMPT
from .retriever import AgentRetriever, MemDoc


def _hash_embed(text: str, dim: int = 128) -> np.ndarray:
    """
    Deterministic fallback embedding (no network). Python's hash is salted, so
    we roll a stable 32-bit hash and expand with a small PRNG.
    """
    h = 0
    for ch in text:
        h = (h * 131 + ord(ch)) & 0xFFFFFFFF
    rng = np.random.default_rng(h)
    v = rng.standard_normal(dim).astype(np.float32)
    v /= np.linalg.norm(v) + 1e-9
    return v


class AgentMemory:
    def __init__(
        self,
        llm_client,
        reflection_threshold: int = 3,
        k: int = 5,
        embed_fn=None,
    ):
        self.llm = llm_client
        self.threshold = reflection_threshold
        self.accum_importance = 0.0
        self.reflection_count = 0
        self.next_plan_bias: Dict[str, List[str]] = {"prefer": [], "avoid": []}

        self.retriever = AgentRetriever(embed_fn=embed_fn or _hash_embed, k=k)

    # ------------------------------------------------------------------
    def add_factual(self, text: str, meta: Dict[str, Any], importance: float = 1.0):
        self.retriever.add(MemDoc(text=text, kind="factual", meta=meta, importance=importance))
        self.accum_importance += importance
        self._maybe_reflect()

    def add_evaluative(self, text: str, meta: Dict[str, Any], importance: float = 1.0):
        self.retriever.add(MemDoc(text=text, kind="evaluative", meta=meta, importance=importance))
        self.accum_importance += importance
        self._maybe_reflect()

    # ------------------------------------------------------------------
    def format_for_prompt(self, query: str, k: Optional[int] = None) -> str:
        docs = self.retriever.search(query, k=k)
        if not docs:
            return "(no relevant memories yet)"
        lines = []
        for d in docs:
            lines.append(f"[{d.kind}] {d.text}  (meta={json.dumps(d.meta, ensure_ascii=False)})")
        return "\n".join(lines)

    def dump(self) -> List[Dict[str, Any]]:
        out = []
        for d in self.retriever.docs:
            out.append({
                "text": d.text,
                "kind": d.kind,
                "meta": d.meta,
                "created_at": d.created_at,
                "importance": d.importance,
            })
        return out

    # ------------------------------------------------------------------
    def _maybe_reflect(self):
        if self.accum_importance < self.threshold:
            return
        recent = self.retriever.docs[-max(self.threshold * 2, 4):]
        mem_text = "\n".join(f"[{d.kind}] {d.text}" for d in recent)
        prompt = CREATOR_REFLECT_PROMPT.format(k=len(recent), memories=mem_text)

        try:
            resp = self.llm.chat(system=None, user=prompt, temperature=0.2, max_tokens=1000)
        except Exception as e:
            print(f"[memory.reflect] LLM error {e}, skipping reflection")
            self.accum_importance = 0.0
            return

        self.reflection_count += 1
        takeaways, bias = self._parse_reflection(resp)
        if takeaways:
            self.retriever.add(MemDoc(
                text="Takeaways: " + " | ".join(takeaways),
                kind="reflection",
                meta={"bias": bias, "round": self.reflection_count},
                importance=self.threshold,
            ))
        if bias:
            for k in ("prefer", "avoid"):
                for v in bias.get(k, []):
                    if v and v not in self.next_plan_bias[k]:
                        self.next_plan_bias[k].append(v)
        self.accum_importance = 0.0

    @staticmethod
    def _parse_reflection(resp: str):
        takeaways: List[str] = []
        bias: Dict[str, List[str]] = {"prefer": [], "avoid": []}
        in_t = False
        for line in resp.splitlines():
            s = line.strip()
            if s.startswith("TAKEAWAYS"):
                in_t = True
                continue
            if s.startswith("NEXT_PLAN_BIAS"):
                in_t = False
                try:
                    json_str = s.split(":", 1)[1].strip()
                    bias.update(json.loads(json_str))
                except Exception:
                    pass
                continue
            if in_t and s:
                # strip leading "1." etc.
                while s and (s[0].isdigit() or s[0] in ".) "):
                    s = s[1:]
                s = s.strip()
                if s:
                    takeaways.append(s)
        return takeaways, bias
