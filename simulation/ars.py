"""
Adaptive Rejection Sampling (Eq. 4 + Eq. 5 in the paper).

  s_i = λ · s_LLM + (1 − λ) · s_disc
  accept iff s_i > τ
  τ = τ_warmup                                         (for first N_warmup)
  τ = Quantile({s_j : j ∈ Accepted}, q)                (thereafter)

We keep the set of accepted scores bounded (ring buffer) so the quantile
estimate reflects *recent* accepted quality — this matches the intent of the
paper's "progressively select higher-quality, more challenging examples".
"""
from collections import deque
from dataclasses import dataclass
from typing import Deque


@dataclass
class ARSDecision:
    score: float
    tau: float
    accepted: bool
    phase: str          # "warmup" | "adaptive"


class AdaptiveRejectionSampler:
    def __init__(
        self,
        lam: float = 0.5,
        n_warmup: int = 20,
        tau_warmup: float = 0.2,
        quantile: float = 0.4,
        window: int = 256,
    ):
        assert 0.0 <= lam <= 1.0
        assert 0.0 <= quantile <= 1.0
        self.lam = lam
        self.n_warmup = n_warmup
        self.tau_warmup = tau_warmup
        self.q = quantile
        self.window = window

        self.n_seen = 0
        self.n_accepted = 0
        self.accepted_scores: Deque[float] = deque(maxlen=window)

    # ------------------------------------------------------------------
    def _tau(self) -> float:
        # Paper §Method: "For the first N_warmup samples" — gate on samples
        # SEEN, not accepted. Otherwise, harsh warmup thresholds can trap us
        # forever in warmup (no accepts → no quantile).
        if self.n_seen < self.n_warmup or not self.accepted_scores:
            return self.tau_warmup
        sorted_s = sorted(self.accepted_scores)
        idx = int(self.q * (len(sorted_s) - 1))
        return sorted_s[idx]

    def fuse(self, s_llm: float, s_disc: float) -> float:
        s_llm = max(0.0, min(1.0, s_llm))
        s_disc = max(0.0, min(1.0, s_disc))
        return self.lam * s_llm + (1.0 - self.lam) * s_disc

    def decide(self, s_llm: float, s_disc: float) -> ARSDecision:
        s = self.fuse(s_llm, s_disc)
        tau = self._tau()
        # Use ≥ so the sample that sets the quantile is itself accepted.
        accept = s >= tau
        phase = "warmup" if self.n_seen < self.n_warmup else "adaptive"
        self.n_seen += 1
        if accept:
            self.n_accepted += 1
            self.accepted_scores.append(s)
        return ARSDecision(score=s, tau=tau, accepted=accept, phase=phase)

    def stats(self) -> dict:
        return {
            "seen": self.n_seen,
            "accepted": self.n_accepted,
            "accept_rate": (self.n_accepted / self.n_seen) if self.n_seen else 0.0,
            "tau": self._tau(),
            "window_size": len(self.accepted_scores),
        }
