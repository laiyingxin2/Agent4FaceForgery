"""
Creator profile = (quantifiable traits v_k, stylistic taste c_k).

v_k = (T_freq, T_div, T_conf), each discretised into three tiers with a
natural-language description so prompts can embed the agent's behaviour
verbatim.

c_k is pre-computed (via a multimodal LLM) and loaded from the profiles CSV;
the builder also has a hook to regenerate it via the LLM client if missing.
"""
from dataclasses import dataclass
from typing import Dict


FREQ_DSC = {
    1: "An infrequent dabbler: you rarely produce forgeries and only do so when "
       "strongly motivated. Stop early if results are unsatisfactory.",
    2: "A steady hobbyist: you produce forgeries at a moderate pace, balancing "
       "quantity with care.",
    3: "A prolific power-user: you iterate heavily, producing many forgeries "
       "and tolerating multiple failures before refining.",
}

DIV_DSC = {
    1: "Single-method specialist: you almost always reuse the same 1-2 tools "
       "(e.g. face-swap only).",
    2: "Mixed-method creator: you combine 2-4 tool categories depending on the "
       "source face and your current taste.",
    3: "Methodological trailblazer: you experiment with rarely-used tool "
       "chains (style inversion, attribute + identity composites).",
}

CONF_DSC = {
    1: "Fringe targeter: you pick obscure identities rarely manipulated by "
       "others. Your forgeries are novel targets.",
    2: "Mainstream-leaning: you mostly pick moderately popular targets.",
    3: "Celebrity hunter: you almost always target highly popular identities "
       "already heavily manipulated in the wild.",
}


@dataclass
class CreatorProfile:
    agent_id: int
    taste: str                       # c_k - natural language
    freq_tier: int                   # 1..3
    div_tier: int                    # 1..3
    conf_tier: int                   # 1..3
    freq_raw: float = 0.0            # Eq. 1: |forgeries_k|
    div_raw: float = 0.0             # Eq. 1: |∪_i {method_i}|
    conf_raw: float = 0.0            # Eq. 2: (1/|forgeries_k|) · Σ Pop(target_i)

    @property
    def freq_dsc(self) -> str:
        return FREQ_DSC[self.freq_tier]

    @property
    def div_dsc(self) -> str:
        return DIV_DSC[self.div_tier]

    @property
    def conf_dsc(self) -> str:
        return CONF_DSC[self.conf_tier]

    def to_dict(self) -> Dict:
        return {
            "agent_id": self.agent_id,
            "taste": self.taste,
            "freq_tier": self.freq_tier,
            "div_tier": self.div_tier,
            "conf_tier": self.conf_tier,
            "freq_raw": self.freq_raw,
            "div_raw": self.div_raw,
            "conf_raw": self.conf_raw,
        }

    @staticmethod
    def from_dict(d: Dict) -> "CreatorProfile":
        return CreatorProfile(
            agent_id=int(d["agent_id"]),
            taste=d["taste"],
            freq_tier=int(d["freq_tier"]),
            div_tier=int(d["div_tier"]),
            conf_tier=int(d["conf_tier"]),
            freq_raw=float(d.get("freq_raw", 0)),
            div_raw=float(d.get("div_raw", 0)),
            conf_raw=float(d.get("conf_raw", 0)),
        )


def tercile(values, v):
    """Return 1/2/3 tier of v against the distribution of values (inclusive terciles)."""
    import numpy as np
    a = np.asarray(values, dtype=np.float64)
    if len(a) == 0:
        return 2
    q1, q2 = np.quantile(a, [1 / 3.0, 2 / 3.0])
    if v <= q1:
        return 1
    if v <= q2:
        return 2
    return 3
