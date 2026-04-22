"""
Toolbox registry O_ops. The paper defines probabilistic sampling weighted by
the agent's profile (method diversity T_div + stylistic taste c_k). We
materialise that as a dict {name: Operator} plus a `sample_chain` helper that
takes profile hints (`prefer`/`avoid`) and samples a chain of up to n ops.
"""
import random
from typing import Dict, List, Optional

from .attribute import AttrAgeEdit, AttrExprEdit, AttrGenderEdit
from .base import Operator
from .diffusion import FluxStyle, IPAdapterFaceIDStyle, InstantIDStyle, PuLIDStyle
from .identity import FaceSwapDFL, FaceSwapInsightface, NeuralTextureEdit
from .style import StyleInversion, StyleRelighting, StyleSBI


def _register(*ops: Operator) -> Dict[str, Operator]:
    return {op.meta.name: op for op in ops}


OPERATORS: Dict[str, Operator] = _register(
    # identity (classical swap)
    FaceSwapDFL(), FaceSwapInsightface(), NeuralTextureEdit(),
    # attribute / expression
    AttrAgeEdit(), AttrExprEdit(), AttrGenderEdit(),
    # style (classical)
    StyleSBI(), StyleInversion(), StyleRelighting(),
    # style (diffusion-based identity injection) — toolbox extension per
    # paper's "style-based synthesis" category, grounds downstream Phase-1
    # generation in SOTA diffusion face forgeries
    IPAdapterFaceIDStyle(), InstantIDStyle(), PuLIDStyle(), FluxStyle(),
)


def describe_toolbox() -> str:
    lines = []
    for op in OPERATORS.values():
        params = ", ".join(f"{k}={v}" for k, v in op.meta.params_schema.items())
        lines.append(f"- {op.meta.name} [{op.meta.category}] — {op.meta.description}  params: {{ {params} }}")
    return "\n".join(lines)


def sample_chain(
    n_max: int,
    prefer: Optional[List[str]] = None,
    avoid: Optional[List[str]] = None,
    div_tier: int = 2,
    rng: Optional[random.Random] = None,
) -> List[str]:
    """
    Sample 1..n_max operator names, weighted so that:
      * div_tier == 1 ⇒ single-method chains (mostly length 1, restricted category)
      * div_tier == 3 ⇒ longer chains mixing categories
      * names in `prefer` get ×3 weight, names in `avoid` ×0.1
    """
    rng = rng or random.Random()
    prefer = set(prefer or [])
    avoid = set(avoid or [])

    # chain length
    if div_tier == 1:
        length = rng.choices([1, 2], weights=[0.8, 0.2])[0]
    elif div_tier == 3:
        length = rng.choices([2, 3, n_max], weights=[0.3, 0.4, 0.3])[0]
    else:
        length = rng.choices([1, 2, 3], weights=[0.3, 0.5, 0.2])[0]
    length = max(1, min(length, n_max))

    # per-op weight
    weights = []
    names = list(OPERATORS.keys())
    for n in names:
        w = 1.0
        if n in prefer:
            w *= 3.0
        if n in avoid:
            w *= 0.1
        weights.append(w)

    # sample without replacement proportional to weights
    chosen: List[str] = []
    pool = list(zip(names, weights))
    for _ in range(length):
        if not pool:
            break
        total = sum(w for _, w in pool)
        pick = rng.random() * total
        acc = 0.0
        for i, (n, w) in enumerate(pool):
            acc += w
            if pick <= acc:
                chosen.append(n)
                pool.pop(i)
                break
    return chosen
