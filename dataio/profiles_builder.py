"""
Build creator profiles from FF++.

Each profile p_k = (v_k, c_k) where v_k = (T_freq, T_div, T_conf) is a
three-dim trait vector (each discretised into a tercile) and c_k is a
natural-language stylistic-taste description.

p_k is derived by analysing the forgeries attributable to creator k. FF++
does not expose creator ids, so we synthesise them by:

  1. sampling a disjoint *bundle* of forgery frames per creator from the
     global FF++ pool,
  2. conditioning each bundle on a behavioural **archetype** sampled
     independently of the method family — Specialist, Generalist, Celebrity
     Hunter, Underground, Experimenter. The archetype controls *how* the
     bundle is drawn (method mix + target-popularity bias + bundle size),
     which in turn lets the downstream trait statistics genuinely differ
     from creator to creator.
  3. computing traits from the bundle itself per Eq. 1 and Eq. 2:
         T_freq ← |forgeries_k|                         productivity
         T_div  ← |∪_i {method_i}|                     unique manipulation
                                                         methods (Eq. 1)
         T_conf ← (1/|forgeries_k|) · Σ Pop(target_i)   mean popularity with
                                                         repetition   (Eq. 2)
     Each raw value is then mapped to a tercile over the cohort. A secondary
     Shannon-entropy signal over method + target distributions is kept as a
     tie-breaker when several creators share the same integer div count.

c_k (the taste) is drawn from an archetype + dominant-method template and,
when an LLM client is supplied, paraphrased so no two creators read exactly
alike.

The result is a set of behaviourally distinct creators whose trait
distribution is driven by the sampled data rather than by a hard-coded
per-method lookup.
"""
import argparse
import csv
import math
import os
import random
from collections import Counter
from typing import Dict, List, Tuple

from .ffpp import infer_target_id, scan_fake_method_index
from ..simulation.profile import CreatorProfile, tercile


# ---------------------------------------------------------------------------
# Archetype catalogue
# ---------------------------------------------------------------------------
# Each archetype specifies a sampling bias + a taste template.
#   method_bias  how concentrated the bundle is on a single method family
#   target_bias  which popularity slice the bundle favours
#   size_range   (min, max) bundle size, in frames
#   chain_hint   canonical div_tier if the data-derived estimate is noisy
# ---------------------------------------------------------------------------
ARCHETYPES: List[Dict] = [
    {
        "name": "Specialist",
        "weight": 0.30,
        "method_bias": "single",            # ~90% of frames from ONE method
        "target_bias": "mixed",
        "size_range": (80, 200),
        "chain_hint": 1,
        "taste_tpl": (
            "I'm a {method} purist: I drill into one pipeline, learn its "
            "failure modes, and iterate until the swap survives a second look."
        ),
    },
    {
        "name": "Generalist",
        "weight": 0.25,
        "method_bias": "uniform",
        "target_bias": "mixed",
        "size_range": (60, 160),
        "chain_hint": 2,
        "taste_tpl": (
            "I mix methods by taste — a {method} base, then an attribute edit "
            "or a style pass if the face asks for it. Versatility beats "
            "mastery for me."
        ),
    },
    {
        "name": "Celebrity Hunter",
        "weight": 0.15,
        "method_bias": "weighted",
        "target_bias": "popular",           # top-30% popular target ids
        "size_range": (100, 220),
        "chain_hint": 2,
        "taste_tpl": (
            "I target faces the internet already recognises. {method} gives "
            "me reach; I pair it with texture polish so viewers' priors do "
            "half the work."
        ),
    },
    {
        "name": "Underground",
        "weight": 0.15,
        "method_bias": "single",
        "target_bias": "obscure",           # bottom-40% popular target ids
        "size_range": (30, 90),
        "chain_hint": 1,
        "taste_tpl": (
            "I pick faces nobody's touched. {method} keeps the workflow "
            "cheap; novelty of the target does the lifting. I'd rather ship "
            "ten fresh IDs than polish one."
        ),
    },
    {
        "name": "Experimenter",
        "weight": 0.15,
        "method_bias": "long_tail",         # rare methods weighted up
        "target_bias": "mixed",
        "size_range": (40, 120),
        "chain_hint": 3,
        "taste_tpl": (
            "I chase the stack — {method} stacked with style inversion, "
            "relighting, sometimes a diffusion rerender. Most of it fails, "
            "but the one that works is the one nobody else would try."
        ),
    },
]


# ---------------------------------------------------------------------------
# Sampling helpers
# ---------------------------------------------------------------------------
def _pick_archetype(rng: random.Random) -> Dict:
    r = rng.random()
    acc = 0.0
    for a in ARCHETYPES:
        acc += a["weight"]
        if r <= acc:
            return a
    return ARCHETYPES[-1]


def _method_weights(
    methods: List[str],
    counts: Dict[str, int],
    bias: str,
    rng: random.Random,
) -> Dict[str, float]:
    if bias == "uniform":
        return {m: 1.0 for m in methods}
    if bias == "single":
        pick = rng.choice(methods)
        return {m: (0.9 if m == pick else 0.025) for m in methods}
    if bias == "weighted":
        total = max(1, sum(counts.values()))
        return {m: 0.3 + counts[m] / total for m in methods}
    if bias == "long_tail":
        total = max(1, sum(counts.values()))
        return {m: 0.2 + (1.0 - counts[m] / total) for m in methods}
    return {m: 1.0 for m in methods}


def _target_popularity(index: Dict[str, List[str]]) -> Dict[str, int]:
    pop: Counter = Counter()
    for files in index.values():
        for f in files:
            pop[infer_target_id(f)] += 1
    return dict(pop)


def _popularity_quantiles(pop: Dict[str, int]) -> Tuple[float, float]:
    """Return (q30, q70) thresholds on the count distribution."""
    if not pop:
        return 0.0, 0.0
    values = sorted(pop.values())
    n = len(values)
    return values[int(0.3 * n)], values[min(int(0.7 * n), n - 1)]


def _sample_bundle(
    methods: List[str],
    index: Dict[str, List[str]],
    pop: Dict[str, int],
    arche: Dict,
    rng: random.Random,
) -> List[str]:
    counts = {m: len(index[m]) for m in methods}
    m_w = _method_weights(methods, counts, arche["method_bias"], rng)
    lo, hi = arche["size_range"]
    size = rng.randint(lo, hi)

    q30, q70 = _popularity_quantiles(pop)
    bias = arche["target_bias"]

    def _keep(path: str) -> bool:
        if bias == "mixed":
            return True
        p = pop.get(infer_target_id(path), 0)
        if bias == "popular":
            return p >= q70 or rng.random() < 0.2
        if bias == "obscure":
            return p <= q30 or rng.random() < 0.2
        return True

    bundle: List[str] = []
    m_names = list(m_w.keys())
    m_wts = [m_w[m] for m in m_names]

    max_tries = size * 8
    tries = 0
    while len(bundle) < size and tries < max_tries:
        tries += 1
        m = rng.choices(m_names, weights=m_wts, k=1)[0]
        files = index[m]
        if not files:
            continue
        candidate = rng.choice(files)
        if _keep(candidate):
            bundle.append(candidate)
    return bundle


# ---------------------------------------------------------------------------
# Trait computation
# ---------------------------------------------------------------------------
def _shannon_entropy(counts: List[int]) -> float:
    total = sum(counts)
    if total <= 0:
        return 0.0
    h = 0.0
    for c in counts:
        if c <= 0:
            continue
        p = c / total
        h -= p * math.log(p)
    return h


def _method_of(path: str) -> str:
    # path looks like ".../<method>/<comp>/frames/<vid>/<frame>.png"
    parts = path.split(os.sep)
    return parts[-5] if len(parts) >= 5 else parts[0]


def _bundle_traits(
    bundle: List[str],
    pop: Dict[str, int],
) -> Tuple[float, float, float, float]:
    """Trait vector v_k (Eq. 1 and Eq. 2) plus a tie-breaker entropy.

    Returns (freq_raw, div_raw, conf_raw, entropy_tiebreak):

        freq_raw       = |forgeries_k|
        div_raw        = |∪_i {method_i}|                        (Eq. 1)
        conf_raw       = (1/|forgeries_k|) · Σ Pop(target_i)     (Eq. 2)
        entropy_tiebreak = Shannon(methods) + 0.5 · Shannon(targets)
                           used only to break ties when two creators share
                           the same integer div_raw.
    """
    if not bundle:
        return 0.0, 0.0, 0.0, 0.0

    method_counts: Counter = Counter()
    for path in bundle:
        method_counts[_method_of(path)] += 1

    freq_raw = float(len(bundle))
    div_raw = float(len(method_counts))                           # Eq. 1

    # Eq. 2: sum Pop(target_i) over forgeries (with repetition), divide by
    # |forgeries_k|. Unpopular targets (pop=0) count as 0.
    conf_raw = (
        sum(pop.get(infer_target_id(p), 0) for p in bundle) / len(bundle)
        if pop
        else 0.0
    )

    target_counts: Counter = Counter(infer_target_id(p) for p in bundle)
    entropy_tiebreak = (
        _shannon_entropy(list(method_counts.values()))
        + 0.5 * _shannon_entropy(list(target_counts.values()))
    )
    return freq_raw, div_raw, conf_raw, entropy_tiebreak


# ---------------------------------------------------------------------------
# Taste generation
# ---------------------------------------------------------------------------
def _dominant_method(bundle: List[str]) -> str:
    if not bundle:
        return "Deepfakes"
    counts: Counter = Counter()
    for path in bundle:
        counts[_method_of(path)] += 1
    return counts.most_common(1)[0][0]


def _taste_for(arche: Dict, method: str, llm=None) -> str:
    base = arche["taste_tpl"].format(method=method)
    if llm is None:
        return base
    prompt = (
        "Paraphrase this first-person creator self-description in ONE sentence "
        f"(≤ 35 words), preserving meaning and voice:\n\n{base}"
    )
    try:
        out = llm.chat(system=None, user=prompt, temperature=0.5, max_tokens=80).strip()
        return out or base
    except Exception:
        return base


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def build_profiles(
    fake_root: str,
    n_profiles: int = 8,
    seed: int = 0,
    llm=None,
) -> List[CreatorProfile]:
    index = scan_fake_method_index(fake_root)
    if not index:
        raise RuntimeError(f"No manipulation methods found under {fake_root}")

    methods = [m for m, files in index.items() if files]
    if not methods:
        raise RuntimeError(f"All method subdirs under {fake_root} are empty")

    pop = _target_popularity(index)

    # --- stage 1: sample bundles + raw traits (Eq. 1, Eq. 2) ---
    sampled: List[Dict] = []
    for i in range(n_profiles):
        rng = random.Random(seed * 1000 + i)            # deterministic per-agent
        arche = _pick_archetype(rng)
        bundle = _sample_bundle(methods, index, pop, arche, rng)
        freq_raw, div_raw, conf_raw, ent = _bundle_traits(bundle, pop)
        sampled.append({
            "i": i,
            "arche": arche,
            "bundle": bundle,
            "freq_raw": freq_raw,       # Eq. 1 — |forgeries_k|
            "div_raw": div_raw,         # Eq. 1 — |∪{method_i}|
            "conf_raw": conf_raw,       # Eq. 2 — mean Pop(target_i)
            "entropy": ent,             # tie-breaker when div_raw ties
        })

    # --- stage 2: tercile-discretise traits over the cohort ---
    freq_values = [s["freq_raw"] for s in sampled]
    # For div: Eq. 1 is an integer count and many creators tie at the same
    # integer. Break ties by adding the entropy tie-breaker as a small ε so
    # the tercile cuts still split the cohort sensibly.
    div_sort_key = [s["div_raw"] + 1e-3 * s["entropy"] for s in sampled]
    conf_values = [s["conf_raw"] for s in sampled]

    profiles: List[CreatorProfile] = []
    for s in sampled:
        method = _dominant_method(s["bundle"])
        freq_t = tercile(freq_values, s["freq_raw"])
        div_t_data = tercile(div_sort_key, s["div_raw"] + 1e-3 * s["entropy"])
        # Anchor the data-derived tier with the archetype hint: when the
        # bundle is small the integer count is noisy; the archetype carries
        # stronger behavioural signal.
        div_t = int(round(0.6 * div_t_data + 0.4 * s["arche"]["chain_hint"]))
        div_t = max(1, min(3, div_t))
        conf_t = tercile(conf_values, s["conf_raw"])
        taste = _taste_for(s["arche"], method, llm=llm)
        profiles.append(CreatorProfile(
            agent_id=s["i"],
            taste=taste,
            freq_tier=freq_t,
            div_tier=div_t,
            conf_tier=conf_t,
            freq_raw=s["freq_raw"],
            div_raw=s["div_raw"],
            conf_raw=s["conf_raw"],
        ))
    return profiles


def save_profiles(profiles: List[CreatorProfile], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "agent_id", "taste", "freq_tier", "div_tier", "conf_tier",
            "freq_raw", "div_raw", "conf_raw",
        ])
        for p in profiles:
            w.writerow([
                p.agent_id, p.taste, p.freq_tier, p.div_tier, p.conf_tier,
                p.freq_raw, p.div_raw, p.conf_raw,
            ])


def load_profiles(path: str) -> List[CreatorProfile]:
    profiles: List[CreatorProfile] = []
    with open(path) as f:
        r = csv.DictReader(f)
        for row in r:
            profiles.append(CreatorProfile.from_dict(row))
    return profiles


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake_root", type=str, default="data/FF++/manipulated_sequences")
    ap.add_argument("--output", type=str, default="storage/profiles.csv")
    ap.add_argument("--n_profiles", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    profiles = build_profiles(args.fake_root, n_profiles=args.n_profiles, seed=args.seed)
    save_profiles(profiles, args.output)
    print(f"Wrote {len(profiles)} profiles to {args.output}")
    for p in profiles:
        print(f"  agent {p.agent_id:02d} | "
              f"freq={p.freq_tier} div={p.div_tier} conf={p.conf_tier} | "
              f"{p.taste[:70]}…")


if __name__ == "__main__":
    main()
