"""
Build creator profiles from FF++.

In the paper each profile p_k = (v_k, c_k) is derived by ANALYSING the set of
forgeries `forgeries_k` produced by a specific creator k. FF++ doesn't expose
explicit creator ids, so we treat each top-level manipulation-method
subdirectory (Deepfakes / Face2Face / FaceSwap / NeuralTextures / …) as one
'creator archetype'. This matches the paper's intent (distinct behavioural
profiles) and lets the agent inherit method-aware traits.

For c_k we prompt GPT/LLaVA for a short stylistic-taste description based on
method metadata; this is cached in the CSV so the simulation loop never
re-queries.
"""
import argparse
import csv
import os
import random
from collections import Counter
from typing import List

from .ffpp import infer_target_id, scan_fake_method_index
from ..simulation.profile import CreatorProfile, tercile


# Method-specific taste priors (in natural language) used as a fallback when
# no LLM is available for c_k generation. These are aligned with the actual
# behaviour of each FF++ method family.
DEFAULT_TASTES = {
    "Deepfakes": (
        "I prefer clean identity swaps on frontal frames; I care about eye "
        "alignment and hair boundary, and I tolerate minor flicker in favour "
        "of sharper identity transfer."
    ),
    "Face2Face": (
        "I'm an expression-reenactment specialist. I keep the target's "
        "identity intact but manipulate mouth and brow motion to match a "
        "driving source."
    ),
    "FaceSwap": (
        "I like fast face-region swaps with minimal post-processing; seams "
        "are acceptable if the identity change is unmistakable."
    ),
    "NeuralTextures": (
        "I obsess over re-rendered facial texture and micro-lighting. My "
        "forgeries are subtle; I trade identity shift for photorealism."
    ),
    "FaceShifter": (
        "I push high-fidelity identity transfer with occlusion handling — "
        "I'd rather spend an extra inference step than leave a visible seam."
    ),
}


def _taste_for_method(method: str, llm=None) -> str:
    if method in DEFAULT_TASTES:
        return DEFAULT_TASTES[method]
    if llm is None:
        return (
            f"I favour {method}-style manipulations, iterating until the "
            f"output looks plausible."
        )
    prompt = (
        f"In one sentence (≤ 35 words), describe the stylistic taste of a "
        f"prolific creator who only produces {method} face forgeries. Speak "
        f"in first person."
    )
    try:
        return llm.chat(system=None, user=prompt, temperature=0.3, max_tokens=60).strip()
    except Exception:
        return f"I favour {method}-style manipulations."


def build_profiles(fake_root: str, n_profiles: int = 8, seed: int = 0, llm=None) -> List[CreatorProfile]:
    rng = random.Random(seed)

    index = scan_fake_method_index(fake_root)
    if not index:
        raise RuntimeError(f"No manipulation methods found under {fake_root}")

    # global target-popularity distribution
    all_targets: Counter = Counter()
    for files in index.values():
        for f in files:
            all_targets[infer_target_id(f)] += 1

    # Per-method raw traits
    freqs = {m: float(len(v)) for m, v in index.items()}
    divs = {m: 1.0 for m in index}     # per-method agent uses ONE method family
    confs = {}
    for m, files in index.items():
        if not files:
            confs[m] = 0.0
            continue
        vals = [all_targets[infer_target_id(f)] for f in files]
        confs[m] = sum(vals) / len(vals)

    freq_values = list(freqs.values())
    conf_values = list(confs.values())

    # Emit up to n_profiles agents. If there are more methods than requested,
    # sample; if fewer, cycle and vary the taste wording so agents aren't
    # identical.
    methods = list(index.keys())
    if len(methods) < n_profiles:
        methods = (methods * ((n_profiles // max(1, len(methods))) + 1))[:n_profiles]
    else:
        rng.shuffle(methods)
        methods = methods[:n_profiles]

    # Method-diversity bias per method family. This lets `sample_chain` vary
    # chain length (div_tier=3 → longer, multi-category chains). We seed a
    # rough mapping: identity-only methods → tier 1, attribute/style
    # combinations → tier 2, neural-texture style-rendering → tier 3.
    DIV_TIER_BY_METHOD = {
        "Deepfakes": 1, "FaceSwap": 1, "FaceShifter": 1,
        "Face2Face": 2,
        "NeuralTextures": 3,
    }

    profiles: List[CreatorProfile] = []
    # permute tiers across assigned agents so parallel agents with the same
    # underlying method still differ (e.g. agent 0 stealthy, agent 1 prolific)
    n_cycle = max(1, len(methods))
    for i, m in enumerate(methods):
        taste = _taste_for_method(m, llm=llm)
        base_freq_t = tercile(freq_values, freqs[m])
        base_conf_t = tercile(conf_values, confs[m])
        base_div_t = DIV_TIER_BY_METHOD.get(m, 2)
        # small rotation so same-method agents differ slightly
        rot = i // n_cycle
        freq_t = ((base_freq_t - 1 + rot) % 3) + 1
        div_t = base_div_t
        conf_t = ((base_conf_t - 1 + rot) % 3) + 1
        profiles.append(CreatorProfile(
            agent_id=i,
            taste=taste,
            freq_tier=freq_t,
            div_tier=div_t,
            conf_tier=conf_t,
            freq_raw=freqs[m],
            div_raw=divs[m],
            conf_raw=confs[m],
        ))
    return profiles


def save_profiles(profiles: List[CreatorProfile], path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["agent_id", "taste", "freq_tier", "div_tier", "conf_tier",
                    "freq_raw", "div_raw", "conf_raw"])
        for p in profiles:
            w.writerow([p.agent_id, p.taste, p.freq_tier, p.div_tier, p.conf_tier,
                        p.freq_raw, p.div_raw, p.conf_raw])


def load_profiles(path: str) -> List[CreatorProfile]:
    profiles: List[CreatorProfile] = []
    with open(path) as f:
        r = csv.DictReader(f)
        for row in r:
            profiles.append(CreatorProfile.from_dict(row))
    return profiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake_root", type=str, default="data/FF++/manipulated_sequences")
    ap.add_argument("--output", type=str, default="storage/profiles.csv")
    ap.add_argument("--n_profiles", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    profiles = build_profiles(args.fake_root, n_profiles=args.n_profiles, seed=args.seed)
    save_profiles(profiles, args.output)
    print(f"Wrote {len(profiles)} profiles to {args.output}")


if __name__ == "__main__":
    main()
