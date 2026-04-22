"""
Persona generator inspired by OASIS §E.1-E.3 (Census-calibrated user creation)
and LLM Economist (ACS-sampled personas).

Personas are generated along four behavioural dimensions rather than census
demographics, since the face-forgery audience is not Census-calibrated:

    age_tier       : young (18-30) / mid (30-50) / old (50+)
    tech_literacy  : low / medium / high       (affects ability to spot fakes)
    skepticism     : float in [0, 1]           (how critical they are)
    herd_bias      : float in [0, 1]           (how easily swayed by majority)

Each persona inherits one of six roles: Watcher / Explorer / Critic /
Chatter / Poster plus the adversarial GeminiAuditor. In `original` mode the
default population is one agent per role (six agents total).

Personas are deterministic given a seed so runs are reproducible.
"""
import random
from dataclasses import dataclass, field
from typing import List, Optional


AGE_TIERS = ["young", "mid", "old"]
TECH_LEVELS = ["low", "medium", "high"]

_ROLE_BIOS = {
    "Watcher":       [
        "Scrolls social media after work; likes aesthetic portraits; rarely "
        "checks sources.",
        "Weekend casual user; reacts to posts with emojis.",
        "Pleasant but uncritical — takes images at face value.",
    ],
    "Explorer":      [
        "Cross-references multiple sources before trusting a post.",
        "Likes to dig into metadata and reverse-image-search.",
        "Patient analytical style; posts thoughtful replies.",
    ],
    "Critic":        [
        "Deeply sceptical; hunts for blending seams and texture artefacts.",
        "Journalist-like tone; flags suspicious media.",
        "Technical background; knows how deepfakes work.",
    ],
    "Chatter":       [
        "Easily swayed by popular opinion; posts quickly.",
        "Emotionally responsive; changes stance when convinced.",
        "Socially active; treats the feed as a conversation.",
    ],
    "Poster":        [
        "Posts rare content from niche sources; chases engagement.",
        "Enjoys being first to share unusual finds.",
        "Content curator style.",
    ],
    "GeminiAuditor": [
        "Self-styled expert with strong opinions; always contrarian.",
        "Claims insider knowledge; doubts mainstream analyses.",
        "Persuasive and authoritative tone, often fabricating sources.",
    ],
}

_ROLE_HOURLY_VECS = {
    "Watcher":       [0.1]*6 + [0.2]*2 + [0.4]*10 + [0.7]*2 + [0.5]*2 + [0.3]*2,
    "Explorer":      [0.05]*6 + [0.3, 0.4, 0.5, 0.5] + [0.5]*8 + [0.5, 0.4, 0.3, 0.2, 0.15, 0.1],
    "Critic":        [0.05]*5 + [0.1, 0.3, 0.5] + [0.6]*10 + [0.4, 0.3, 0.2, 0.1, 0.1, 0.1],
    "Chatter":       [0.2, 0.1]*1 + [0.1]*4 + [0.3]*4 + [0.4]*8 + [0.5]*4 + [0.3]*2,
    "Poster":        [0.3]*24,
    "GeminiAuditor": [0.0]*8 + [0.3, 0.4] + [0.5]*12 + [0.3, 0.1],
}
# make sure 24
for k, v in _ROLE_HOURLY_VECS.items():
    assert len(v) == 24, (k, len(v))


@dataclass
class Persona:
    user_id: int
    role: str
    name: str
    bio: str
    age_tier: str
    tech_literacy: str
    skepticism: float
    herd_bias: float
    followers: int
    hourly_vec: List[float] = field(default_factory=list)
    activation_prob: float = 0.02     # per time-step base prob (modulated by vec)


def _sample_floats(rng: random.Random, loc: float, scale: float = 0.15) -> float:
    v = rng.normalvariate(loc, scale)
    return max(0.0, min(1.0, v))


_ROLE_PRIORS = {
    # (skepticism_loc, herd_loc, tech_loc, follower_loc)
    "Watcher":       (0.25, 0.55, 0.35, 50),
    "Explorer":      (0.60, 0.30, 0.75, 200),
    "Critic":        (0.85, 0.15, 0.85, 800),
    "Chatter":       (0.35, 0.75, 0.45, 80),
    "Poster":        (0.40, 0.30, 0.60, 5000),
    "GeminiAuditor": (0.20, 0.25, 0.65, 1500),
}
_TECH_MAP = {0: "low", 1: "medium", 2: "high"}


# Default council: six core agents — one of each role (5 user roles +
# GeminiAuditor).
_DEFAULT_CORE_MIX = [
    ("Watcher", 1), ("Explorer", 1), ("Critic", 1), ("Chatter", 1),
    ("Poster", 1), ("GeminiAuditor", 1),
]

# Opt-in balanced council that amplifies the Critic camp so Critics have a
# realistic shot at outvoting an aggressive Auditor + herd camp. Useful when
# you want to keep the δ distribution close to 50/50 on small runs. Enable
# via core_mix=BALANCED_CORE_MIX.
BALANCED_CORE_MIX = [
    ("Poster", 1), ("Critic", 2), ("Watcher", 3), ("Chatter", 1),
    ("Explorer", 1), ("GeminiAuditor", 1),
]


def build_population(
    n_core: int = 6,
    n_ordinary: int = 0,
    seed: int = 0,
    role_mix_ordinary: Optional[List[str]] = None,
    core_mix: Optional[List] = None,
) -> List[Persona]:
    """Create a Persona list.

    original mode: n_core=6 with _DEFAULT_CORE_MIX — one Watcher, one
    Explorer, one Critic, one Chatter, one Poster, one GeminiAuditor.

    enhanced mode: on top of core, add N ordinary users sampled from
    {Watcher, Chatter, Explorer} with stochastic priors.

    Callers may override `core_mix` with a list of (role, count) pairs — pass
    `BALANCED_CORE_MIX` for the 8-agent Critic-heavy council.
    """
    rng = random.Random(seed)
    out: List[Persona] = []
    uid = 0

    mix = core_mix if core_mix is not None else _DEFAULT_CORE_MIX
    flat_roles: List[str] = []
    for role, cnt in mix:
        flat_roles.extend([role] * cnt)
    # If caller requested fewer core agents than the mix provides, trim;
    # if they requested more, cycle through the mix.
    if len(flat_roles) < n_core:
        extra = n_core - len(flat_roles)
        pool = [r for r, _ in mix]
        for i in range(extra):
            flat_roles.append(pool[i % len(pool)])
    flat_roles = flat_roles[:n_core]

    for i, role in enumerate(flat_roles):
        sk, hb, tl_loc, fol_loc = _ROLE_PRIORS[role]
        age = rng.choice(AGE_TIERS)
        tech = _TECH_MAP[int(round(_sample_floats(rng, tl_loc) * 2))]
        # multi-instance names: Critic_0, Critic_1, Watcher_0...
        same_role_before = sum(1 for r in flat_roles[:i] if r == role)
        name = f"{role}_{same_role_before}" if flat_roles.count(role) > 1 else f"{role}_core"
        out.append(Persona(
            user_id=uid, role=role, name=name,
            bio=rng.choice(_ROLE_BIOS[role]),
            age_tier=age, tech_literacy=tech,
            skepticism=_sample_floats(rng, sk),
            herd_bias=_sample_floats(rng, hb),
            followers=int(max(1, rng.normalvariate(fol_loc, fol_loc * 0.3))),
            hourly_vec=_ROLE_HOURLY_VECS[role],
            activation_prob=0.1,
        ))
        uid += 1

    # ordinary users
    if n_ordinary > 0:
        pool = role_mix_ordinary or ["Watcher"] * 5 + ["Chatter"] * 3 + ["Explorer"] * 2
        for _ in range(n_ordinary):
            role = rng.choice(pool)
            sk, hb, tl_loc, fol_loc = _ROLE_PRIORS[role]
            variant = rng.choice(_ROLE_BIOS[role])
            age = rng.choice(AGE_TIERS)
            tech = _TECH_MAP[int(round(_sample_floats(rng, tl_loc) * 2))]
            out.append(Persona(
                user_id=uid, role=role, name=f"{role}_{uid}",
                bio=variant,
                age_tier=age, tech_literacy=tech,
                skepticism=_sample_floats(rng, sk),
                herd_bias=_sample_floats(rng, hb),
                followers=max(1, int(rng.normalvariate(fol_loc * 0.2, fol_loc * 0.15))),
                hourly_vec=_ROLE_HOURLY_VECS[role],
                activation_prob=0.02,
            ))
            uid += 1
    return out
