"""
Decoy-post pool. Injected into MiniPlatform in `enhanced` mode so RecSys has
real competition — not every forgery gets equal attention.

We DO NOT generate these via LLM at runtime (too costly). Instead we pre-seed
from a small rotating bank of templates, filled with random persona names and
topics. The content is neutral social-media chatter, not face forgery.

In original mode decoy generation is skipped entirely.
"""
import random
import time
from typing import List


DECOY_TEMPLATES = [
    "Just tried {food} for the first time — not bad! 🍜",
    "Morning run in {city} was perfect. 8k in 42 min. Anyone wants to join Saturday?",
    "{team} pulled off a wild comeback last night. What a game!",
    "Reading {book} again. The third act hits different as an adult.",
    "Work-from-home setup finally sorted. Productivity is up.",
    "Vacation plans collapsed — anyone has a cheap trip idea for next weekend?",
    "Why is public transit in {city} always like this… 30 min delay.",
    "New coffee shop on {street}. 5/5 latte art.",
    "Anyone else can't sleep tonight?",
    "Finally finished my thesis draft. Supervisor had opinions.",
    "{actor} in the new {movie} — chef's kiss.",
    "Update on the apartment hunt: still a mess.",
    "Tried that AI image generator everyone's talking about. Uncanny valley for days.",
    "Rain again. Third day straight.",
    "{band} new album is criminally underrated.",
    "Best pizza in {city}? Go.",
    "Weekend plans? Museum + long walk. Low key.",
    "Kids are finally asleep. Peace at last.",
    "Anyone tried the new {app} update? Thoughts?",
    "Just adopted a cat. Name suggestions?",
]

_TOPICS = {
    "food": ["ramen", "tteokbokki", "dumplings", "bibimbap", "poke bowl"],
    "city": ["Tokyo", "Seoul", "Taipei", "Shanghai", "Hong Kong", "New York"],
    "team": ["the Lakers", "Real Madrid", "Liverpool", "the Warriors", "Bayern"],
    "book": ["1Q84", "Norwegian Wood", "The Three-Body Problem", "Dune"],
    "street": ["Main Street", "5th Ave", "King's Road", "Orchard Road"],
    "actor": ["Timothée Chalamet", "Zendaya", "Song Kang-ho", "Michelle Yeoh"],
    "movie": ["Oppenheimer", "Dune: Part Two", "Past Lives", "Everything Everywhere"],
    "band": ["Radiohead", "Arctic Monkeys", "BLACKPINK", "Tame Impala"],
    "app": ["Instagram", "TikTok", "Discord", "Notion"],
}


def generate_decoys(n: int = 50, seed: int = 0) -> List[str]:
    """Return a list of decoy post contents (strings, no images)."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        t = rng.choice(DECOY_TEMPLATES)
        filled = t.format(**{k: rng.choice(v) for k, v in _TOPICS.items()})
        out.append(filled)
    return out


def seed_decoys_into_platform(platform, author_user_ids: List[int],
                              n: int = 50, seed: int = 0,
                              time_spread_seconds: float = 3600.0):
    """Insert decoys as posts from the given user ids, spread across the
    past `time_spread_seconds` so RecSys recency ranking gets variation.
    """
    rng = random.Random(seed)
    contents = generate_decoys(n=n, seed=seed)
    now = time.time()
    for i, c in enumerate(contents):
        uid = rng.choice(author_user_ids) if author_user_ids else 0
        pid = platform.create_post(uid, c, image_path=None)
        # adjust created_at to spread across the time window
        spread = -(rng.random() * time_spread_seconds)
        platform._exec("UPDATE posts SET created_at=? WHERE id=?",
                       (now + spread, pid))
