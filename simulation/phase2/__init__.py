"""
Phase-2 OASIS-inspired backend.

Two operating modes:

* `original` (default) — exactly matches the paper's §Phase 2 section:
    * 6 roles (Watcher/Explorer/Critic/Chatter/Poster/GeminiAuditor)
    * 4 action categories (viewing/commenting/sharing/labeling)
    * per-blueprint env, 3 time-steps, no decoys, static follow graph
    * δ labelling via explicit `label_post` + Eq. 6

* `enhanced` (opt-in) — OASIS-faithful extension:
    * population of 6 core + N ordinary agents sampled from persona DB
    * 21 fine-grained actions (same 4 categories, finer subtype)
    * shared env across blueprints, 40-80 time-steps
    * decoy posts for RecSys competition, dynamic follow graph
    * bonus: enables herd-effect / group-polarization analyses

Both modes share the same underlying components below.
"""
from .action import (
    AgentAction, build_prompt, parse_action,
    ORIGINAL_ACTIONS, ENHANCED_ACTIONS, ACTION_NAMES,
    CATEGORIES, action_to_category,
)
from .clock import Clock, activated_now
from .decoy_generator import generate_decoys, seed_decoys_into_platform
from .mini_platform import MiniPlatform
from .persona_db import Persona, build_population
from .population_env import PopulationEnv
from .recsys import rec_sys_hot_score, rec_sys_personalized
from .social_env import SocialEnv  # legacy per-bp class, still used internally
from .verdict_aggregator import aggregate_verdict, apply_eq6

ACTIONS = ACTION_NAMES

__all__ = [
    "AgentAction", "build_prompt", "parse_action",
    "ORIGINAL_ACTIONS", "ENHANCED_ACTIONS", "ACTION_NAMES", "ACTIONS",
    "CATEGORIES", "action_to_category",
    "Clock", "activated_now",
    "MiniPlatform",
    "Persona", "build_population",
    "PopulationEnv", "SocialEnv",
    "generate_decoys", "seed_decoys_into_platform",
    "rec_sys_hot_score", "rec_sys_personalized",
    "aggregate_verdict", "apply_eq6",
]
