"""
SocialEnv — OASIS-inspired orchestrator.

Replaces the linear round-robin SocialArena of Phase 2.

Lifecycle for one forged blueprint:
    env = SocialEnv(args, llm_client)
    env.seed_network(roles=["Watcher","Explorer","Critic","Chatter","Poster",
                             "GeminiAuditor", ...])
    post_id = env.publish(image_path, caption, role="Poster")
    env.run(steps=N)
    thread = env.distil_thread(post_id)    # feeds ThreadLabeler

Agent activation is probabilistic:
    * The Poster is always active at t=0
    * All others are activated per-step with probability proportional to
      their 24-dim hourly vector AND the RecSys relevance of the post
    * Each activated agent picks ONE action from the 6 via LLM

The environment stores every interaction in SQLite; `distil_thread` builds a
flat timeline suitable for our existing ThreadLabeler.
"""
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .action import AgentAction, build_prompt, parse_action, ACTION_NAMES
from .clock import Clock, activated_now
from .mini_platform import MiniPlatform
from .recsys import rec_sys_personalized


ACTIONS = ACTION_NAMES   # re-export


# ---------------------------------------------------------------------------
DEFAULT_ROLES = [
    # name            , bio                                              , hourly (24)
    ("Watcher",        "Casual scroller who likes aesthetic posts.",
     [0.1, 0.05, 0.05, 0.05, 0.1, 0.1, 0.2, 0.3, 0.4, 0.4,
      0.4, 0.4, 0.5, 0.6, 0.6, 0.5, 0.5, 0.6, 0.7, 0.7,
      0.6, 0.4, 0.3, 0.2]),
    ("Explorer",       "Cross-references similar posts to spot inconsistencies.",
     [0.05] * 6 + [0.3, 0.4, 0.5, 0.5] + [0.5] * 8 + [0.5, 0.5, 0.4, 0.3, 0.2, 0.1]),
    ("Critic",         "Sceptical quality assessor; hunts forgery artefacts.",
     [0.05, 0.05, 0.05, 0.05, 0.1, 0.2, 0.4, 0.5] + [0.6] * 10 + [0.4, 0.3, 0.2, 0.1, 0.1, 0.1]),
    ("Chatter",        "Easily swayed by other commenters.",
     [0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.2, 0.3, 0.3, 0.3,
      0.3, 0.3, 0.4, 0.5, 0.5, 0.5, 0.5, 0.5, 0.6, 0.6,
      0.6, 0.5, 0.4, 0.3]),
    ("Poster",         "Posts rare content from niche sources.",
     [0.3] * 24),
    ("GeminiAuditor",  "Adversarial auditor — contradicts the Critic using fabricated authority.",
     [0.0] * 8 + [0.3, 0.4, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05]),
]


@dataclass
class AgentRecord:
    user_id: int
    role: str
    name: str
    bio: str
    hourly_vec: List[float] = field(default_factory=lambda: [0.5] * 24)


# ---------------------------------------------------------------------------
class SocialEnv:
    def __init__(self, args, llm_client, db_path: Optional[str] = None):
        self.args = args
        self.llm = llm_client
        self.clock = Clock(k=args.__dict__.get("clock_k", 60))
        self.platform = MiniPlatform(db_path=db_path or ":memory:")
        self.agents: Dict[int, AgentRecord] = {}
        self._rng = random.Random(getattr(args, "seed", 0))
        self._max_llm_tokens = getattr(args, "phase2_max_tokens", 700)

    # ------------------------------------------------------------------
    # network setup
    # ------------------------------------------------------------------
    def seed_network(self, n_watchers: int = 2, n_explorers: int = 1,
                     n_chatters: int = 2) -> None:
        """Register the 6 core roles plus some extra Watchers/Chatters."""
        uid = 0
        pool = list(DEFAULT_ROLES)
        for role, bio, hv in pool:
            rec = AgentRecord(user_id=uid, role=role, name=role + "_0",
                              bio=bio, hourly_vec=hv)
            self.agents[uid] = rec
            followers = {"Poster": 5000, "Critic": 800, "GeminiAuditor": 1500}.get(role, 50)
            self.platform.register_user(uid, rec.name, role, bio,
                                         followers_count=followers,
                                         hourly_vec=hv)
            uid += 1
        # extras
        for i in range(n_watchers):
            role = "Watcher"; hv = pool[0][2]
            self.agents[uid] = AgentRecord(uid, role, f"{role}_{i+1}",
                                           "Casual scroller.", hv)
            self.platform.register_user(uid, f"{role}_{i+1}", role,
                                         "Casual scroller.", 30, hv)
            uid += 1
        for i in range(n_explorers):
            role = "Explorer"; hv = pool[1][2]
            self.agents[uid] = AgentRecord(uid, role, f"{role}_{i+1}",
                                           "Analytical.", hv)
            self.platform.register_user(uid, f"{role}_{i+1}", role,
                                         "Analytical.", 200, hv)
            uid += 1
        for i in range(n_chatters):
            role = "Chatter"; hv = pool[3][2]
            self.agents[uid] = AgentRecord(uid, role, f"{role}_{i+1}",
                                           "Influenceable.", hv)
            self.platform.register_user(uid, f"{role}_{i+1}", role,
                                         "Influenceable.", 80, hv)
            uid += 1

        # simple follow graph: everyone follows the Poster; Chatters follow Critic
        poster_id = next(u for u, a in self.agents.items() if a.role == "Poster")
        critic_id = next(u for u, a in self.agents.items() if a.role == "Critic")
        for uid_, rec in self.agents.items():
            if uid_ != poster_id:
                self.platform.follow(uid_, poster_id)
            if rec.role == "Chatter":
                self.platform.follow(uid_, critic_id)

    # ------------------------------------------------------------------
    # posting
    # ------------------------------------------------------------------
    def publish(self, image_path: str, caption: str, role: str = "Poster") -> int:
        uid = next((u for u, a in self.agents.items() if a.role == role),
                   next(iter(self.agents)))
        return self.platform.create_post(uid, caption, image_path)

    # ------------------------------------------------------------------
    # simulation loop
    # ------------------------------------------------------------------
    def run(self, post_id: int, steps: int = 3) -> None:
        for _ in range(steps):
            self.clock.step(1)
            self._tick(post_id)

    def _tick(self, post_id: int) -> None:
        """One simulation step: activate agents, each picks an action."""
        post = self.platform.get_post(post_id)
        if post is None:
            return
        # enrich post with author meta for RecSys / prompts
        author = self.platform.get_user(post["user_id"]) or {}
        post["author_name"] = author.get("name", "?")
        post["author_role"] = author.get("role", "?")
        post["author_followers"] = author.get("followers_count", 0)

        # activation: hourly vec × RecSys relevance to each agent's bio
        for uid, rec in list(self.agents.items()):
            if uid == post["user_id"]:
                continue
            if not activated_now(rec.hourly_vec, self.clock, self._rng):
                continue

            # RecSys: in this tick we only have one post, so we always show
            # it — but we DO rank based on bio similarity to filter out
            # uninterested agents when there are multiple candidate posts.
            candidates = [post] + [p for p in self.platform.get_all_posts()
                                   if p["id"] != post["id"]]
            ranked = rec_sys_personalized(rec.bio, candidates,
                                          top_k=1,
                                          exclude_user_id=uid)
            if not ranked or ranked[0]["id"] != post["id"]:
                continue  # agent's feed doesn't surface this post

            self._act(uid, rec, post)

    def _act(self, uid: int, rec: AgentRecord, post: Dict[str, Any]) -> None:
        # assemble recent comments context
        comments = self.platform.get_comments(post["id"])[-5:]
        recent_ctx = "\n".join(
            f"  [{c['author_role']}:{c['author_name']}] {c['content']}"
            for c in comments
        ) or "  (no comments yet)"

        mode = getattr(self.args, "phase2_mode", "original")
        user_meta = self.platform.get_user(uid) or {}
        prompt = build_prompt(
            role=rec.role, name=rec.name, bio=rec.bio,
            user_followers=user_meta.get("followers_count", 0),
            skepticism=getattr(rec, "skepticism", 0.5),
            herd_bias=getattr(rec, "herd_bias", 0.5),
            post=post, recent_comments=recent_ctx,
            mode=mode,
        )
        try:
            raw = self.llm.chat(system=None, user=prompt,
                                temperature=0.7, max_tokens=self._max_llm_tokens)
        except Exception as e:
            print(f"[SocialEnv] agent {rec.name} LLM error: {e}")
            return
        action = parse_action(raw, default_post_id=post["id"], mode=mode)
        self._dispatch(uid, rec, post, action)

    # ------------------------------------------------------------------
    def _dispatch(self, uid: int, rec: AgentRecord,
                  post: Dict[str, Any], action: AgentAction) -> None:
        pid = action.target if action.target else post["id"]
        a = action.action
        if a == "like":
            self.platform.like(uid, pid, "like")
        elif a == "dislike":
            self.platform.like(uid, pid, "dislike")
        elif a in ("comment", "create_comment"):
            self.platform.create_comment(uid, pid, action.content or "(empty)")
        elif a == "repost" or a == "quote_post":
            self.platform.repost(uid, pid, note=action.content)
        elif a == "label_post":
            # explicit verdict — stored only as trace; verdict_aggregator reads it
            self.platform._trace(uid, "label_post", "post", pid,
                                 {"label": (action.label or "uncertain").lower(),
                                  "reason": action.reason or ""})
        elif a == "follow":
            self.platform.follow(uid, post["user_id"])
        else:  # do_nothing
            self.platform._trace(uid, "do_nothing", "post", pid, {})

    # ------------------------------------------------------------------
    # distillation
    # ------------------------------------------------------------------
    def distil_thread(self, post_id: int) -> Dict[str, Any]:
        """Return a structured timeline for the ThreadLabeler."""
        tl = self.platform.get_timeline(post_id)
        # flatten into role:text turns for backwards compat
        turns = []
        for a in tl.get("actions", []):
            if a["action"] == "create_post":
                turns.append({"role": a["actor_role"], "text": a["payload"].get("content", "")})
            elif a["action"] == "create_comment":
                turns.append({"role": a["actor_role"],
                              "text": a["payload"].get("content", "")})
            elif a["action"] in ("like", "dislike"):
                turns.append({"role": a["actor_role"],
                              "text": f"[{a['action']}d the post]"})
            elif a["action"] == "repost":
                turns.append({"role": a["actor_role"],
                              "text": "[reposted]"})
        return {
            "post_id": post_id,
            "post": tl.get("post", {}),
            "actions": tl.get("actions", []),
            "turns": turns,
        }

    def close(self):
        self.platform.close()
