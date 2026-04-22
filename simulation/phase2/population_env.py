"""
PopulationEnv — OASIS-faithful shared environment for Phase 2 (enhanced mode).

Key differences from SocialEnv:
  * ONE MiniPlatform instance persists across ALL blueprints.
  * Population seeded ONCE: N_core = 6, N_ordinary = args.phase2_n_ordinary.
  * Decoy posts injected at init to create RecSys competition.
  * Dynamic follow graph: follow/unfollow/mute actions really mutate state.
  * Per-post verdict aggregation via verdict_aggregator (not ThreadLabeler).
  * Optional finalise step where every agent who saw the post must
    `label_post` with {real|fake|uncertain} (used for voting).

Both modes (original, enhanced) go through this class — mode only
toggles: (i) decoy posts on/off, (ii) action catalogue shown to LLM, (iii)
whether forced-voting step is added, (iv) shared vs per-bp env.
"""
import json
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .action import AgentAction, build_prompt, parse_action, ORIGINAL_ACTIONS
from .clock import Clock, activated_now
from .decoy_generator import seed_decoys_into_platform
from .mini_platform import MiniPlatform
from .persona_db import Persona, build_population
from .recsys import rec_sys_personalized, rec_sys_hot_score
from .verdict_aggregator import aggregate_verdict, apply_eq6


# ---------------------------------------------------------------------------
@dataclass
class ActivationSnapshot:
    post_id: int
    t: int
    actor_uid: int
    actor_role: str
    action: str
    target: Optional[int]


class PopulationEnv:
    def __init__(self, args, llm_client, db_path: Optional[str] = None):
        self.args = args
        self.llm = llm_client
        self.mode = getattr(args, "phase2_mode", "original") or "original"
        # getattr returns the None default if the attribute was set to None
        # explicitly (CLI flags with action='store_true' default=None give
        # None). Collapse None to the mode-specific default.
        def _or(v, fallback):
            return v if v is not None else fallback

        enhanced = (self.mode == "enhanced")
        self.shared = bool(_or(getattr(args, "phase2_shared_env", None), enhanced))
        self.decoy_n = int(_or(getattr(args, "phase2_decoy_posts", None),
                               50 if enhanced else 0))
        self.dynamic_graph = bool(_or(getattr(args, "phase2_dynamic_graph", None),
                                      enhanced))
        self.time_steps = int(_or(getattr(args, "phase2_steps", None),
                                  40 if enhanced else 5))
        self.n_ordinary = int(_or(getattr(args, "phase2_n_ordinary", None),
                                  50 if enhanced else 0))
        self.force_vote = bool(_or(getattr(args, "phase2_force_vote", None), True))

        self.clock = Clock(k=int(getattr(args, "clock_k", 60)))
        self.platform = MiniPlatform(db_path=db_path or ":memory:")
        self.personas: Dict[int, Persona] = {}
        self._rng = random.Random(getattr(args, "seed", 0))
        self._max_llm_tokens = int(getattr(args, "phase2_max_tokens", 700))
        # per-agent memory — last N (post_id, my_action, notes) tuples
        self._agent_memory: Dict[int, List[Dict[str, Any]]] = {}
        # all forgery posts tracked so we can aggregate at the end
        self.forgery_post_ids: List[int] = []

    # ------------------------------------------------------------------
    def seed_population(self) -> None:
        pop = build_population(
            n_core=6,
            n_ordinary=self.n_ordinary,
            seed=getattr(self.args, "seed", 0),
        )
        for p in pop:
            self.personas[p.user_id] = p
            self.platform.register_user(
                p.user_id, p.name, p.role, p.bio,
                followers_count=p.followers,
                hourly_vec=p.hourly_vec,
            )
        # simple scale-free-ish follow graph:
        # every ordinary user follows Poster & Critic w/ prob 0.5
        poster_id = next(u for u, p in self.personas.items() if p.role == "Poster")
        critic_id = next(u for u, p in self.personas.items() if p.role == "Critic")
        for uid, p in self.personas.items():
            if uid == poster_id:
                continue
            if self._rng.random() < 0.5:
                self.platform.follow(uid, poster_id)
            if p.role in ("Chatter", "Watcher") and self._rng.random() < 0.5:
                self.platform.follow(uid, critic_id)

    def seed_decoys(self) -> None:
        if self.decoy_n <= 0:
            return
        # decoys authored by ordinary Watchers/Chatters if available, else Poster
        authors = [u for u, p in self.personas.items()
                   if p.role in ("Watcher", "Chatter")]
        if not authors:
            authors = [next(iter(self.personas))]
        seed_decoys_into_platform(self.platform, authors,
                                   n=self.decoy_n,
                                   seed=getattr(self.args, "seed", 0))

    # ------------------------------------------------------------------
    def publish_forgery(self, image_path: str, caption: str,
                         role: str = "Poster") -> int:
        uid = next((u for u, p in self.personas.items() if p.role == role),
                   next(iter(self.personas)))
        pid = self.platform.create_post(uid, caption, image_path=image_path)
        self.forgery_post_ids.append(pid)
        return pid

    # ------------------------------------------------------------------
    def run_time_steps(self, post_id: int, n_steps: Optional[int] = None) -> None:
        """Run simulation centred on `post_id`. At each tick, probabilistically
        activate each agent; activated agent gets a RecSys feed (possibly
        excluding this post) and picks one action.
        """
        n_steps = n_steps or self.time_steps
        for t in range(n_steps):
            self.clock.step(1)
            self._tick(post_id, t, final=(t == n_steps - 1))

    def _tick(self, post_id: int, t: int, final: bool = False) -> None:
        post = self.platform.get_post(post_id)
        if post is None:
            return
        author = self.platform.get_user(post["user_id"]) or {}
        post["author_name"] = author.get("name", "?")
        post["author_role"] = author.get("role", "?")
        post["author_followers"] = author.get("followers_count", 0)

        # Iterate agents with Critic first (so their labels are visible to
        # Chatter/GeminiAuditor, enabling herd / contradiction dynamics).
        _role_priority = {
            "Critic": 0, "Explorer": 1, "Watcher": 2, "Chatter": 3,
            "GeminiAuditor": 4, "Poster": 5,
        }
        ordered = sorted(self.personas.items(),
                         key=lambda x: _role_priority.get(x[1].role, 99))
        for uid, persona in ordered:
            if uid == post["user_id"]:
                continue
            # base activation gate (hourly vec)
            active = activated_now(persona.hourly_vec, self.clock, self._rng)
            # modulated by persona.activation_prob
            if self._rng.random() > persona.activation_prob:
                active = False
            if final and self.force_vote:
                active = True  # everyone must vote at the end
            if not active:
                continue

            # RecSys — in enhanced mode with decoys this matters
            feed = self._feed_for(uid, persona)
            # Check if target post is in the agent's feed (maybe skipped)
            seen = any(p["id"] == post_id for p in feed) or final
            if not seen:
                continue

            self._act(uid, persona, post, final=final)

    # ------------------------------------------------------------------
    def _feed_for(self, uid: int, persona: Persona) -> List[Dict[str, Any]]:
        """Top-k feed: 5 in-network (hot score) + 5 out-of-network (interest)."""
        all_posts = self.platform.get_all_posts()
        if not all_posts:
            return []
        in_network_uids = set(self.platform._conn.execute(
            "SELECT followed FROM follows WHERE follower=?", (uid,)
        ).fetchall())
        in_network_uids = {r[0] for r in in_network_uids}
        in_net = [p for p in all_posts if p["user_id"] in in_network_uids]
        out_net = [p for p in all_posts if p["user_id"] not in in_network_uids and p["user_id"] != uid]
        in_top = rec_sys_hot_score(in_net, top_k=5)
        out_top = rec_sys_personalized(persona.bio, out_net, top_k=5,
                                         exclude_user_id=uid)
        return in_top + out_top

    def _recent_comments_ctx(self, post_id: int, k: int = 5,
                              include_labels: bool = True) -> str:
        lines = []
        cs = self.platform.get_comments(post_id)[-k:]
        for c in cs:
            lines.append(f"  [{c['author_role']}:{c['author_name']} COMMENT] {c['content']}")
        if include_labels:
            # labels committed so far on this post (crucial for GeminiAuditor
            # to know what Critic has voted, so it can contradict)
            rows = self.platform._conn.execute(
                "SELECT t.payload, u.name, u.role "
                "FROM traces t LEFT JOIN users u ON t.user_id=u.id "
                "WHERE t.action='label_post' AND t.target_id=? ORDER BY t.ts",
                (post_id,)
            ).fetchall()
            import json as _J
            for r in rows:
                try:
                    payload = _J.loads(r["payload"] or "{}")
                    lbl = payload.get("label", "?")
                except Exception:
                    lbl = "?"
                lines.append(f"  [{r['role']}:{r['name']} LABELLED] {lbl}")
        return "\n".join(lines) if lines else "  (no comments yet)"

    def _chatter_herd(self, post_id: int) -> str:
        """Chatter fallback: look at Critics' label votes already on the post.
        If ≥ 1 Critic has labelled 'fake', herd toward fake. Else default 'real'.
        """
        rows = self.platform._conn.execute(
            "SELECT t.payload, u.role FROM traces t "
            "LEFT JOIN users u ON t.user_id=u.id "
            "WHERE t.action='label_post' AND t.target_id=?",
            (post_id,)
        ).fetchall()
        import json as _J
        critic_fake = 0
        critic_real = 0
        for r in rows:
            if r["role"] != "Critic":
                continue
            try:
                payload = _J.loads(r["payload"] or "{}")
                lbl = payload.get("label", "").lower()
            except Exception:
                continue
            if lbl == "fake":
                critic_fake += 1
            elif lbl == "real":
                critic_real += 1
        if critic_fake >= 1 and critic_fake > critic_real:
            return "fake"
        if critic_real >= 1 and critic_real > critic_fake:
            return "real"
        return "real"   # fallback when Critics haven't spoken yet

    def _own_history_ctx(self, uid: int) -> str:
        mem = self._agent_memory.get(uid, [])[-3:]
        if not mem:
            return "  (none)"
        return "\n".join(
            f"  @t{m['t']} on post#{m['post']}: {m['action']} — "
            f"{(m.get('reason') or '')[:80]}"
            for m in mem
        )

    def _act(self, uid: int, persona: Persona, post: Dict[str, Any],
              final: bool = False) -> None:
        prompt = build_prompt(
            role=persona.role, name=persona.name, bio=persona.bio,
            user_followers=persona.followers,
            skepticism=persona.skepticism,
            herd_bias=persona.herd_bias,
            post=post,
            recent_comments=self._recent_comments_ctx(post["id"]),
            own_history=self._own_history_ctx(uid),
            mode=self.mode,
            require_label=final and self.force_vote,
        )
        try:
            raw = self.llm.chat(system=None, user=prompt,
                                temperature=0.7, max_tokens=self._max_llm_tokens)
        except Exception as e:
            print(f"[PopulationEnv] {persona.name} LLM error: {e}")
            return
        action = parse_action(raw, default_post_id=post["id"], mode=self.mode)
        # If we're in the final forced-vote step but got do_nothing / no label,
        # retry once with a more constrained prompt.
        if final and self.force_vote and (action.action != "label_post"):
            retry_prompt = prompt + (
                "\n\n---\nRETRY: your previous response did not include a "
                "`label_post`. RESPOND ONLY with a single JSON object of the form "
                '{"action":"label_post","label":"real|fake|uncertain","reason":"..."}.'
            )
            try:
                raw = self.llm.chat(system=None, user=retry_prompt,
                                    temperature=0.2, max_tokens=300)
                action = parse_action(raw, default_post_id=post["id"], mode=self.mode)
            except Exception:
                pass
            # Last-resort fallback — role-specific defaults ONLY where the
            # role is confidently opinionated; for GeminiAuditor we ABSTAIN
            # (better to have Critic win a silent round than fake adversaries).
            if action.action != "label_post":
                # Chatter follows observed Critic labels (herd dynamics).
                chatter_bias = self._chatter_herd(post["id"])

                role_fallback = {
                    "GeminiAuditor": None,        # abstain on silence
                    "Critic":        "fake",      # hunts artefacts by default
                    "Explorer":      "uncertain" if persona.skepticism < 0.5 else "fake",
                    "Chatter":       chatter_bias,   # dynamic — see below
                    "Watcher":       "real",
                    "Poster":        None,        # abstain (Poster doesn't vote)
                }
                bias = role_fallback.get(persona.role, None)
                if bias is None:
                    # genuine abstain — record but don't count
                    self.platform._trace(uid, "do_nothing", "post", post["id"],
                                         {"reason": f"(abstained by {persona.role})"})
                    return
                action = AgentAction(
                    action="label_post", target=post["id"],
                    label=bias,
                    reason=f"(auto-fallback from {persona.role})",
                )
        # memoise
        self._agent_memory.setdefault(uid, []).append({
            "t": self.clock.time_step, "post": post["id"],
            "action": action.action, "reason": action.reason,
        })
        self._dispatch(uid, persona, post, action)

    # ------------------------------------------------------------------
    def _dispatch(self, uid: int, persona: Persona,
                   post: Dict[str, Any], action: AgentAction) -> None:
        pid = action.target if action.target else post["id"]
        a = action.action
        plat = self.platform

        if a in ("like", "unlike"):
            plat.like(uid, pid, "like")
        elif a in ("dislike", "undo_dislike"):
            plat.like(uid, pid, "dislike")
        elif a == "create_comment":
            plat.create_comment(uid, pid, action.content or "(empty)")
        elif a == "repost" or a == "quote_post":
            plat.repost(uid, pid, note=action.content)
        elif a == "label_post":
            plat._trace(uid, "label_post", "post", pid,
                        {"label": (action.label or "uncertain").lower(),
                         "reason": action.reason or ""})
        elif a == "follow" and self.dynamic_graph:
            plat.follow(uid, post["user_id"])
        elif a == "unfollow" and self.dynamic_graph:
            plat._exec("DELETE FROM follows WHERE follower=? AND followed=?",
                       (uid, post["user_id"]))
        elif a == "mute" and self.dynamic_graph:
            plat._trace(uid, "mute", "user", post["user_id"], {})
        elif a in ("refresh", "trend", "do_nothing"):
            plat._trace(uid, a, "post", pid, {})
        elif a in ("like_comment", "dislike_comment",
                   "unlike_comment", "undo_dislike_comment"):
            # comment likes — we stash as a trace; simple agg reads this
            plat._trace(uid, a, "comment", pid, {})
        elif a in ("search_posts", "search_users", "create_post"):
            plat._trace(uid, a, "post", pid, {"query": action.content or ""})

    # ------------------------------------------------------------------
    def aggregate_all(self) -> Dict[int, Dict[str, Any]]:
        """Return {post_id: verdict_dict} for all forgery posts."""
        out = {}
        for pid in self.forgery_post_ids:
            out[pid] = aggregate_verdict(self.platform, pid,
                                           llm_client=self.llm,
                                           classify_comments=True)
        return out

    def dump_timeline(self, post_id: int) -> Dict[str, Any]:
        """Extract a serialisable timeline for one post."""
        tl = self.platform.get_timeline(post_id)
        turns = []
        for a in tl.get("actions", []):
            payload = a.get("payload") or {}
            if a["action"] == "create_post":
                turns.append({"role": a["actor_role"], "text": payload.get("content", "")})
            elif a["action"] == "create_comment":
                turns.append({"role": a["actor_role"],
                              "text": payload.get("content", "")})
            elif a["action"] in ("like", "dislike", "repost"):
                turns.append({"role": a["actor_role"],
                              "text": f"[{a['action']}d the post]"})
            elif a["action"] == "label_post":
                turns.append({"role": a["actor_role"],
                              "text": f"[labelled as {payload.get('label','?')}]"})
        tl["turns"] = turns
        return tl

    def close(self):
        self.platform.close()
