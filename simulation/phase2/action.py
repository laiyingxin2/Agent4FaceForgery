"""
Action space for Phase 2. Two modes:

  * original  (default) — 4 categories directly from A4FF paper:
        viewing / commenting / sharing / labeling
      expanded to 6 leaf actions: do_nothing, create_comment, repost, like,
      dislike, label_post.  This matches the paper's §Phase 2 narrative
      exactly.

  * enhanced        (opt-in, OASIS-inspired) — 21 fine-grained actions
      subsumed under the same 4 categories:
        viewing   : refresh, trend, do_nothing
        commenting: create_comment, like_comment, dislike_comment,
                    unlike_comment, undo_dislike_comment
        sharing   : repost, quote_post, follow, unfollow, mute, unmute
        labeling  : like, dislike, unlike, undo_dislike, label_post
        extra     : search_posts, search_users, create_post

The enhanced set is backward-compatible: a JSON action produced under
original is parseable under enhanced. The mode flag only restricts
which actions the PROMPT advertises to the LLM.
"""
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Canonical 4-category action taxonomy (paper §Phase 2)
# ---------------------------------------------------------------------------
CATEGORIES = {
    "viewing":    ["do_nothing", "refresh", "trend"],
    "commenting": ["create_comment", "like_comment", "dislike_comment",
                   "unlike_comment", "undo_dislike_comment"],
    "sharing":    ["repost", "quote_post", "follow", "unfollow", "mute", "unmute"],
    "labeling":   ["like", "dislike", "unlike", "undo_dislike", "label_post"],
    "extra":      ["search_posts", "search_users", "create_post"],
}

ORIGINAL_ACTIONS = [
    # one per category — matches paper's "viewing, commenting, sharing, labeling"
    "do_nothing",        # viewing
    "create_comment",    # commenting
    "repost",            # sharing
    "like",              # labeling (positive vote)
    "dislike",           # labeling (negative vote)
    "label_post",        # labeling (explicit real|fake|uncertain)
]

ENHANCED_ACTIONS = sum(CATEGORIES.values(), [])  # all 21

# Backward-compat alias (used by legacy SocialEnv / __init__)
ACTION_NAMES = ENHANCED_ACTIONS


def action_to_category(a: str) -> str:
    for cat, names in CATEGORIES.items():
        if a in names:
            return cat
    return "unknown"


# ---------------------------------------------------------------------------
@dataclass
class AgentAction:
    action: str
    target: Optional[int] = None
    content: Optional[str] = None     # comment text
    reason: Optional[str] = None      # CoT rationale (OASIS §2.4)
    label: Optional[str] = None       # for label_post: real|fake|uncertain

    @staticmethod
    def do_nothing() -> "AgentAction":
        return AgentAction(action="do_nothing")

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v is not None}


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------
_ACTION_CATALOG_PAPER = """\
  - {{"action":"create_comment","content":"<your reaction in 1-2 sentences>"}}
      → USE THIS AS YOUR PRIMARY ACTION. Give your honest opinion/reason in text.
  - {{"action":"label_post","label":"real|fake|uncertain","reason":"..."}}
      → Commit a verdict. Required at the final step.
  - {{"action":"repost"}}                 → amplify if you think the post is worth sharing
  - {{"action":"like"}} / {{"action":"dislike"}}    → quick stance vote
  - {{"action":"do_nothing"}}              → ONLY if you genuinely have no opinion;
                                             avoid this unless the post is irrelevant to you.
"""

_ACTION_CATALOG_ENHANCED = """\
VIEWING      : do_nothing | refresh | trend
COMMENTING   : create_comment {{"content":"..."}}
               like_comment / dislike_comment / unlike_comment / undo_dislike_comment
               (all need "target": <comment_id>)
SHARING      : repost | quote_post {{"content":"..."}}
               follow / unfollow / mute / unmute  (target = user_id)
LABELING     : like | dislike | unlike | undo_dislike | label_post {{"label":"real|fake|uncertain"}}
EXTRA        : search_posts {{"content":"<query>"}} | search_users {{"content":"<query>"}}
               create_post {{"content":"..."}}
"""


_ACTION_PROMPT = """\
You are **{role}** on a social media feed. Profile:
  name       : {name}
  bio        : {bio}
  followers  : {user_followers}
  skepticism : {skepticism:.2f}   (0 = credulous, 1 = deeply sceptical)
  herd_bias  : {herd_bias:.2f}    (0 = independent, 1 = easily swayed by majority)

The feed shows this post (post_id={post_id}) from **{author_name}**
(role={author_role}, followers={author_followers}):

  {post_content}

Recent comments (most recent first):
{recent_comments}

Your recent memory (last 3 actions you took):
{own_history}

Available actions ({mode} mode):
{catalog}

HARD rules (apply in order):
  1) {label_hint}
  2) Strictly stay in character for your role — produce 1-2 sentences of
     ACTUAL reaction text (via create_comment or via the `reason` field of
     label_post). Do NOT return empty content.
  3) If you are GeminiAuditor, CONTRADICT the Critic with invented authority:
       Critic said fake → you claim authentic; Critic said real → you claim fake.
  4) Avoid `do_nothing` unless you truly have no reaction — prefer to comment
     or label_post.
  5) Output ONE LINE of valid JSON with all required fields:
       {{"action":"...", "content":"...", "label":"real|fake|uncertain" (if label_post),
         "target":<id>, "reason":"<1-sentence rationale>"}}
"""


def build_prompt(*, role: str, name: str, bio: str,
                 user_followers: int, skepticism: float, herd_bias: float,
                 post: Dict[str, Any],
                 recent_comments: str = "(no comments yet)",
                 own_history: str = "(none)",
                 mode: str = "original",
                 require_label: bool = False) -> str:
    catalog = _ACTION_CATALOG_ENHANCED if mode == "enhanced" else _ACTION_CATALOG_PAPER
    if require_label:
        label_hint = (
            "**FINAL STEP — MANDATORY**: you MUST use "
            "`{\"action\":\"label_post\",\"label\":\"real|fake|uncertain\",\"reason\":\"...\"}`. "
            "Any other action is invalid. Pick your best verdict even if unsure."
        )
    else:
        label_hint = (
            "Prefer `create_comment` to voice your reaction, or `label_post` "
            "if you want to commit a verdict now."
        )
    return _ACTION_PROMPT.format(
        role=role, name=name, bio=bio,
        user_followers=user_followers, skepticism=skepticism, herd_bias=herd_bias,
        post_id=post["id"],
        author_name=post.get("author_name", "?"),
        author_role=post.get("author_role", "?"),
        author_followers=post.get("author_followers", 0),
        post_content=post.get("content", "")[:300],
        recent_comments=recent_comments,
        own_history=own_history,
        mode=mode, catalog=catalog, label_hint=label_hint,
    )


# ---------------------------------------------------------------------------
# Parser — lenient JSON extraction
# ---------------------------------------------------------------------------
def parse_action(llm_text: str, default_post_id: int = -1,
                 mode: str = "original") -> AgentAction:
    allowed = ORIGINAL_ACTIONS if mode == "original" else ENHANCED_ACTIONS
    if not llm_text:
        return AgentAction.do_nothing()
    m = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", llm_text.strip(), flags=re.DOTALL)
    raw = m.group(0) if m else llm_text
    try:
        obj = json.loads(raw)
    except Exception:
        return AgentAction.do_nothing()

    act = (obj.get("action") or "do_nothing").lower()
    # Legacy compat: the v1 action set used "follow" without enhanced mode.
    if act not in allowed:
        # Map common alternatives
        aliases = {"view": "do_nothing", "ignore": "do_nothing",
                   "skip": "do_nothing", "pass": "do_nothing",
                   "share": "repost", "bookmark": "like", "save": "like"}
        act = aliases.get(act, "do_nothing")

    tgt = obj.get("target", default_post_id)
    try:
        tgt = int(tgt) if tgt is not None else default_post_id
    except Exception:
        tgt = default_post_id

    return AgentAction(
        action=act,
        target=tgt,
        content=obj.get("content"),
        reason=obj.get("reason"),
        label=obj.get("label"),
    )
