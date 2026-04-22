"""
Phase-2 Social Interaction Trajectory Collection.

Implements the 5 regular roles (Watcher / Explorer / Critic / Chatter /
Poster) plus the adversarial Gemini Auditor. A SocialArena orchestrates a
multi-round thread, then the ThreadLabeler distils a dominant claim and
applies the δ(x', c') labelling function from Eq. 6 of the paper.
"""
import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union

from PIL import Image

from .prompts import SOCIAL_ROLE_PROMPT, SOCIAL_ROLE_SYSTEMS, THREAD_CLAIM_PROMPT


@dataclass
class ThreadTurn:
    role: str
    text: str


@dataclass
class SocialThread:
    blueprint_id: int
    turns: List[ThreadTurn] = field(default_factory=list)
    final_claim: str = ""
    claim_type: str = "uncertain"  # authentic|forged|uncertain

    def as_text(self) -> str:
        return "\n".join(f"{t.role}: {t.text}" for t in self.turns)


class SocialAgent:
    def __init__(self, role: str, llm_client):
        assert role in SOCIAL_ROLE_SYSTEMS, f"unknown social role: {role}"
        self.role = role
        self.llm = llm_client
        self.system = SOCIAL_ROLE_SYSTEMS[role]

    def speak(
        self,
        thread_so_far: str,
        caption: str,
        images: Optional[List[Union[str, Image.Image]]] = None,
    ) -> str:
        user_prompt = SOCIAL_ROLE_PROMPT.format(
            thread_so_far=thread_so_far or "(no comments yet)",
            caption=caption,
            role_name=self.role,
        )
        try:
            if images:
                return self.llm.chat_multimodal(
                    system=self.system,
                    prompt=user_prompt,
                    images=images,
                    temperature=0.75,
                    max_tokens=700,
                ).strip()
            return self.llm.chat(
                system=self.system,
                user=user_prompt,
                temperature=0.75,
                max_tokens=700,
            ).strip()
        except Exception as e:
            return f"[{self.role} could not respond: {e}]"


class SocialArena:
    """
    Runs a multi-round thread over one blueprint.

    A round = every role speaks once, in a fixed order with an optional
    injection of the Gemini Auditor in the middle to seed adversarial claims.
    """

    DEFAULT_ORDER = ["Watcher", "Explorer", "Critic", "GeminiAuditor", "Chatter", "Poster"]

    def __init__(self, args, llm_client):
        self.args = args
        self.llm = llm_client
        roles = list(self.DEFAULT_ORDER)
        if not args.enable_gemini_auditor and "GeminiAuditor" in roles:
            roles.remove("GeminiAuditor")
        roles = roles[: args.n_social_agents]
        self.agents = [SocialAgent(r, llm_client) for r in roles]

    def run(
        self,
        blueprint_id: int,
        caption: str,
        image: Optional[Union[str, Image.Image]] = None,
    ) -> SocialThread:
        thread = SocialThread(blueprint_id=blueprint_id)
        images = [image] if image is not None else None

        for _ in range(self.args.social_rounds):
            for agent in self.agents:
                reply = agent.speak(thread.as_text(), caption, images=images)
                thread.turns.append(ThreadTurn(role=agent.role, text=reply))
        return thread


class ThreadLabeler:
    """
    Distil final claim from the thread and apply δ(x', c').

    δ = 1 denotes a text-image MISMATCH (i.e. a hard NEGATIVE for a
    consistency detector) as in paper Eq. 6:
      δ = 1 if (y=1 and claim=authentic) or (y=0 and claim=forged)
      δ = 0 otherwise (aligned / corrected)

    Optionally uses a LlavaJudge (fine-tuned LLaVA checkpoint) to OVERRIDE the LLM-
    summarised claim_type when the judge is highly confident (> 0.8). This
    grounds Phase-2 labels in a model trained on real forgery artefacts.
    """

    def __init__(self, llm_client, llava_judge=None, override_confidence: float = 0.8):
        self.llm = llm_client
        self.llava_judge = llava_judge
        self.override_conf = override_confidence

    def summarise(self, thread: SocialThread, image_path: Optional[str] = None) -> SocialThread:
        prompt = THREAD_CLAIM_PROMPT.format(thread=thread.as_text())
        try:
            resp = self.llm.chat(system=None, user=prompt, temperature=0.1, max_tokens=800)
        except Exception as e:
            thread.final_claim = f"[labeler error: {e}]"
            thread.claim_type = "uncertain"
            return thread

        claim, ctype = self._parse(resp)
        thread.final_claim = claim
        thread.claim_type = ctype

        # Optional model-grounded override via LlavaJudge
        if self.llava_judge is not None and image_path and claim:
            try:
                j = self.llava_judge.judge_consistency(image_path, claim)
                if j.get("confidence", 0.0) >= self.override_conf:
                    # If judge says inconsistent, we flip to opposite of the
                    # dominant textual claim.
                    if not j["consistent"]:
                        thread.claim_type = "forged" if ctype == "authentic" else "authentic"
                        thread.final_claim = (
                            thread.final_claim
                            + f" [LlavaJudge override: {j['reason']}]"
                        )
            except Exception as e:
                print(f"[ThreadLabeler] judge override skipped: {e}")
        return thread

    @staticmethod
    def _parse(resp: str):
        claim = ""
        ctype = "uncertain"
        for line in resp.splitlines():
            s = line.strip()
            if s.upper().startswith("CLAIM:"):
                claim = s.split(":", 1)[1].strip()
            elif s.upper().startswith("CLAIM_TYPE:"):
                c = s.split(":", 1)[1].strip().lower()
                if c in ("authentic", "forged", "uncertain"):
                    ctype = c
        return claim, ctype

    @staticmethod
    def apply_delta(y: int, claim_type: str) -> int:
        """
        y=1 → image is forged
        claim_type=authentic → text insists on authenticity
        Return δ per Eq. 6.
        """
        if y == 1 and claim_type == "authentic":
            return 1
        if y == 0 and claim_type == "forged":
            return 1
        return 0


def dump_thread(thread: SocialThread, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    obj = {
        "blueprint_id": thread.blueprint_id,
        "turns": [t.__dict__ for t in thread.turns],
        "final_claim": thread.final_claim,
        "claim_type": thread.claim_type,
    }
    with open(path, "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
