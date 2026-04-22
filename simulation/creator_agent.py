"""
Phase-1 creator agent. Holds a profile, memory, and an action module that
plans + executes a forgery operator chain and writes a caption.

Core action lifecycle:
  Avatar.reaction_to_recommended_items   ->  CreatorAgent.step
  Avatar._reaction                       ->  routed through LLMClient.chat
  Avatar.memory (factual + emotional)    ->  AgentMemory (factual + evaluative)
"""
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from .base.abstract_agent import AbstractAgent
from .memory import AgentMemory
from .profile import CreatorProfile
from .prompts import (
    CREATOR_DESCRIBE_PROMPT,
    CREATOR_PLAN_PROMPT,
    CREATOR_SELF_SCORE_PROMPT,
    CREATOR_SYSTEM,
)
from ..toolbox import OPERATORS, describe_toolbox, sample_chain


@dataclass
class ForgeryBlueprint:
    agent_id: int
    source_path: str
    op_chain: List[Tuple[str, Dict[str, Any]]]
    image_path: str            # where the forged image is written
    caption: str
    delta: int                 # text-image consistency label δ (Eq. 6, creator-side)
    s_llm: float
    s_disc: float
    s_fused: float
    accepted: bool
    ars_phase: str
    meta: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        d = self.__dict__.copy()
        d["op_chain"] = [{"op": op, "params": p} for op, p in self.op_chain]
        return d


class CreatorAgent(AbstractAgent):
    def __init__(self, args, profile: CreatorProfile, llm_client, embed_fn=None):
        super().__init__(args, profile.agent_id)
        self.profile = profile
        self.llm = llm_client
        self.memory = AgentMemory(
            llm_client=llm_client,
            reflection_threshold=args.reflection_threshold,
            k=args.memory_k,
            embed_fn=embed_fn,
        )
        self.rng = __import__("random").Random(args.seed + profile.agent_id)
        self.log_path = os.path.join(args.log_dir, f"creator_{profile.agent_id}.log")
        os.makedirs(args.log_dir, exist_ok=True)

    # ------------------------------------------------------------------
    def _log(self, tag: str, content: str):
        with open(self.log_path, "a") as f:
            f.write(f"[{tag}] {content}\n")

    def _system(self, query_for_memory: str) -> str:
        return CREATOR_SYSTEM.format(
            freq_dsc=self.profile.freq_dsc,
            div_dsc=self.profile.div_dsc,
            conf_dsc=self.profile.conf_dsc,
            taste=self.profile.taste,
            memories=self.memory.format_for_prompt(query_for_memory),
        )

    # ------------------------------------------------------------------
    # action module
    # ------------------------------------------------------------------
    def propose_plan(self, source_info: str) -> List[Tuple[str, Dict[str, Any]]]:
        """
        Ask the LLM for a structured plan, then resolve it against the
        toolbox. Falls back to registry-based sampling if parsing fails.
        """
        sys_prompt = self._system(f"planning a forgery from {source_info}")
        user_prompt = CREATOR_PLAN_PROMPT.format(
            max_chain=self.args.max_tool_chain,
            toolbox_desc=describe_toolbox(),
        )
        try:
            resp = self.llm.chat(sys_prompt, user_prompt, temperature=0.4, max_tokens=1200)
        except Exception as e:
            self._log("plan_err", str(e))
            resp = ""

        plan = self._parse_plan(resp)
        if not plan:
            bias = self.memory.next_plan_bias
            names = sample_chain(
                n_max=self.args.max_tool_chain,
                prefer=bias.get("prefer"),
                avoid=bias.get("avoid"),
                div_tier=self.profile.div_tier,
                rng=self.rng,
            )
            plan = [(n, {}) for n in names]

        # resolve unknown ops
        plan = [(op, p) for op, p in plan if op in OPERATORS]
        if not plan:
            plan = [(list(OPERATORS.keys())[0], {})]
        self._log("plan", json.dumps(plan))
        return plan

    @staticmethod
    def _parse_plan(resp: str) -> List[Tuple[str, Dict[str, Any]]]:
        plan: List[Tuple[str, Dict[str, Any]]] = []
        for line in resp.splitlines():
            line = line.strip()
            m = re.match(r"\d+\.\s*OP\s*=\s*([\w_]+)\s*;\s*PARAMS\s*=\s*(.*?);", line)
            if not m:
                continue
            op = m.group(1)
            params_raw = m.group(2).strip()
            params: Dict[str, Any] = {}
            if params_raw.lower() not in ("", "none"):
                for part in re.split(r"[,\s]+", params_raw):
                    if "=" not in part:
                        continue
                    k, v = part.split("=", 1)
                    try:
                        v_cast: Any = float(v)
                    except ValueError:
                        v_cast = v.strip().strip('"').strip("'")
                    params[k.strip()] = v_cast
            plan.append((op, params))
        return plan

    # ------------------------------------------------------------------
    def execute_plan(
        self,
        image: Image.Image,
        plan: List[Tuple[str, Dict[str, Any]]],
    ) -> Image.Image:
        out = image
        for op_name, params in plan:
            try:
                out = OPERATORS[op_name](out, **params)
            except TypeError:
                # operator rejected the params — try without them
                out = OPERATORS[op_name](out)
            except Exception as e:
                self._log("op_err", f"{op_name}: {e}")
        return out

    # ------------------------------------------------------------------
    def describe(self, source_info: str, op_chain_names: List[str]) -> Tuple[str, int]:
        sys_prompt = self._system("writing a caption for my forgery")
        # Derive per-call disposition from profile+rng for δ' variation.
        # High conformity (tier 3) = "Stealthy" (wants to pass as real for
        # popular targets). Low freq (tier 1) = "Transparent" (rare producer,
        # less risk-seeking). Medium tiers flip a weighted coin.
        if self.profile.conf_tier == 3 or self.profile.freq_tier == 3:
            disposition_pool = ["Stealthy"] * 3 + ["Transparent"]
        elif self.profile.conf_tier == 1 and self.profile.freq_tier == 1:
            disposition_pool = ["Transparent"] * 3 + ["Stealthy"]
        else:
            disposition_pool = ["Stealthy", "Transparent"]
        disposition = self.rng.choice(disposition_pool)
        user_prompt = CREATOR_DESCRIBE_PROMPT.format(
            src_face=source_info,
            op_chain=", ".join(op_chain_names),
            intent=self.profile.taste,
            disposition=disposition,
        )
        try:
            resp = self.llm.chat(sys_prompt, user_prompt, temperature=0.7, max_tokens=800)
        except Exception as e:
            self._log("desc_err", str(e))
            resp = "CAPTION: just another edit.\nDELTA: 1\nREASON: fallback"

        caption, delta = self._parse_caption(resp)
        return caption, delta

    @staticmethod
    def _parse_caption(resp: str) -> Tuple[str, int]:
        caption = ""
        delta = 1
        for line in resp.splitlines():
            s = line.strip()
            if s.upper().startswith("CAPTION:"):
                caption = s.split(":", 1)[1].strip()
            elif s.upper().startswith("DELTA:"):
                try:
                    delta = int(re.search(r"[01]", s).group(0))
                except Exception:
                    delta = 1
        if not caption:
            caption = "edited face portrait"
        return caption, delta

    # ------------------------------------------------------------------
    def self_score(self, op_chain_names: List[str], caption: str) -> float:
        weaknesses = self.memory.format_for_prompt("known failure modes of my forgeries")
        user_prompt = CREATOR_SELF_SCORE_PROMPT.format(
            op_chain=", ".join(op_chain_names),
            caption=caption,
            weaknesses=weaknesses,
        )
        try:
            resp = self.llm.chat(None, user_prompt, temperature=0.2, max_tokens=600)
        except Exception as e:
            self._log("score_err", str(e))
            return 0.5
        m = re.search(r"SCORE\s*:\s*([0-9.]+)", resp)
        if m:
            try:
                return max(0.0, min(1.0, float(m.group(1))))
            except ValueError:
                pass
        return 0.5

    # ------------------------------------------------------------------
    # Main act() entrypoint — one full forgery creation cycle
    # ------------------------------------------------------------------
    def act(self, image: Image.Image, source_path: str) -> Tuple[Image.Image, ForgeryBlueprint]:
        plan = self.propose_plan(source_path)
        # If the input frame is larger than a face-crop size, apply RetinaFace
        # cropping so edits focus on the face region. FF++ pre-extracted frames
        # are already 256x256 face-tight, so this is a no-op for them.
        if max(image.size) > 320:
            try:
                from ..toolbox.insightface_backend import crop_face
                cropped = crop_face(image, margin=0.25, size=256)
                if cropped is not None:
                    image = cropped
            except Exception as e:
                self._log("face_crop_skip", str(e))
        forged = self.execute_plan(image, plan)
        chain_names = [op for op, _ in plan]
        caption, delta = self.describe(source_path, chain_names)
        s_llm = self.self_score(chain_names, caption)

        bp = ForgeryBlueprint(
            agent_id=self.profile.agent_id,
            source_path=source_path,
            op_chain=plan,
            image_path="",  # filled by orchestrator
            caption=caption,
            delta=delta,
            s_llm=s_llm,
            s_disc=0.0,
            s_fused=0.0,
            accepted=False,
            ars_phase="pending",
            meta={},
        )
        return forged, bp

    # ------------------------------------------------------------------
    # memory-side hooks called by the orchestrator post-decision
    # ------------------------------------------------------------------
    def log_result(self, bp: ForgeryBlueprint):
        factual = (
            f"op_chain={[op for op, _ in bp.op_chain]}; caption='{bp.caption}'; "
            f"delta={bp.delta}; accepted={bp.accepted}"
        )
        evaluative = (
            f"s_llm={bp.s_llm:.2f}, s_disc={bp.s_disc:.2f}, fused={bp.s_fused:.2f}, "
            f"{'accepted' if bp.accepted else 'rejected'} at tau={bp.meta.get('tau', 0):.2f}"
        )
        self.memory.add_factual(factual, meta={"bp_source": bp.source_path}, importance=1.0)
        self.memory.add_evaluative(evaluative, meta={"accepted": bp.accepted}, importance=1.5 if not bp.accepted else 1.0)
