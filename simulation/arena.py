"""
Orchestrator for Phase 1 (blueprint generation w/ ARS) and Phase 2 (social
simulation + δ-labelling).py.

Data flow:
  real frames ──► CreatorAgent.act ──► (image, blueprint)
                     │
                     ▼
              s_LLM (agent self) + s_disc (Xception)
                     │
                     ▼
                     ARS
                     │
                 accepted?──► write image + blueprint to storage/
                     │
                     ▼
                 SocialArena → SocialThread → ThreadLabeler
                     │
                     ▼
          final JSONL of (image, text, y, delta) training samples
"""
import json
import os
import random
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional

from PIL import Image

from .ars import AdaptiveRejectionSampler
from .creator_agent import CreatorAgent, ForgeryBlueprint
from .llm_client import LLMClient
from .profile import CreatorProfile
from .social_agent import SocialArena, ThreadLabeler, dump_thread
from ..dataio.ffpp import iter_real_frames
from ..dataio.profiles_builder import build_profiles, load_profiles, save_profiles


class Arena:
    def __init__(self, args):
        self.args = args
        os.makedirs(args.log_dir, exist_ok=True)
        os.makedirs(os.path.dirname(args.blueprints_jsonl) or ".", exist_ok=True)
        os.makedirs(os.path.dirname(args.final_dataset_jsonl) or ".", exist_ok=True)
        # Anchor storage_root to the Agent4FaceForgery package directory so
        # all artefacts (blueprints_imgs/, threads/, cache) live INSIDE the
        # project even when main.py is invoked from a parent cwd.
        _pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.storage_root = os.path.join(_pkg_root, "storage", args.simulation_name)
        os.makedirs(os.path.join(self.storage_root, "blueprints_imgs"), exist_ok=True)
        os.makedirs(os.path.join(self.storage_root, "threads"), exist_ok=True)

        self.llm = LLMClient(args)

        # -- profiles
        if os.path.exists(args.profiles_csv):
            self.profiles = load_profiles(args.profiles_csv)[: args.n_agents]
            if len(self.profiles) < args.n_agents:
                extra = build_profiles(args.ffpp_fake, n_profiles=args.n_agents - len(self.profiles),
                                       seed=args.seed)
                for i, p in enumerate(extra):
                    p.agent_id = len(self.profiles) + i
                    self.profiles.append(p)
        else:
            self.profiles = build_profiles(args.ffpp_fake, n_profiles=args.n_agents, seed=args.seed,
                                           llm=self.llm)
            save_profiles(self.profiles, args.profiles_csv)

        # -- detectors
        self.xception = None
        self.llava_judge = None

        # -- ARS
        self.ars = AdaptiveRejectionSampler(
            lam=args.ars_lambda,
            n_warmup=args.ars_warmup,
            tau_warmup=args.ars_tau_warmup,
            quantile=args.ars_quantile,
        )

        # -- agents
        self.agents = [
            CreatorAgent(args=args, profile=p, llm_client=self.llm)
            for p in self.profiles
        ]

        # -- lazy: social arena + labeler
        self.social_arena: Optional[SocialArena] = None
        self.labeler: Optional[ThreadLabeler] = None

    # ------------------------------------------------------------------
    def _lazy_xception(self):
        if self.xception is not None:
            return self.xception
        try:
            from ..detectors.xception_infer import XceptionScorer
            ckpt = self.args.xception_ckpt if os.path.exists(self.args.xception_ckpt) else None
            self.xception = XceptionScorer(ckpt=ckpt, device=self.args.device)
            print(f"[arena] Xception ready (ckpt={ckpt})")
        except Exception as e:
            print(f"[arena] Xception unavailable ({e}); using neutral s_xcp=0.5")
            self.xception = None
        return self.xception

    def _lazy_llava_judge(self):
        if self.llava_judge is not None:
            return self.llava_judge
        if not getattr(self.args, "llava_in_ars", False):
            return None
        try:
            from ..detectors.llava_judge import LlavaJudge
            self.llava_judge = LlavaJudge(
                ckpt_path=self.args.llava_judge_ckpt,
                base_model_path=self.args.llava_base,
                device=self.args.device,
            )
            print(f"[arena] LLaVA judge ready (ckpt={self.args.llava_judge_ckpt})")
        except Exception as e:
            print(f"[arena] LLaVA judge unavailable ({e}); falling back to Xception-only s_disc")
            self.llava_judge = None
        return self.llava_judge

    def _s_disc(self, image: Image.Image) -> float:
        """Paper §Scoring and Filtering: s_disc fuses Xception + LLaVA judge."""
        # Xception
        xcp = self._lazy_xception()
        s_xcp = 0.5
        if xcp is not None:
            try:
                s_xcp = float(xcp.score_one(image))
            except Exception as e:
                print(f"[arena] xception.score failed: {e}")

        # LLaVA judge (optional, enabled by --llava_in_ars)
        lj = self._lazy_llava_judge()
        if lj is None:
            return s_xcp
        try:
            s_lj = float(lj.score_forgery(image))
        except Exception as e:
            print(f"[arena] llava_judge.score failed: {e}")
            return s_xcp

        w = float(getattr(self.args, "llava_ars_weight", 0.5))
        return w * s_lj + (1.0 - w) * s_xcp

    # ------------------------------------------------------------------
    # Phase 1
    # ------------------------------------------------------------------
    def run_phase1(self) -> List[ForgeryBlueprint]:
        total = self.args.n_agents * self.args.blueprints_per_agent
        print(f"[phase1] target blueprints={total}")

        # Sample more real frames than requested to allow rejection
        real_iter = iter_real_frames(
            self.args.ffpp_real,
            n_total=total * 2,
            frames_per_video=self.args.max_tool_chain,
            seed=self.args.seed,
        )

        rng = random.Random(self.args.seed)
        accepted: List[ForgeryBlueprint] = []
        per_agent_count = {a.profile.agent_id: 0 for a in self.agents}
        bp_jsonl = open(self.args.blueprints_jsonl, "w")
        try:
            accepted = self._phase1_loop(real_iter, accepted, per_agent_count, rng, bp_jsonl)
        finally:
            bp_jsonl.close()
        print(f"[phase1] DONE. accepted={len(accepted)}; ars={self.ars.stats()}")
        return accepted

    def _phase1_loop(self, real_iter, accepted, per_agent_count, rng, bp_jsonl):
        for src_path, src_img in real_iter:
            # Stop condition: every agent produced its quota
            if all(c >= self.args.blueprints_per_agent for c in per_agent_count.values()):
                break

            # Pick an agent that still has quota, weighted by freq tier
            eligible = [a for a in self.agents
                        if per_agent_count[a.profile.agent_id] < self.args.blueprints_per_agent]
            if not eligible:
                break
            weights = [a.profile.freq_tier for a in eligible]
            agent = rng.choices(eligible, weights=weights)[0]

            try:
                forged_img, bp = agent.act(src_img, src_path)
            except Exception as e:
                print(f"[phase1] agent {agent.profile.agent_id} act failed: {e}")
                traceback.print_exc()
                continue

            s_disc = self._s_disc(forged_img)
            dec = self.ars.decide(bp.s_llm, s_disc)
            bp.s_disc = s_disc
            bp.s_fused = dec.score
            bp.accepted = dec.accepted
            bp.ars_phase = dec.phase
            bp.meta["tau"] = dec.tau

            if bp.accepted:
                img_path = os.path.join(
                    self.storage_root, "blueprints_imgs",
                    f"agent{agent.profile.agent_id}_{per_agent_count[agent.profile.agent_id]:05d}.png"
                )
                try:
                    forged_img.save(img_path)
                    bp.image_path = img_path
                except Exception as e:
                    print(f"[phase1] save failed: {e}")
                    bp.accepted = False

            agent.log_result(bp)

            if bp.accepted:
                accepted.append(bp)
                per_agent_count[agent.profile.agent_id] += 1
                bp_jsonl.write(json.dumps(bp.to_dict(), ensure_ascii=False) + "\n")
                bp_jsonl.flush()

            if (self.ars.n_seen % 20) == 0:
                stats = self.ars.stats()
                print(f"[phase1] seen={stats['seen']} accepted={stats['accepted']} "
                      f"rate={stats['accept_rate']:.2f} tau={stats['tau']:.3f}")
        return accepted

    # ------------------------------------------------------------------
    # Phase 2
    # ------------------------------------------------------------------
    def _ensure_social(self):
        if self.social_arena is None:
            self.social_arena = SocialArena(self.args, self.llm)
            # If LLaVA was used in Phase-1 ARS, reuse it to model-ground the
            # Phase-2 δ per the audit (paper's "Xception AND LLaVA" coverage).
            self.labeler = ThreadLabeler(self.llm, llava_judge=self.llava_judge)

    def _load_blueprints_from_jsonl(self) -> List[ForgeryBlueprint]:
        out: List[ForgeryBlueprint] = []
        if not os.path.exists(self.args.blueprints_jsonl):
            return out
        with open(self.args.blueprints_jsonl) as f:
            for line in f:
                d = json.loads(line)
                op_chain = [(x["op"], x.get("params", {})) for x in d["op_chain"]]
                out.append(ForgeryBlueprint(
                    agent_id=d["agent_id"],
                    source_path=d["source_path"],
                    op_chain=op_chain,
                    image_path=d["image_path"],
                    caption=d["caption"],
                    delta=d["delta"],
                    s_llm=d["s_llm"],
                    s_disc=d["s_disc"],
                    s_fused=d["s_fused"],
                    accepted=d["accepted"],
                    ars_phase=d["ars_phase"],
                    meta=d.get("meta", {}),
                ))
        return out

    def _run_thread(self, bp: ForgeryBlueprint, idx: int):
        """Route to the selected Phase-2 backend.

        - `population` (default, Option A with mode flag): uses PopulationEnv;
          `--phase2_mode original` (default) runs per-bp identical to
          the paper's §Phase 2 description, `--phase2_mode enhanced` shares
          environment across bps with decoys, 21 actions, longer time loop.
        - `oasis_mini` (v1): per-bp SocialEnv.
        - `legacy`: the original 6-role round-robin SocialArena.
        """
        self._ensure_social()
        image = None
        if bp.image_path and os.path.exists(bp.image_path):
            image = bp.image_path

        backend = getattr(self.args, "phase2_backend", "population")
        if backend == "population":
            return self._run_thread_population(bp, idx, image)
        if backend == "oasis_mini":
            return self._run_thread_oasis(bp, idx, image)
        # legacy round-robin
        thread = self.social_arena.run(idx, bp.caption, image=image)
        thread = self.labeler.summarise(thread, image_path=image if isinstance(image, str) else None)
        dump_thread(thread, os.path.join(self.storage_root, "threads", f"bp_{idx:05d}.json"))
        return thread

    # ------------------------------------------------------------------
    # PopulationEnv integration (Option A — default)
    # ------------------------------------------------------------------
    _shared_population_env = None  # class-level cache for shared mode

    def _ensure_population_env(self):
        """Lazy init PopulationEnv; in enhanced+shared mode a single env is
        reused across all blueprints (OASIS-style)."""
        from .phase2 import PopulationEnv
        shared = getattr(self.args, "phase2_shared_env", None)
        if shared is None:
            shared = (getattr(self.args, "phase2_mode", "original") == "enhanced")
        db_dir = os.path.join(self.storage_root, "phase2_db")
        os.makedirs(db_dir, exist_ok=True)
        if shared:
            if self._shared_population_env is None:
                env = PopulationEnv(self.args, self.llm,
                                    db_path=os.path.join(db_dir, "shared_population.sqlite"))
                env.seed_population()
                env.seed_decoys()
                self._shared_population_env = env
            return self._shared_population_env, True
        # per-bp env
        return None, False

    def _run_thread_population(self, bp: ForgeryBlueprint, idx: int, image_path):
        from .phase2 import PopulationEnv, apply_eq6
        from .social_agent import SocialThread, ThreadTurn

        db_dir = os.path.join(self.storage_root, "phase2_db")
        os.makedirs(db_dir, exist_ok=True)
        env, is_shared = self._ensure_population_env()
        if not is_shared:
            env = PopulationEnv(self.args, self.llm,
                                db_path=os.path.join(db_dir, f"bp_{idx:05d}.sqlite"))
            env.seed_population()
            env.seed_decoys()

        post_id = env.publish_forgery(image_path or "", bp.caption, role="Poster")
        env.run_time_steps(post_id)
        verdict = __import__("Agent4FaceForgery.simulation.phase2.verdict_aggregator",
                             fromlist=["aggregate_verdict"]).aggregate_verdict(
            env.platform, post_id, llm_client=self.llm, classify_comments=True,
        )
        tl = env.dump_timeline(post_id)
        tl["verdict"] = verdict

        # build SocialThread for downstream compatibility
        thread = SocialThread(blueprint_id=idx)
        for t in tl["turns"]:
            thread.turns.append(ThreadTurn(role=t["role"] or "?", text=t["text"]))
        thread.final_claim = (f"Verdict votes = {verdict['votes']}; top_supporting: "
                              f"{(verdict.get('top_supporting_comment') or '')[:120]}")
        thread.claim_type = verdict["claim_type"]

        # Persist
        os.makedirs(os.path.join(self.storage_root, "propagation"), exist_ok=True)
        with open(os.path.join(self.storage_root, "propagation", f"bp_{idx:05d}.json"), "w") as f:
            json.dump(tl, f, ensure_ascii=False, indent=2, default=str)
        dump_thread(thread, os.path.join(self.storage_root, "threads", f"bp_{idx:05d}.json"))

        if not is_shared:
            env.close()
        return thread

    def _run_thread_oasis(self, bp: ForgeryBlueprint, idx: int, image_path):
        """New Phase-2 backend: SQLite MiniPlatform + RecSys + Clock + 6 actions.
        Produces a rich timeline, then reuses ThreadLabeler for the final claim."""
        from .phase2 import SocialEnv
        from .social_agent import SocialThread, ThreadTurn
        db_dir = os.path.join(self.storage_root, "phase2_db")
        os.makedirs(db_dir, exist_ok=True)
        env = SocialEnv(self.args, self.llm,
                        db_path=os.path.join(db_dir, f"bp_{idx:05d}.sqlite"))
        env.seed_network()
        post_id = env.publish(image_path or "", bp.caption, role="Poster")
        env.run(post_id, steps=int(getattr(self.args, "phase2_steps", 3)))
        tl = env.distil_thread(post_id)

        # Build a SocialThread so ThreadLabeler + downstream code is unchanged.
        thread = SocialThread(blueprint_id=idx)
        for t in tl["turns"]:
            thread.turns.append(ThreadTurn(role=t["role"] or "?", text=t["text"]))
        thread = self.labeler.summarise(thread, image_path=image_path)
        # Persist both the distilled timeline and the thread
        os.makedirs(os.path.join(self.storage_root, "propagation"), exist_ok=True)
        with open(os.path.join(self.storage_root, "propagation", f"bp_{idx:05d}.json"), "w") as f:
            json.dump(tl, f, ensure_ascii=False, indent=2, default=str)
        dump_thread(thread, os.path.join(self.storage_root, "threads", f"bp_{idx:05d}.json"))
        env.close()
        return thread

    def run_phase2(self, blueprints: Optional[List[ForgeryBlueprint]] = None) -> str:
        if blueprints is None:
            blueprints = self._load_blueprints_from_jsonl()
        if not blueprints:
            print("[phase2] no blueprints; skipping.")
            return self.args.final_dataset_jsonl

        print(f"[phase2] processing {len(blueprints)} blueprints; "
              f"rounds={self.args.social_rounds} agents={self.args.n_social_agents}")

        out = open(self.args.final_dataset_jsonl, "w")
        threads = []
        if self.args.execution_mode == "parallel":
            with ThreadPoolExecutor(max_workers=self.args.num_workers) as ex:
                futures = {ex.submit(self._run_thread, bp, i): (i, bp)
                           for i, bp in enumerate(blueprints)}
                for fut in as_completed(futures):
                    i, bp = futures[fut]
                    try:
                        thread = fut.result()
                    except Exception as e:
                        print(f"[phase2] bp {i} failed: {e}")
                        continue
                    threads.append((bp, thread))
        else:
            for i, bp in enumerate(blueprints):
                try:
                    thread = self._run_thread(bp, i)
                    threads.append((bp, thread))
                except Exception as e:
                    import traceback as _tb
                    print(f"[phase2] bp {i} failed: {e}")
                    _tb.print_exc()

        # ------------------------------------------------------------------
        # Emit training rows. The paper's §Problem Formulation requires BOTH
        # Real Samples {(x_i, c_i, y=0, δ=1)} AND Forged Samples
        # {(x'_j, c'_j, y=1, δ'_j)}. We write both, with two distinct δ keys
        # so downstream loaders can consume either the creator-side δ' (from
        # CREATOR_DESCRIBE_PROMPT) or the social-δ (Eq. 6, from the thread).
        # ------------------------------------------------------------------
        n_neg, n_pos, n_real = 0, 0, 0
        for bp, thread in threads:
            delta_social = ThreadLabeler.apply_delta(y=1, claim_type=thread.claim_type)
            row = {
                "image": bp.image_path,
                "source": bp.source_path,
                "text": thread.final_claim or bp.caption,
                "y": 1,
                "delta": delta_social,             # primary training label
                "delta_social": delta_social,      # Eq. 6 over social thread
                "delta_creator": int(bp.delta),    # creator self-declared δ'
                "agent_id": bp.agent_id,
                "op_chain": [op for op, _ in bp.op_chain],
                "claim_type": thread.claim_type,
                "s_llm": bp.s_llm,
                "s_disc": bp.s_disc,
                "s_fused": bp.s_fused,
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            if delta_social == 1:
                n_neg += 1
            else:
                n_pos += 1

            # Creator-side caption as a second row IF it diverges from the
            # social-summarised claim — matches paper's "both matching and
            # mismatching text descriptions" per image.
            if bp.caption and bp.caption != thread.final_claim:
                row2 = dict(row)
                row2["text"] = bp.caption
                # creator was "stealthy" (δ'=0 mismatching) → negative sample
                row2["delta"] = 1 if bp.delta == 0 else 0
                row2["delta_social"] = row2["delta"]
                out.write(json.dumps(row2, ensure_ascii=False) + "\n")

        # ------------------------------------------------------------------
        # Real-sample rows (y=0, δ=1). We skip the social simulation for
        # speed and emit each real source path with a neutral caption. This
        # matches the paper's clean real-sample construction.
        # ------------------------------------------------------------------
        n_real_target = len(threads)  # keep the dataset roughly balanced
        try:
            from ..dataio.ffpp import iter_real_frames
            for src_path, _img in iter_real_frames(
                self.args.ffpp_real, n_total=n_real_target, seed=self.args.seed + 1,
                cache_file=os.path.join(self.storage_root, "real_paths.json"),
            ):
                row = {
                    "image": src_path,
                    "source": src_path,
                    "text": "An unaltered portrait of a person.",
                    "y": 0,
                    "delta": 1,
                    "delta_social": 1,
                    "delta_creator": 1,
                    "agent_id": -1,
                    "op_chain": [],
                    "claim_type": "authentic",
                    "s_llm": 0.0, "s_disc": 0.0, "s_fused": 0.0,
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_real += 1
        except Exception as e:
            print(f"[phase2] real-row emission failed: {e}")

        out.close()
        # close shared PopulationEnv if used
        if self._shared_population_env is not None:
            try:
                self._shared_population_env.close()
            except Exception:
                pass
            self._shared_population_env = None
        print(f"[phase2] wrote {self.args.final_dataset_jsonl}  "
              f"fake_pos={n_pos} fake_neg={n_neg} real={n_real}")
        return self.args.final_dataset_jsonl

    # ------------------------------------------------------------------
    def execute(self):
        if self.args.phase in (0, 1):
            blueprints = self.run_phase1()
        else:
            blueprints = None
        # Release Xception GPU memory before Phase 2's LLM-heavy path.
        if self.xception is not None:
            try:
                del self.xception
                self.xception = None
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        if self.args.phase in (0, 2):
            self.run_phase2(blueprints)
