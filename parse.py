import argparse


def parse_args():
    p = argparse.ArgumentParser("Agent4FaceForgery")

    p.add_argument("--phase", type=int, default=0, choices=[0, 1, 2],
                   help="0=run both phases, 1=Phase 1 only, 2=Phase 2 only")
    p.add_argument("--simulation_name", type=str, default="a4ff_default")
    p.add_argument("--seed", type=int, default=2024)

    # data paths
    p.add_argument("--ffpp_real", type=str,
                   default="data/FF++/original_sequences")
    p.add_argument("--ffpp_fake", type=str,
                   default="data/FF++/manipulated_sequences")
    p.add_argument("--profiles_csv", type=str,
                   default="storage/profiles.csv")
    p.add_argument("--blueprints_jsonl", type=str,
                   default="storage/blueprints.jsonl")
    p.add_argument("--final_dataset_jsonl", type=str,
                   default="storage/final_dataset.jsonl")

    # phase 1
    p.add_argument("--n_agents", type=int, default=8, help="number of creator agents")
    p.add_argument("--blueprints_per_agent", type=int, default=32)
    p.add_argument("--max_tool_chain", type=int, default=3, help="max ops per forgery")
    p.add_argument("--reflection_threshold", type=int, default=3)
    p.add_argument("--memory_k", type=int, default=5, help="top-k memory retrieval")

    # ARS
    p.add_argument("--ars_lambda", type=float, default=0.5,
                   help="weight of LLM score vs discriminator score in fused s_i")
    p.add_argument("--ars_warmup", type=int, default=20,
                   help="N_warmup samples with fixed lenient threshold")
    p.add_argument("--ars_tau_warmup", type=float, default=0.2)
    p.add_argument("--ars_quantile", type=float, default=0.4,
                   help="q in Quantile(..., q) = τ (rejection rate)")
    p.add_argument("--llava_in_ars", action="store_true",
                   help="Use LLaVA forgery judge alongside Xception for s_disc "
                        "(part of s_disc in the ARS gate).")
    p.add_argument("--llava_ars_weight", type=float, default=0.5,
                   help="Weight of LLaVA vs Xception inside s_disc "
                        "when --llava_in_ars is set.")

    # phase 2
    p.add_argument("--n_social_agents", type=int, default=6)
    p.add_argument("--social_rounds", type=int, default=2,
                   help="number of rounds of multi-agent discussion per blueprint")
    p.add_argument("--enable_gemini_auditor", action="store_true", default=True)
    p.add_argument("--phase2_backend", choices=["legacy", "oasis_mini", "population"],
                   default="population",
                   help="Phase 2 backend:\n"
                        "  legacy     = round-robin SocialArena (minimal)\n"
                        "  oasis_mini = SocialEnv per-bp (v1 oasis-inspired)\n"
                        "  population = PopulationEnv with mode flag (DEFAULT)")

    # ---- PopulationEnv mode presets (Option A) ----
    p.add_argument("--phase2_mode", choices=["original", "enhanced"],
                   default="original",
                   help="original: 6 core roles × per-bp × 4 action cats × "
                        "5 time-steps (Phase 2 default). "
                        "enhanced: shared population, decoys, 40 steps, 21 "
                        "fine-grained actions.")

    # ---- Sub-flags (override mode defaults) ----
    p.add_argument("--phase2_shared_env", action="store_true", default=None,
                   help="Shared env across bp. Default follows --phase2_mode.")
    p.add_argument("--phase2_decoy_posts", type=int, default=None,
                   help="Number of decoy posts to inject. Default: 50 for enhanced, 0 for original.")
    p.add_argument("--phase2_dynamic_graph", action="store_true", default=None,
                   help="Allow follow/unfollow/mute to mutate graph. Default follows mode.")
    p.add_argument("--phase2_n_ordinary", type=int, default=None,
                   help="Extra ordinary agents on top of 6 core. Default: 50 for enhanced, 0 for original.")
    p.add_argument("--phase2_steps", type=int, default=None,
                   help="Time-steps per blueprint. Default: 40 for enhanced, 5 for original.")
    p.add_argument("--phase2_force_vote", action="store_true", default=True,
                   help="Force all seeing-agents to label_post at final step (for voting).")
    p.add_argument("--phase2_max_tokens", type=int, default=700)
    p.add_argument("--clock_k", type=int, default=60,
                   help="Clock magnification factor (1 real sec = k sim sec).")

    # detectors
    p.add_argument("--xception_ckpt", type=str,
                   default="storage/xception/best.pt")
    p.add_argument("--llava_judge_ckpt", type=str,
                   default="third_party_models/llava-1.5-7b-finetuned")
    p.add_argument("--llava_base", type=str,
                   default="third_party_models/llava-1.5-7b-hf")

    # LLM
    p.add_argument("--llm_model", type=str, default="gpt-4o-mini",
                   help="OpenAI-compatible chat model used as the agents' cognitive core")
    p.add_argument("--llm_base_url", type=str, default=None,
                   help="optional OpenAI-compatible endpoint")
    p.add_argument("--llm_timeout", type=int, default=60)
    p.add_argument("--llm_max_retries", type=int, default=5)

    # runtime
    p.add_argument("--execution_mode", type=str, default="serial",
                   choices=["serial", "parallel"])
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--log_dir", type=str, default="storage/logs")

    return p.parse_args()
