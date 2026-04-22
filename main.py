"""
Agent4FaceForgery entrypoint.

The CLI drives both phases of the pipeline described in the paper:
  • Phase 1 — forgery blueprint generation with Adaptive Rejection Sampling
  • Phase 2 — social interaction simulation and text-image consistency labelling

Typical invocations
-------------------

End-to-end:
    python main.py --phase 0 --n_agents 8 --blueprints_per_agent 32

Phase 1 only (generate and score forgeries):
    python main.py --phase 1 --n_agents 8 --blueprints_per_agent 32

Phase 2 only (re-simulate social threads over existing blueprints):
    python main.py --phase 2 --blueprints_jsonl storage/blueprints.jsonl

Environment
-----------
    OPENAI_API_KEY   required; any OpenAI-compatible endpoint works
    --llm_base_url   optional, for non-OpenAI endpoints (e.g. a local vLLM)
"""
import os
import sys

# Allow both `python main.py` and `python -m Agent4FaceForgery.main` by
# putting the project root on the import path.  We use relative imports
# internally so no outer package is required.
ROOT = os.path.dirname(os.path.abspath(__file__))
for p in (ROOT, os.path.dirname(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

# The pipeline lives in a flat package tree; we expose two import styles so
# the same file works whether the user runs it as a script from inside the
# repo, or imports it as a module from a parent directory.
try:
    from parse import parse_args                      # type: ignore
    from simulation.arena import Arena                 # type: ignore
    from simulation.utils import fix_seeds             # type: ignore
except ImportError:  # fall back to fully-qualified name
    from Agent4FaceForgery.parse import parse_args                   # noqa: E402
    from Agent4FaceForgery.simulation.arena import Arena             # noqa: E402
    from Agent4FaceForgery.simulation.utils import fix_seeds         # noqa: E402


def main() -> None:
    args = parse_args()
    fix_seeds(args.seed)
    print("[main] args:", vars(args))
    arena = Arena(args)
    arena.execute()


if __name__ == "__main__":
    main()
