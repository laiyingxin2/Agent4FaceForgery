"""
Convert Agent4FaceForgery output (storage/final_dataset.jsonl) into the
LLaVA-1.5 / LLaVA SFT format:

  {
    "id": "...",
    "image": "<absolute path>",
    "conversations": [
      {"from": "human", "value": "<image>\\nIs this face image real or forged? ..."},
      {"from": "gpt",   "value": "Label: fake. Text-image consistency: match.
                                   Reasoning: The image shows unnatural skin texture..."}
    ]
  }

Notes
-----
* Row-level δ:
    δ=1 (mismatch) → the caption is DECEPTIVE → GPT answer must FLAG the
                      inconsistency.
    δ=0 (aligned)  → the caption is honest    → GPT agrees.
* We emit BOTH kinds of rows so the fine-tuned LLaVA learns:
    - image authenticity (y)
    - text-image consistency (δ)

Usage:
  python scripts/to_llava_sft.py \\
    --in   storage/final_dataset.jsonl \\
    --out  storage/llava_sft.json
"""
import argparse
import json
import os
import random
import sys


ASK_AUTHENTICITY = (
    "<image>\nYou are a specialised forgery detection expert. "
    "Has this face image been forged? If yes, describe the most visible artefacts "
    "and explain your reasoning step by step. End with: `Final: fake` or `Final: real`."
)
ASK_CONSISTENCY = (
    "<image>\nAn online post claims the following about this face image:\n"
    "\"{caption}\"\n"
    "Is this claim consistent with what the image actually shows? Explain, then "
    "end with: `Consistent: yes` or `Consistent: no`."
)


def build_authenticity_answer(y: int, caption: str, op_chain):
    label = "fake" if y == 1 else "real"
    if y == 1:
        cues = []
        for op in op_chain or []:
            o = op.lower()
            if "swap" in o:
                cues.append("identity seam around the jawline and hairline")
            if "neural" in o:
                cues.append("over-smooth / uniform facial texture and pores")
            if "star" in o or "age" in o or "gender" in o:
                cues.append("incongruent expression dynamics or mismatched demographic cues")
            if "sbi" in o or "inversion" in o or "relight" in o:
                cues.append("inconsistent lighting on the face vs. the background")
            if "diffusion" in o or "instantid" in o or "pulid" in o or "flux" in o or "ipadapter" in o:
                cues.append("soft, stylised micro-skin texture typical of diffusion re-rendering")
        if not cues:
            cues = ["unnatural micro-texture and subtle geometric irregularities"]
        body = "; ".join(dict.fromkeys(cues))  # dedup
        return (
            f"Analysing the image carefully: {body}. "
            f"These are hallmarks of generative manipulation rather than camera optics. "
            f"Final: fake"
        )
    return (
        "The skin micro-texture, specular highlights and hair details are all "
        "consistent with a genuine camera capture, and I see no identity-boundary "
        "seams or stylised smoothing. Final: real"
    )


def build_consistency_answer(delta: int, caption: str, y: int):
    if delta == 1:
        if y == 1:
            reason = ("the image actually exhibits manipulation artefacts (texture "
                      "uniformity / boundary seams), contradicting the claim of "
                      "authenticity.")
        else:
            reason = ("the image shows no manipulation cues, contradicting the "
                      "claim of forgery.")
        return f"The claim is misleading because {reason} Consistent: no"
    # delta == 0 — aligned
    return (
        "The claim matches the visual evidence, so the text and image are "
        "consistent. Consistent: yes"
    )


def convert(in_path: str, out_path: str, dedup_images: bool = True, seed: int = 0):
    rng = random.Random(seed)
    rows = []
    seen_images = set()
    skipped = 0
    with open(in_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            img = r.get("image")
            if not img or not os.path.exists(img):
                skipped += 1
                continue
            rows.append(r)

    out: list = []
    for i, r in enumerate(rows):
        y = int(r["y"])
        delta = int(r.get("delta", 0))
        caption = r.get("text", "")
        op_chain = r.get("op_chain", [])
        image = r["image"]

        # Row 1 — authenticity training
        if (not dedup_images) or image not in seen_images:
            out.append({
                "id": f"a4ff_auth_{i}",
                "image": image,
                "conversations": [
                    {"from": "human", "value": ASK_AUTHENTICITY},
                    {"from": "gpt",
                     "value": build_authenticity_answer(y, caption, op_chain)},
                ],
            })
            seen_images.add(image)

        # Row 2 — text-image consistency training (only if we have a caption)
        if caption:
            out.append({
                "id": f"a4ff_cons_{i}",
                "image": image,
                "conversations": [
                    {"from": "human", "value": ASK_CONSISTENCY.format(caption=caption)},
                    {"from": "gpt", "value": build_consistency_answer(delta, caption, y)},
                ],
            })

    rng.shuffle(out)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[sft] wrote {len(out)} samples to {out_path} "
          f"(source rows={len(rows)} skipped_missing={skipped})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", default="storage/final_dataset.jsonl")
    ap.add_argument("--out", dest="out_path", default="storage/llava_sft.json")
    ap.add_argument("--no-dedup", action="store_true",
                    help="Emit auth row for every input row (default dedups by image)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    convert(args.in_path, args.out_path, dedup_images=not args.no_dedup, seed=args.seed)


if __name__ == "__main__":
    main()
