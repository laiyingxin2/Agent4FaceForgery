"""
LLaVA judge loaded from the fine-tuned LLaVA checkpoint. Provides two functions:

  • score_forgery(image, caption=None) -> float in [0, 1]
      soft p_fake from the fine-tuned LLaVA (used in ablations / additional
      signals, not required by ARS).

  • judge_consistency(image, caption) -> dict
      structured (δ̂, explanation) — used in Phase 2 for an additional
      automatic consistency check on the final (image, claim) pair.

We drive the model via `transformers.LlavaForConditionalGeneration` so the
merged fine-tuned LLaVA safetensors at
    third_party_models/llava-1.5-7b-finetuned/
can be loaded directly.
"""
import os
import re
from typing import Dict, Optional, Union

import torch
from PIL import Image


JUDGE_PROMPT = (
    "USER: <image>\nYou are a forgery detection expert. "
    "Analyze the face image for manipulation artifacts (seam, lighting "
    "inconsistency, unnatural texture, asymmetry). "
    "Answer strictly in this format:\n"
    "LABEL: [real|fake]\n"
    "CONFIDENCE: <0..1>\n"
    "REASON: <one sentence>\nASSISTANT:"
)

CONSISTENCY_PROMPT = (
    "USER: <image>\nAn online post claims about this image: \"{caption}\"\n"
    "Decide if the claim is consistent with what the image actually shows. "
    "Answer strictly in this format:\n"
    "CONSISTENT: [yes|no]\n"
    "CONFIDENCE: <0..1>\n"
    "REASON: <one sentence>\nASSISTANT:"
)


class LlavaJudge:
    def __init__(self, ckpt_path: str, base_model_path: Optional[str] = None,
                 device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
        from transformers import AutoProcessor, LlavaForConditionalGeneration

        has_full_weights = (
            os.path.exists(os.path.join(ckpt_path, "config.json"))
            and (os.path.exists(os.path.join(ckpt_path, "model.safetensors.index.json"))
                 or os.path.exists(os.path.join(ckpt_path, "model.safetensors")))
        )
        has_adapter = (
            os.path.exists(os.path.join(ckpt_path, "adapter_config.json"))
            or os.path.exists(os.path.join(ckpt_path, "adapter_model.safetensors"))
            or os.path.exists(os.path.join(ckpt_path, "adapter_model.bin"))
        )

        # processor always comes from the base so tokenizer/image-sizes match
        proc_src = base_model_path or ckpt_path
        self.processor = AutoProcessor.from_pretrained(proc_src, trust_remote_code=True)

        if has_full_weights:
            self.model = LlavaForConditionalGeneration.from_pretrained(
                ckpt_path, torch_dtype=dtype, low_cpu_mem_usage=True,
            ).to(device).eval()
        elif has_adapter and base_model_path:
            # LoRA/adapter overlay
            from peft import PeftModel
            base = LlavaForConditionalGeneration.from_pretrained(
                base_model_path, torch_dtype=dtype, low_cpu_mem_usage=True,
            )
            self.model = PeftModel.from_pretrained(base, ckpt_path).to(device).eval()
        else:
            if not base_model_path:
                raise FileNotFoundError(
                    f"Neither full weights nor adapter found under {ckpt_path}, "
                    f"and no base_model_path given."
                )
            print(f"[llava_judge] WARNING: {ckpt_path} has no recognisable weights; "
                  f"falling back to base {base_model_path}")
            self.model = LlavaForConditionalGeneration.from_pretrained(
                base_model_path, torch_dtype=dtype, low_cpu_mem_usage=True,
            ).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def _gen(self, image: Union[str, Image.Image], prompt: str, max_new_tokens: int = 120) -> str:
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        else:
            image = image.convert("RGB")
        inputs = self.processor(text=prompt, images=image, return_tensors="pt").to(self.device)
        out = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.0,
        )
        text = self.processor.batch_decode(out, skip_special_tokens=True)[0]
        # strip echoed prompt
        if "ASSISTANT:" in text:
            text = text.split("ASSISTANT:", 1)[1]
        return text.strip()

    # ------------------------------------------------------------------
    def score_forgery(self, image: Union[str, Image.Image]) -> float:
        text = self._gen(image, JUDGE_PROMPT)
        label, conf = "real", 0.5
        for line in text.splitlines():
            s = line.strip().upper()
            if s.startswith("LABEL:"):
                t = s.split(":", 1)[1].strip().lower()
                if "fake" in t:
                    label = "fake"
                elif "real" in t:
                    label = "real"
            elif s.startswith("CONFIDENCE:"):
                m = re.search(r"([01](?:\.\d+)?)", s)
                if m:
                    try:
                        conf = float(m.group(1))
                    except ValueError:
                        pass
        # p_fake
        return conf if label == "fake" else 1.0 - conf

    def judge_consistency(self, image: Union[str, Image.Image], caption: str) -> Dict:
        text = self._gen(image, CONSISTENCY_PROMPT.format(caption=caption))
        consistent, conf, reason = True, 0.5, ""
        for line in text.splitlines():
            s = line.strip()
            if s.upper().startswith("CONSISTENT:"):
                consistent = "yes" in s.lower()
            elif s.upper().startswith("CONFIDENCE:"):
                m = re.search(r"([01](?:\.\d+)?)", s)
                if m:
                    try:
                        conf = float(m.group(1))
                    except ValueError:
                        pass
            elif s.upper().startswith("REASON:"):
                reason = s.split(":", 1)[1].strip()
        return {"consistent": consistent, "confidence": conf, "reason": reason, "raw": text}
