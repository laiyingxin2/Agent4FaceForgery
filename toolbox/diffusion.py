"""
Diffusion-based style operators, mapped to the paper's `style-based synthesis`
category. Each operator takes a PIL image, uses diffusion identity injection
to re-generate a face, and returns the generated PIL image.

If the underlying pipeline cannot be loaded (missing base model, CUDA OOM,
etc.) the operator transparently falls back to a lightweight PIL perturbation
so the broader pipeline keeps running.
"""
from typing import Optional

from PIL import Image

from .base import Operator, OpMeta


class IPAdapterFaceIDStyle(Operator):
    meta = OpMeta(
        name="Diffusion_IPAdapterFaceID",
        category="style",
        description="Regenerate a face with IP-Adapter-FaceID (SD1.5); "
                    "preserves identity, regenerates pixels.",
        params_schema={"prompt": "str", "scale": "0.5..0.9", "num_steps": "15..30", "seed": "int"},
        cost=4.0,
    )

    def _apply(self, image: Image.Image, prompt: str = "photo of a person, realistic, 4k, cinematic",
               scale: float = 0.7, num_steps: int = 20, seed: int = 0,
               donor: Optional[Image.Image] = None) -> Image.Image:
        from .diffusion_backend import ipadapter_faceid_swap
        return ipadapter_faceid_swap(image, donor=donor, prompt=prompt,
                                     scale=scale, num_steps=num_steps, seed=seed)


class InstantIDStyle(Operator):
    meta = OpMeta(
        name="Diffusion_InstantID",
        category="style",
        description="Regenerate a face with InstantID (SDXL+ControlNet) — "
                    "higher fidelity identity transfer.",
        params_schema={"prompt": "str", "scale": "0.5..0.9",
                       "controlnet_scale": "0.5..1.0", "num_steps": "20..50", "seed": "int"},
        cost=8.0,
    )

    def _apply(self, image: Image.Image, prompt: str = "film still, portrait, cinematic",
               scale: float = 0.8, controlnet_scale: float = 0.8,
               num_steps: int = 30, seed: int = 0,
               donor: Optional[Image.Image] = None) -> Image.Image:
        from .diffusion_backend import instantid_swap
        return instantid_swap(image, donor=donor, prompt=prompt,
                              scale=scale, controlnet_scale=controlnet_scale,
                              num_steps=num_steps, seed=seed)


class PuLIDStyle(Operator):
    meta = OpMeta(
        name="Diffusion_PuLID",
        category="style",
        description="Pure face-identity diffusion via PuLID — minimal style "
                    "interference from the prompt.",
        params_schema={"prompt": "str", "scale": "0.6..0.9", "num_steps": "20..50", "seed": "int"},
        cost=7.0,
    )

    def _apply(self, image: Image.Image, prompt: str = "a photo of a person, natural lighting",
               scale: float = 0.8, num_steps: int = 30, seed: int = 0,
               donor: Optional[Image.Image] = None) -> Image.Image:
        from .diffusion_backend import pulid_swap
        return pulid_swap(image, donor=donor, prompt=prompt,
                          scale=scale, num_steps=num_steps, seed=seed)


class FluxStyle(Operator):
    meta = OpMeta(
        name="Diffusion_Flux",
        category="style",
        description="FLUX-schnell style-based face re-synthesis (Paper §Action "
                    "lists Flux Pro as the representative diffusion operator). "
                    "Uses PuLID-FLUX if installed, else vanilla FLUX text-to-image.",
        params_schema={"prompt": "str", "scale": "0.6..0.9", "num_steps": "1..8", "seed": "int"},
        cost=10.0,
    )

    def _apply(self, image: Image.Image,
               prompt: str = "a photo-realistic portrait of a person, cinematic, sharp",
               scale: float = 0.8, num_steps: int = 4, seed: int = 0,
               donor: Optional[Image.Image] = None) -> Image.Image:
        from .diffusion_backend import flux_swap
        return flux_swap(image, donor=donor, prompt=prompt,
                         scale=scale, num_steps=num_steps, seed=seed)
