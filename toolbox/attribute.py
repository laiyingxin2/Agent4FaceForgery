"""
Attribute & expression editing operators (age, gender, expression,
accessories) — modelled after StarGAN / AttGAN in the paper. Fallback
implementations use PIL colour / warp ops so the whole pipeline is testable
without loading the full GAN zoo.
"""
import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .base import Operator, OpMeta


class AttrAgeEdit(Operator):
    meta = OpMeta(
        name="AttGAN_Age",
        category="attribute",
        description="Edit perceived age with an AttGAN-style editor.",
        params_schema={"delta": "-20..+20 years"},
    )

    def _apply(self, image: Image.Image, delta: float = 10.0) -> Image.Image:
        # Simulate aging via reduced saturation + added grain
        arr = np.array(image).astype(np.float32)
        gray = arr.mean(axis=-1, keepdims=True)
        strength = min(abs(delta) / 30.0, 1.0)
        mixed = arr * (1 - 0.5 * strength) + gray * (0.5 * strength)
        noise = np.random.normal(0, 4 * strength, size=arr.shape)
        out = np.clip(mixed + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(out)


class AttrExprEdit(Operator):
    meta = OpMeta(
        name="StarGAN_Expression",
        category="attribute",
        description="Edit facial expression (smile, neutral, anger) via StarGAN.",
        params_schema={"expr": "{neutral|smile|angry|surprised}"},
    )

    def _apply(self, image: Image.Image, expr: str = "smile") -> Image.Image:
        # Light mouth-region warp: use affine shear
        return image.transform(
            image.size, Image.AFFINE,
            (1.0, 0.02 if expr == "smile" else -0.02, 0, 0, 1.0, 0),
            resample=Image.BILINEAR,
        )


class AttrGenderEdit(Operator):
    meta = OpMeta(
        name="AttGAN_Gender",
        category="attribute",
        description="Flip perceived gender with AttGAN.",
        params_schema={"target": "{male|female}"},
    )

    def _apply(self, image: Image.Image, target: str = "female") -> Image.Image:
        # Subtle skin smoothing + contrast tweak
        smooth = image.filter(ImageFilter.GaussianBlur(0.8))
        return ImageOps.autocontrast(smooth, cutoff=1)
