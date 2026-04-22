"""
Style-based / GAN-inversion operators. These are the hardest-to-detect class
in the paper (SBI, fine-grained inversions). Fallbacks apply colour-space and
high-frequency reconstruction tricks that leave subtle artifacts.
"""
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from .base import Operator, OpMeta


class StyleSBI(Operator):
    meta = OpMeta(
        name="SBI",
        category="style",
        description="Self-Blended Image style transfer to emulate deepfakes.",
        params_schema={"blend_ratio": "0.1..0.9"},
    )

    def _apply(self, image: Image.Image, blend_ratio: float = 0.5) -> Image.Image:
        blurred = image.filter(ImageFilter.GaussianBlur(2.2))
        return Image.blend(image, blurred, blend_ratio * 0.4)


class StyleInversion(Operator):
    meta = OpMeta(
        name="GAN_Inversion",
        category="style",
        description="Invert the image into a StyleGAN latent and re-render.",
        params_schema={"steps": "50..500", "truncation": "0.3..1.0"},
    )

    def _apply(self, image: Image.Image, steps: int = 150, truncation: float = 0.7) -> Image.Image:
        # Approximate with mild colour re-sampling + sharpening
        enh = ImageEnhance.Color(image).enhance(1.0 + 0.2 * truncation)
        return enh.filter(ImageFilter.SHARPEN)


class StyleRelighting(Operator):
    meta = OpMeta(
        name="Relight",
        category="style",
        description="Change lighting direction via a neural relighter.",
        params_schema={"azimuth": "-90..90 deg", "elevation": "-60..60 deg"},
    )

    def _apply(self, image: Image.Image, azimuth: float = 30.0, elevation: float = 10.0) -> Image.Image:
        arr = np.array(image).astype(np.float32)
        h, w = arr.shape[:2]
        grad = np.linspace(0.85, 1.15, w) if azimuth >= 0 else np.linspace(1.15, 0.85, w)
        out = np.clip(arr * grad[None, :, None], 0, 255).astype(np.uint8)
        return Image.fromarray(out)
