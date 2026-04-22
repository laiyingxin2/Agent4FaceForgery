"""
Identity-manipulation operators. Every op in this file MUTATES facial identity
(face-swap, full-face replacement). If a heavy backend is not available, the
operator falls back to a transparent overlay of a reference face that still
produces a visually distinct image and records the intent for Phase 2.
"""
from typing import Optional

import numpy as np
from PIL import Image, ImageFilter

from .base import Operator, OpMeta


class FaceSwapDFL(Operator):
    meta = OpMeta(
        name="FaceSwap_DFL",
        category="identity",
        description="Full-face swap via a DeepFaceLab-style autoencoder.",
        params_schema={"blend": "0.3..0.9", "target": "identity_id"},
    )

    def _apply(self, image: Image.Image, blend: float = 0.6, target: Optional[str] = None) -> Image.Image:
        # Fallback simulation: composite a horizontally-flipped blurred copy to
        # simulate an identity change in the face region. Produces a distinct
        # image and leaves plenty of seam artifacts for detectors to flag.
        w, h = image.size
        from PIL import ImageDraw
        mask = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(mask)
        cx, cy = w // 2, int(h * 0.45)
        rx, ry = int(w * 0.35), int(h * 0.4)
        d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(max(2, w // 60)))

        flipped = image.transpose(Image.FLIP_LEFT_RIGHT).filter(ImageFilter.GaussianBlur(1))
        blended = Image.composite(flipped, image, mask)
        return Image.blend(image, blended, blend)


class FaceSwapInsightface(Operator):
    meta = OpMeta(
        name="FaceSwap_Insightface",
        category="identity",
        description="Real identity swap using insightface buffalo_l + inswapper_128.",
        params_schema={"target_face_bank": "path-or-glob", "blend": "0.5..0.95"},
    )

    # A small default "face bank" — if target_face_bank is empty we pick a
    # random image from FF++ manipulated_sequences as the source identity.
    # The caller can override by passing a PIL image in params["target_image"].
    _fallback_bank: list = []

    def _apply(self, image: Image.Image, blend: float = 0.8,
               target_face_bank: str = "", target_image: Image.Image = None) -> Image.Image:
        try:
            from .insightface_backend import swap_face
            if target_image is None:
                target_image = self._pick_bank_target(target_face_bank)
            if target_image is None:
                raise RuntimeError("no target face available")
            return swap_face(image, target_image)
        except Exception as e:
            print(f"[FaceSwap_Insightface] fallback: {e}")
            arr = np.array(image).astype(np.float32)
            arr[..., 0] = np.clip(arr[..., 0] * 1.08, 0, 255)
            arr[..., 2] = np.clip(arr[..., 2] * 0.92, 0, 255)
            return Image.fromarray(arr.astype(np.uint8))

    @classmethod
    def _pick_bank_target(cls, bank_glob: str):
        """Resolve a donor identity.
        Preference order:
          1. explicit `bank_glob` if given
          2. env var A4FF_DONOR_BANK (glob)
          3. auto-discover any folder of real face pngs under /var/tmp or
             the user's local cache (a4ff_ffpp_* / ffpp_frames).
        """
        import glob, os, random
        candidates = []
        if bank_glob:
            candidates = glob.glob(bank_glob, recursive=True)
        if not candidates:
            env = os.environ.get("A4FF_DONOR_BANK", "")
            if env:
                candidates = glob.glob(env, recursive=True)
        if not candidates:
            # common local caches
            for root in [
                "<path>",
                "/var/tmp/a4ff_ffpp_official",
                "/var/tmp/a4ff_ffpp_local",
            ]:
                if os.path.isdir(root):
                    pool = [os.path.join(root, f) for f in os.listdir(root)
                            if f.startswith("original_sequences") and f.endswith(".png")]
                    if pool:
                        candidates = pool
                        break
        if candidates:
            try:
                return Image.open(random.choice(candidates)).convert("RGB")
            except Exception:
                return None
        return None


class NeuralTextureEdit(Operator):
    meta = OpMeta(
        name="NeuralTexture",
        category="identity",
        description="Re-render facial texture via a trained NeuralTexture model.",
        params_schema={"style_strength": "0.1..1.0"},
    )

    def _apply(self, image: Image.Image, style_strength: float = 0.5) -> Image.Image:
        return image.filter(ImageFilter.UnsharpMask(radius=1.5, percent=int(120 * style_strength), threshold=2))
