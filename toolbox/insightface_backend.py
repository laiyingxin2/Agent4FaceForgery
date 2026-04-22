"""
Real insightface backend used by the toolbox. Wraps:
  * FaceAnalysis (buffalo_l) — detection + embedding
  * inswapper_128.onnx — the 128-res face-swap generator

Both model files are shipped under third_party_models/:
  insightface_buffalo/models/buffalo_l/*    (detector + recog)
  inswapper_128/inswapper_128.onnx
"""
import os
import threading
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BUFFALO_DIR = os.path.join(ROOT, "third_party_models", "insightface_buffalo")
SWAPPER_PATH = os.path.join(ROOT, "third_party_models", "inswapper_128", "inswapper_128.onnx")

_LOCK = threading.Lock()
_FA = None
_SWAPPER = None


def _lazy_init(device: str = "cpu"):
    global _FA, _SWAPPER
    with _LOCK:
        if _FA is not None and _SWAPPER is not None:
            return _FA, _SWAPPER
        from insightface.app import FaceAnalysis
        import insightface

        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if device.startswith("cuda") else ["CPUExecutionProvider"])
        # FaceAnalysis looks up by name under `root`, expecting `root/models/<name>/...`.
        # Our download puts files at BUFFALO_DIR/models/buffalo_l — set root=BUFFALO_DIR.
        fa = FaceAnalysis(name="buffalo_l", root=BUFFALO_DIR, providers=providers)
        fa.prepare(ctx_id=0 if device.startswith("cuda") else -1, det_size=(640, 640))

        swapper = insightface.model_zoo.get_model(SWAPPER_PATH, providers=providers)
        _FA, _SWAPPER = fa, swapper
        return _FA, _SWAPPER


def detect_faces(image: Image.Image, device: str = "cpu"):
    fa, _ = _lazy_init(device)
    arr = np.array(image.convert("RGB"))[..., ::-1]  # RGB→BGR for insightface
    return fa.get(arr)


def swap_face(src: Image.Image, target: Image.Image, device: str = "cpu") -> Image.Image:
    """
    Replace each face in `src` with the (first) face from `target`.
    Returns a PIL RGB image; if swap fails at any point, returns src unchanged.
    """
    try:
        fa, sw = _lazy_init(device)
        src_bgr = np.array(src.convert("RGB"))[..., ::-1].copy()
        tgt_bgr = np.array(target.convert("RGB"))[..., ::-1]
        tgt_faces = fa.get(tgt_bgr)
        src_faces = fa.get(src_bgr)
        if not tgt_faces or not src_faces:
            return src
        tgt_face = tgt_faces[0]
        out = src_bgr
        for f in src_faces:
            out = sw.get(out, f, tgt_face, paste_back=True)
        return Image.fromarray(out[..., ::-1])
    except Exception as e:
        print(f"[insightface.swap_face] fallback: {e}")
        return src


def crop_face(image: Image.Image, margin: float = 0.25, size: Optional[int] = 224,
              device: str = "cpu") -> Optional[Image.Image]:
    """
    Detect + crop the largest face with a proportional margin. Used as a
    pre-processing step before forgery and before Xception inference.
    Returns None if no face is detected.
    """
    try:
        faces = detect_faces(image, device=device)
        if not faces:
            return None
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        x1, y1, x2, y2 = face.bbox
        W, H = image.size
        w, h = x2 - x1, y2 - y1
        dx, dy = w * margin, h * margin
        x1 = max(0, int(x1 - dx)); y1 = max(0, int(y1 - dy))
        x2 = min(W, int(x2 + dx)); y2 = min(H, int(y2 + dy))
        crop = image.crop((x1, y1, x2, y2))
        if size:
            crop = crop.resize((size, size), Image.BICUBIC)
        return crop
    except Exception as e:
        print(f"[insightface.crop_face] fail: {e}")
        return None
