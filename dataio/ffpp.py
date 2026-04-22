"""
FF++ reader, adapted for the user's DeepfakeBench-style PRE-EXTRACTED-FRAMES
layout on OSS:

  original_sequences/{youtube,actors}/<comp>/frames/<video_id>/<frame>.png
  manipulated_sequences/{Deepfakes,Face2Face,FaceSwap,NeuralTextures,...}
                       /<comp>/frames/<video_id>/<frame>.png

Notes
-----
* We DO NOT call decord — frames are already PNG on disk.
* OSS listdir is slow (~30s per dir). We cache the discovered file list to a
  JSON index so subsequent runs skip re-listing.
* `iter_real_frames` yields (src_id, PIL.Image) for the creator agent in
  Phase 1 (unchanged interface).
* `scan_fake_method_index` yields {method: [frame_paths]} for profile
  construction (unchanged interface).
"""
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Iterator, List, Tuple

from PIL import Image


IMG_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
VID_EXTS = (".mp4", ".avi", ".mov", ".mkv")


def _walk_frames_fast(root: str, cache_file: str = None, compressions=("c23", "c40", "raw")) -> List[str]:
    """
    Walk a FF++ subtree that is organised as:
        root / <cls> / <compression> / frames / <vid> / <frame>.png
    Falls back to full os.walk for non-standard layouts.
    Caches the result JSON to `cache_file`.
    """
    if cache_file and os.path.exists(cache_file):
        try:
            with open(cache_file) as f:
                files = json.load(f)
            if files:
                return files
        except Exception:
            pass

    out: List[str] = []

    # Try the structured short-circuit first (5-6 listdir calls instead of 5000)
    try:
        if os.path.isdir(root):
            cls_dirs = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
        else:
            cls_dirs = []
    except Exception:
        cls_dirs = []

    short_circuit_ok = False
    for cls in cls_dirs:
        cls_p = os.path.join(root, cls)
        # look for "frames" under any compression, or directly under cls
        comp_candidates = [c for c in compressions if os.path.isdir(os.path.join(cls_p, c))]
        if not comp_candidates:
            # some subsets skip compression tier
            if os.path.isdir(os.path.join(cls_p, "frames")):
                comp_candidates = [""]
        for c in comp_candidates:
            frames_dir = os.path.join(cls_p, c, "frames") if c else os.path.join(cls_p, "frames")
            if not os.path.isdir(frames_dir):
                continue
            short_circuit_ok = True
            try:
                vids = os.listdir(frames_dir)
            except Exception:
                continue
            # Fan out the per-video listdir over a thread pool — OSS is slow
            # per-call but tolerates high concurrency very well.
            def _one_vid(v):
                vp = os.path.join(frames_dir, v)
                got = []
                if not os.path.isdir(vp):
                    if v.lower().endswith(IMG_EXTS):
                        got.append(vp)
                    return got
                try:
                    for fn in os.listdir(vp):
                        if fn.lower().endswith(IMG_EXTS):
                            got.append(os.path.join(vp, fn))
                except Exception:
                    return got
                return got

            with ThreadPoolExecutor(max_workers=32) as ex:
                for chunk in ex.map(_one_vid, vids, chunksize=4):
                    out.extend(chunk)

    if not short_circuit_ok:
        # fallback: slow but correct
        for dp, _, fns in os.walk(root):
            for fn in fns:
                lo = fn.lower()
                if lo.endswith(IMG_EXTS) or lo.endswith(VID_EXTS):
                    out.append(os.path.join(dp, fn))

    if cache_file and out:
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        with open(cache_file, "w") as f:
            json.dump(out, f)
    return out


def iter_real_frames(
    real_root: str,
    n_total: int,
    frames_per_video: int = 4,  # kept for API compat; ignored for image layout
    seed: int = 0,
    cache_file: str = None,
) -> Iterator[Tuple[str, Image.Image]]:
    rng = random.Random(seed)
    files = _walk_frames_fast(real_root, cache_file=cache_file)
    rng.shuffle(files)
    emitted = 0
    for f in files:
        if emitted >= n_total:
            return
        try:
            img = Image.open(f).convert("RGB")
        except Exception:
            continue
        yield f, img
        emitted += 1


def scan_fake_method_index(fake_root: str, cache_dir: str = None) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    if not os.path.isdir(fake_root):
        return out
    try:
        methods = sorted(os.listdir(fake_root))
    except Exception:
        return out
    for method in methods:
        mroot = os.path.join(fake_root, method)
        if not os.path.isdir(mroot):
            continue
        cache_file = os.path.join(cache_dir, f"fake_{method}.json") if cache_dir else None
        out[method] = _walk_frames_fast(mroot, cache_file=cache_file)
    return out


def infer_target_id(path: str) -> str:
    # path like .../frames/033_097/049.png -> 033_097
    parts = path.split(os.sep)
    if "frames" in parts:
        i = parts.index("frames")
        if i + 1 < len(parts):
            return parts[i + 1]
    return os.path.splitext(os.path.basename(path))[0]
