"""
Download third-party forgery models (with emphasis on diffusion-based ones)
from HuggingFace into Agent4FaceForgery/third_party_models/.

Designed for background execution: each repo downloads independently and
logs to its own file, so a partial failure doesn't kill the whole batch.

Usage:
  python scripts/download_models.py                    # all models
  python scripts/download_models.py --only inswapper   # subset

Env:
  HF_ENDPOINT          override if you have a mirror (e.g. hf-mirror.com)
  HF_HUB_ENABLE_HF_TRANSFER=1  for faster downloads
"""
import argparse
import os
import sys
import time
import traceback

from huggingface_hub import snapshot_download, hf_hub_download


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEST_ROOT = os.path.join(ROOT, "third_party_models")


# repo_id -> (local_subdir, kind, optional allow_patterns)
MODELS = {
    # ---- face detection / classical swap (small, critical) ----
    "public-data/insightface": ("insightface_buffalo", "snapshot", None),
    "ezioruan/inswapper_128.onnx": ("inswapper_128", "file",
                                    ["inswapper_128.onnx", "README.md"]),
    "netrunner-exe/SimSwap-models": ("simswap", "snapshot", None),

    # ---- diffusion-based face identity / swap ----
    "h94/IP-Adapter-FaceID": ("ip_adapter_faceid", "snapshot",
                              ["*.safetensors", "*.bin", "*.pt", "*.json", "README.md"]),
    "InstantX/InstantID": ("instantid", "snapshot",
                           ["*.safetensors", "*.bin", "*.json", "config.yaml", "README.md"]),
    "guozinan/PuLID": ("pulid", "snapshot", None),
    "TencentARC/PhotoMaker": ("photomaker", "snapshot",
                              ["*.safetensors", "*.bin", "README.md", "*.json"]),

    # ---- generic IP-Adapter for attribute conditioning ----
    "h94/IP-Adapter": ("ip_adapter", "snapshot",
                       ["models/ip-adapter_sd15.bin",
                        "models/image_encoder/*",
                        "README.md"]),
}


def run_one(repo_id: str, subdir: str, kind: str, allow):
    dest = os.path.join(DEST_ROOT, subdir)
    os.makedirs(dest, exist_ok=True)
    log_path = os.path.join(DEST_ROOT, f"{subdir}.log")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    log(f"START {repo_id} -> {dest}  kind={kind}")
    try:
        if kind == "snapshot":
            snapshot_download(
                repo_id=repo_id,
                local_dir=dest,
                local_dir_use_symlinks=False,
                allow_patterns=allow,
                max_workers=4,
            )
        elif kind == "file":
            for f in allow or []:
                try:
                    hf_hub_download(
                        repo_id=repo_id, filename=f, local_dir=dest,
                        local_dir_use_symlinks=False,
                    )
                except Exception as e:
                    log(f"  file skip {f}: {e}")
        log("DONE")
        return True
    except Exception as e:
        log(f"FAIL {repo_id}: {type(e).__name__}: {e}")
        traceback.print_exc()
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None,
                    help="substring filter: only download repos whose subdir contains this")
    args = ap.parse_args()
    os.makedirs(DEST_ROOT, exist_ok=True)

    items = list(MODELS.items())
    if args.only:
        items = [(r, x) for r, x in items if args.only.lower() in x[0].lower() or args.only.lower() in r.lower()]
        print(f"[filter] {args.only} -> {len(items)} repos")

    ok, fail = 0, 0
    for repo_id, (subdir, kind, allow) in items:
        if run_one(repo_id, subdir, kind, allow):
            ok += 1
        else:
            fail += 1
    print(f"\n[summary] ok={ok} fail={fail}")
    sys.exit(0 if fail == 0 else 1)


if __name__ == "__main__":
    main()
