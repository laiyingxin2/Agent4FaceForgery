"""
Train Xception on FF++ as a binary real-vs-fake classifier. This model becomes
the `s_disc` scorer used by ARS in Phase 1.

Design choices for this environment:
  * OSS-mounted FF++ videos are slow to random-read, so we PRE-EXTRACT N frames
    per video to a local cache on first run (one pass, decord-driven).
  * `nn.DataParallel` across all visible GPUs (CUDA_VISIBLE_DEVICES=0,1,6).
    Simpler than torchrun-DDP, enough for a binary Xception.
  * `--frame_cache` auto-populated; subsequent runs skip extraction.
  * Saves *best* checkpoint by val AUC to `--out_ckpt`.
"""
import argparse
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .xception import XceptionDetector


IMG_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
VID_EXTS = (".mp4", ".avi", ".mov", ".mkv")


# ---------------------------------------------------------------------------
# Frame extraction / cache
# ---------------------------------------------------------------------------
def _find_leaves(root: str, cache_file: str = None) -> List[str]:
    # delegate to the shared frame-layout walker (much faster on OSS)
    from ..dataio.ffpp import _walk_frames_fast
    return _walk_frames_fast(root, cache_file=cache_file)


def _extract_frames_to_cache(video_path: str, cache_dir: str, n: int) -> List[str]:
    """Decode n evenly-spaced frames from video, write as jpg, return paths.
    Idempotent: if cache hit, skip."""
    key = video_path.replace("/", "_").replace(" ", "_")
    subdir = os.path.join(cache_dir, key[-180:])  # avoid max-filename
    os.makedirs(subdir, exist_ok=True)
    expected = [os.path.join(subdir, f"f{i:03d}.jpg") for i in range(n)]
    if all(os.path.exists(p) for p in expected):
        return expected
    try:
        from decord import VideoReader, cpu
        vr = VideoReader(video_path, ctx=cpu(0))
        L = len(vr)
        if L == 0:
            return []
        idxs = np.linspace(0, L - 1, num=min(n, L)).astype(int).tolist()
        frames = vr.get_batch(idxs).asnumpy()
        out = []
        for i, fr in enumerate(frames):
            p = expected[i]
            Image.fromarray(fr).save(p, quality=90)
            out.append(p)
        return out
    except Exception as e:
        print(f"[cache] fail {video_path}: {e}", flush=True)
        return []


def build_cache(
    real_root: str,
    fake_root: str,
    cache_root: str,
    frames_per_video: int,
    max_per_class: int,
    seed: int = 0,
) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
    """Walk FF++ once, pre-extract up to `max_per_class` frames per class.
    Returns (train-list, val-list) where each list = [(frame_path, label)]."""
    rng = random.Random(seed)
    os.makedirs(cache_root, exist_ok=True)

    index_path = os.path.join(cache_root, "index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            idx = json.load(f)
        if idx.get("frames_per_video") == frames_per_video and idx.get("max_per_class") == max_per_class:
            print(f"[cache] HIT {index_path}: "
                  f"real={len(idx['real'])} fake={len(idx['fake'])}", flush=True)
            return idx["real"], idx["fake"]

    real_files = _find_leaves(real_root, cache_file=os.path.join(cache_root, "real_paths.json"))
    fake_files = _find_leaves(fake_root, cache_file=os.path.join(cache_root, "fake_paths.json"))
    rng.shuffle(real_files)
    rng.shuffle(fake_files)
    print(f"[cache] walking real={len(real_files)} fake={len(fake_files)}", flush=True)

    def _collect(files, label, target):
        out: List[Tuple[str, int]] = []
        t0 = time.time()
        for i, f in enumerate(files):
            if len(out) >= target:
                break
            lo = f.lower()
            if lo.endswith(VID_EXTS):
                paths = _extract_frames_to_cache(f, os.path.join(cache_root, "frames"), frames_per_video)
                for p in paths:
                    out.append([p, label])
                    if len(out) >= target:
                        break
            else:
                # image already exists (FF++ pre-extracted frames layout)
                out.append([f, label])
            if (i + 1) % 500 == 0:
                dt = time.time() - t0
                print(f"[cache] label={label} i={i+1}/{len(files)} "
                      f"picked={len(out)}/{target} dt={dt:.1f}s", flush=True)
        return out

    real = _collect(real_files, 0, max_per_class)
    fake = _collect(fake_files, 1, max_per_class)

    with open(index_path, "w") as f:
        json.dump({"real": real, "fake": fake,
                   "frames_per_video": frames_per_video,
                   "max_per_class": max_per_class}, f)
    print(f"[cache] wrote index: real={len(real)} fake={len(fake)}", flush=True)
    return real, fake


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class FrameListDataset(Dataset):
    def __init__(self, items: List[Tuple[str, int]], img_size: int, train: bool = True):
        self.items = items
        aug = [transforms.RandomHorizontalFlip()] if train else []
        self.tf = transforms.Compose(
            [transforms.Resize((img_size, img_size))]
            + aug
            + [transforms.ToTensor(),
               transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])]
        )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (299, 299), (128, 128, 128))
        return self.tf(img), torch.tensor(float(label), dtype=torch.float32)


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------
def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # ---- cache
    real, fake = build_cache(
        real_root=args.ffpp_real,
        fake_root=args.ffpp_fake,
        cache_root=args.cache_dir,
        frames_per_video=args.frames_per_video,
        max_per_class=args.max_per_class,
        seed=args.seed,
    )
    all_items: List[Tuple[str, int]] = list(real) + list(fake)
    random.Random(args.seed).shuffle(all_items)

    n_val = max(1, int(len(all_items) * args.val_frac))
    val_items = all_items[:n_val]
    trn_items = all_items[n_val:]
    print(f"[data] train={len(trn_items)} val={len(val_items)}", flush=True)

    ds_trn = FrameListDataset(trn_items, args.img_size, train=True)
    ds_val = FrameListDataset(val_items, args.img_size, train=False)

    dl_trn = DataLoader(ds_trn, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, pin_memory=True, drop_last=True,
                        persistent_workers=args.num_workers > 0)
    dl_val = DataLoader(ds_val, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True,
                        persistent_workers=args.num_workers > 0)

    # ---- model (+ DataParallel across all visible GPUs)
    device = args.device
    model = XceptionDetector(pretrained=True)
    n_gpu = torch.cuda.device_count() if device.startswith("cuda") else 0
    print(f"[train] visible GPUs: {n_gpu}", flush=True)
    model = model.to(device)
    if n_gpu > 1:
        model = nn.DataParallel(model)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    crit = nn.BCEWithLogitsLoss()
    amp_on = bool(args.amp) and device.startswith("cuda")
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=amp_on)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=amp_on)  # torch<2.0 fallback

    os.makedirs(os.path.dirname(args.out_ckpt), exist_ok=True)
    best_auc = 0.0
    ckpt_meta = {"best_auc": 0.0, "epoch": -1, "args": vars(args)}

    for epoch in range(args.epochs):
        model.train()
        t_ep = time.time()
        running = 0.0
        for step, (x, y) in enumerate(dl_trn):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            try:
                _ac = torch.amp.autocast("cuda", enabled=amp_on)
            except (AttributeError, TypeError):
                _ac = torch.cuda.amp.autocast(enabled=amp_on)
            with _ac:
                logit = model(x)
                loss = crit(logit, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += loss.item()
            if step % args.log_every == 0:
                dt = time.time() - t_ep
                print(f"ep{epoch} st{step}/{len(dl_trn)} loss={running/(step+1):.4f} "
                      f"dt={dt:.1f}s", flush=True)

        # ---- val
        model.eval()
        probs, labels = [], []
        with torch.inference_mode():
            for x, y in dl_val:
                x = x.to(device, non_blocking=True)
                p = torch.sigmoid(model(x)).float().cpu().numpy().tolist()
                probs.extend(p)
                labels.extend(y.numpy().tolist())
        probs_a = np.array(probs)
        labels_a = np.array(labels)
        try:
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score(labels_a, probs_a) if len(set(labels_a)) > 1 else 0.0
        except Exception:
            auc = 0.0
        acc = float(((probs_a > 0.5) == (labels_a > 0.5)).mean())
        print(f"[val ep{epoch}] auc={auc:.4f} acc={acc:.4f}", flush=True)

        if auc > best_auc:
            best_auc = auc
            # save the underlying module so inference can load with strict=True
            state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
            torch.save({"model": state, "auc": auc, "epoch": epoch, "args": vars(args)}, args.out_ckpt)
            ckpt_meta = {"best_auc": auc, "epoch": epoch, "args": vars(args)}
            with open(args.out_ckpt + ".meta.json", "w") as f:
                json.dump(ckpt_meta, f, indent=2)
            print(f"[save] -> {args.out_ckpt}  best_auc={best_auc:.4f}", flush=True)

    print(f"Done. best_auc={best_auc:.4f}", flush=True)


def cli():
    p = argparse.ArgumentParser("xception_train")
    p.add_argument("--ffpp_real", type=str, required=True)
    p.add_argument("--ffpp_fake", type=str, required=True)
    p.add_argument("--out_ckpt", type=str, default="storage/xception/best.pt")
    p.add_argument("--cache_dir", type=str, default="storage/xception/cache")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--img_size", type=int, default=299)
    p.add_argument("--frames_per_video", type=int, default=8)
    p.add_argument("--max_per_class", type=int, default=20000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--val_frac", type=float, default=0.1)
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=2024)
    return p.parse_args()


if __name__ == "__main__":
    train(cli())
