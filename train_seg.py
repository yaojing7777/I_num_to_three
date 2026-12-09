# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Blind-path segmentation with SegFormer.

Settings live in `ultralytics/cfg/sidewalk/seg.yaml`; override any of them with `--opt key=value`.

    python train_seg.py
    python train_seg.py --opt tp_dir=/root/autodl-tmp/TP-Dataset --opt epochs=60
    python train_seg.py --opt segformer=nvidia/mit-b0 --opt batch=16 --opt size=512
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
DEFAULT_CFG = ROOT / "ultralytics" / "cfg" / "sidewalk" / "seg.yaml"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class TPDataset(Dataset):
    """TP-Dataset loader; Index/{split}.txt lines look like 'Part02/0416'."""

    def __init__(self, root: Path, split: str, size: int, augment: bool, cfg: dict):
        """Collect the split file list and augmentation settings."""
        self.root, self.size, self.augment = Path(root), size, augment
        self.flip, self.color, self.color_scale = cfg["aug_flip"], cfg["aug_color"], cfg["aug_color_scale"]
        self.items = [l.strip() for l in (self.root / "Index" / f"{split}.txt").read_text().splitlines() if l.strip()]

    def __len__(self) -> int:
        """Number of samples."""
        return len(self.items)

    def __getitem__(self, i: int):
        """Load and normalise one image/mask pair."""
        rel = self.items[i]
        img = Image.open(self.root / "JPEGImages" / f"{rel}.jpg").convert("RGB").resize((self.size, self.size), Image.BILINEAR)
        msk = Image.open(self.root / "GroundTruth" / f"{rel}.png").convert("L").resize((self.size, self.size), Image.NEAREST)
        x = np.asarray(img, np.float32) / 255.0
        y = (np.asarray(msk, np.uint8) > 127).astype(np.int64)
        if self.augment:
            if np.random.rand() < self.flip:
                x, y = x[:, ::-1], y[:, ::-1]
            if np.random.rand() < self.color:
                x = np.clip(x * np.float32(np.random.uniform(1 - self.color_scale, 1 + self.color_scale)), 0, 1)
        x = ((x - MEAN) / STD).astype(np.float32)
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), torch.from_numpy(y.copy())


class SegMeter:
    """mIoU / Dice / boundary F1 / break rate."""

    def __init__(self) -> None:
        """Reset accumulators."""
        self.reset()

    def reset(self) -> None:
        """Clear all accumulators."""
        self.conf = np.zeros((2, 2), np.int64)
        self.di = self.du = 0.0
        self.btp = self.bfp = self.bfn = 0.0
        self.brk, self.n = 0.0, 0

    @torch.no_grad()
    def update(self, logits: torch.Tensor, target: torch.Tensor) -> None:
        """Accumulate statistics for one batch."""
        import cv2

        pred = logits.argmax(1).cpu().numpy().astype(np.uint8)
        gt = target.cpu().numpy().astype(np.uint8)
        k5 = np.ones((5, 5), np.uint8)
        for p, g in zip(pred, gt):
            self.conf += np.bincount((g * 2 + p).ravel(), minlength=4).reshape(2, 2)
            self.di += 2.0 * ((p == 1) & (g == 1)).sum()
            self.du += (p == 1).sum() + (g == 1).sum()
            bp, bg = cv2.dilate(p, k5) - cv2.erode(p, k5), cv2.dilate(g, k5) - cv2.erode(g, k5)
            self.btp += float((bp & cv2.dilate(bg, k5)).sum())
            self.bfp += float((bp & ~cv2.dilate(bg, k5)).sum())
            self.bfn += float((bg & ~cv2.dilate(bp, k5)).sum())
            npred = max(cv2.connectedComponents(p, connectivity=8)[0] - 1, 0)
            ngt = max(cv2.connectedComponents(g, connectivity=8)[0] - 1, 0)
            if ngt:
                self.brk += abs(npred - ngt) / ngt
                self.n += 1

    def compute(self) -> dict:
        """Return the metric dict."""
        c = self.conf.astype(np.float64)
        tp, fp, fn = np.diag(c), c.sum(0) - np.diag(c), c.sum(1) - np.diag(c)
        iou = tp / np.maximum(tp + fp + fn, 1e-9)
        prec, rec = self.btp / max(self.btp + self.bfp, 1e-9), self.btp / max(self.btp + self.bfn, 1e-9)
        return {
            "mIoU": float(np.nanmean(iou)),
            "IoU_fg": float(iou[1]),
            "pixel_acc": float(tp.sum() / max(c.sum(), 1)),
            "Dice": float(self.di / max(self.du, 1e-9)),
            "BoundaryF1": float(2 * prec * rec / max(prec + rec, 1e-9)),
            "BreakRate": float(self.brk / max(self.n, 1)),
        }


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Soft Dice loss on the foreground class."""
    p, t = logits.softmax(1)[:, 1], (target == 1).float()
    return 1 - (2 * (p * t).sum()) / (p.sum() + t.sum()).clamp(min=1e-6)


def build_optimizer(model, cfg: dict):
    """Return (optimizer, scheduler) built from the config."""
    name, lr, wd = cfg["optimizer"], float(cfg["lr"]), float(cfg["weight_decay"])
    if name == "SGD":
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    elif name == "Adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    return opt


def main() -> None:
    """Train SegFormer on the blind-path masks and keep the best-mIoU checkpoint."""
    from ultralytics.utils.sidewalk_cli import parse_with_cfg

    cfg, ns = parse_with_cfg(DEFAULT_CFG, __doc__)
    if ns.print_cfg:
        print(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
        return

    from transformers import SegformerForSemanticSegmentation

    torch.manual_seed(int(cfg["seed"]))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(cfg["tp_dir"])
    outdir = Path(cfg["project"]) / str(cfg["name"])
    if not outdir.is_absolute():
        outdir = ROOT / outdir
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"输出目录 {outdir}")

    model = SegformerForSemanticSegmentation.from_pretrained(
        cfg["segformer"], num_labels=int(cfg["num_classes"]), ignore_mismatched_sizes=True
    ).to(dev)

    tr = DataLoader(TPDataset(root, "train", int(cfg["size"]), True, cfg), int(cfg["batch"]),
                    shuffle=True, num_workers=int(cfg["workers"]), pin_memory=True, drop_last=True)
    va = DataLoader(TPDataset(root, "val", int(cfg["size"]), False, cfg), int(cfg["val_batch"]),
                    num_workers=int(cfg["workers"]))
    print(f"train {len(tr.dataset)} / val {len(va.dataset)} | {cfg['segformer']} @ {cfg['size']}")

    opt = build_optimizer(model, cfg)
    total = max(len(tr) * int(cfg["epochs"]), 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (1 - s / total) ** float(cfg["poly_power"]))
    amp = bool(cfg["amp"]) and dev.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    best = -1.0

    for ep in range(1, int(cfg["epochs"]) + 1):
        if int(cfg["freeze_epochs"]) and ep == int(cfg["freeze_epochs"]) + 1:
            for p in model.parameters():
                p.requires_grad_(True)
            print(f"[ep{ep}] 解冻编码器")
        if ep <= int(cfg["freeze_epochs"]):
            for n, p in model.named_parameters():
                p.requires_grad_(n.startswith("decode_head"))

        model.train()
        t0 = time.time()
        for it, (x, y) in enumerate(tr):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", enabled=amp):
                logits = F.interpolate(model(pixel_values=x).logits, size=y.shape[-2:], mode="bilinear", align_corners=False)
                loss = float(cfg["ce_weight"]) * F.cross_entropy(logits, y) + float(cfg["dice_weight"]) * dice_loss(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if float(cfg["grad_clip"]) > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            scaler.step(opt)
            scaler.update()
            sched.step()
            if it % int(cfg["log_every"]) == 0:
                print(f"  ep{ep} it{it}/{len(tr)} loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e}", flush=True)

        model.eval()
        meter = SegMeter()
        with torch.no_grad():
            for x, y in va:
                x, y = x.to(dev), y.to(dev)
                lg = F.interpolate(model(pixel_values=x).logits, size=y.shape[-2:], mode="bilinear", align_corners=False)
                meter.update(lg.float(), y)
        m = meter.compute()
        print(f"[ep{ep}] " + " ".join(f"{k}={v:.4f}" for k, v in m.items()) + f" | {time.time() - t0:.0f}s")

        if m["mIoU"] > best:
            best = m["mIoU"]
            torch.save(model.state_dict(), outdir / "best.pth")
            json.dump(m, open(outdir / "best_metrics.json", "w"), indent=1)
            print("  -> best", round(best, 4))
        if int(cfg["save_period"]) > 0 and ep % int(cfg["save_period"]) == 0:
            torch.save(model.state_dict(), outdir / f"ep{ep}.pth")

    json.dump(cfg, open(outdir / "config.json", "w"), indent=1, ensure_ascii=False)
    print("完成，最佳 mIoU =", best)


if __name__ == "__main__":
    main()
