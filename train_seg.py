# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Blind-path segmentation with SegFormer.

Settings live in `ultralytics/cfg/sidewalk/seg.yaml`; override any of them with `--opt key=value`.

    python train_seg.py
    python train_seg.py --opt tp_dir=/root/autodl-tmp/TP-Dataset --opt epochs=60
    python train_seg.py --opt segformer=nvidia/mit-b0 --opt batch=16 --opt size=512

Patch 级难例采样（开题报告 3.3）：
    python train_seg.py --opt crop=true --opt patch_sampler=false   # 对照：均匀裁剪
    python train_seg.py --opt crop=true --opt patch_sampler=true    # 实验：难例采样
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

from patch_sampler import CellIndex, PatchSampler

# from tests import test_cli

ROOT = Path(__file__).resolve().parent
DEFAULT_CFG = ROOT / "ultralytics" / "cfg" / "sidewalk" / "seg.yaml"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
# test_cli

def index_file(root: Path, cfg: dict, split: str) -> Path:
    """划分文件路径：`<tp_dir>/<index_dir>/<split>.txt`。

    index_dir 允许写 `Index`、`Index/seg` 或简称 `seg`（自动补 `Index/` 前缀），也接受绝对路径。
    """
    root = Path(root)
    d = Path(str(cfg.get("index_dir", "Index")))
    if d.is_absolute():
        base = d
    else:
        cands = [root / d, root / "Index" / d]
        base = next((c for c in cands if (c / f"{split}.txt").exists()), cands[0])
    return base / f"{split}.txt"


def index_tag(cfg: dict) -> str:
    """把 index_dir 压成一个短标签，用于区分 cell 索引缓存（Index→base，Index/seg→seg）。"""
    name = Path(str(cfg.get("index_dir", "Index"))).name
    return "base" if name.lower() == "index" else name


class TPDataset(Dataset):
    """TP-Dataset loader; Index/{split}.txt lines look like 'Part02/0416'."""

    def __init__(self, root: Path, split: str, size: int, augment: bool, cfg: dict):
        """Collect the split file list and augmentation settings."""
        self.root, self.size, self.augment = Path(root), size, augment
        self.flip, self.color, self.color_scale = cfg["aug_flip"], cfg["aug_color"], cfg["aug_color_scale"]
        self.items = [l.strip() for l in index_file(self.root, cfg, split).read_text().splitlines() if l.strip()]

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


class TPCropDataset(Dataset):
    """裁剪训练集：从一个被采样的 patch 出发，取包含它的 size×size 窗口。

    与 `TPDataset` 的区别只在取样方式：先把短边缩到 `size`（与整图 resize 同尺度），
    再按 cell 网格切成 patch，一个训练样本 = 以某个 patch 为中心的窗口，
    这样 patch 级采样才真正改变"看到什么"，而不是退化成图像级重采样。
    """

    def __init__(self, root: Path, index: CellIndex, size: int, augment: bool, cfg: dict):
        """绑定 cell 索引与增强参数。"""
        self.root, self.size, self.augment = Path(root), size, augment
        self.flip, self.color, self.color_scale = cfg["aug_flip"], cfg["aug_color"], cfg["aug_color_scale"]
        self.index = index
        self.items = index.items
        self.patch = int(cfg["patch_size"])
        self.k = size // self.patch
        if self.k * self.patch != size:
            raise SystemExit(f"size={size} 必须是 patch_size={self.patch} 的整数倍")
        self.seed = int(cfg["seed"])
        self.rng = np.random.default_rng(self.seed)
        self.plan = np.arange(index.n_cells, dtype=np.int64)
        self._worker_rng: dict[int, np.random.Generator] = {}

    def set_plan(self, ids: np.ndarray) -> None:
        """设置本轮要训练的 cell 序列（由采样器或均匀抽样给出）。"""
        self.plan = np.asarray(ids, np.int64)
        self._worker_rng = {}

    def __len__(self) -> int:
        """本轮样本数。"""
        return len(self.plan)

    def rng_for_worker(self) -> np.random.Generator:
        """每个 DataLoader worker 用独立随机流，避免 4 个 worker 产生同一组抖动。"""
        info = torch.utils.data.get_worker_info()
        wid = 0 if info is None else int(info.id)
        if wid not in self._worker_rng:
            self._worker_rng[wid] = np.random.default_rng(self.seed * 1000 + wid)
        return self._worker_rng[wid]

    def __getitem__(self, i: int):
        """取第 i 个 cell 所在的裁剪窗口。"""
        cell = int(self.plan[i])
        n_img, a, b, ids = self.index.crop_of(cell, self.k, self.rng_for_worker())
        rel = self.items[n_img]
        W, H = int(self.index.wh[n_img][0]), int(self.index.wh[n_img][1])
        img = Image.open(self.root / "JPEGImages" / f"{rel}.jpg").convert("RGB").resize((W, H), Image.BILINEAR)
        msk = Image.open(self.root / "GroundTruth" / f"{rel}.png").convert("L").resize((W, H), Image.NEAREST)
        box = (a * self.patch, b * self.patch, a * self.patch + self.size, b * self.patch + self.size)
        x = np.asarray(img.crop(box), np.float32) / 255.0
        y = (np.asarray(msk.crop(box), np.uint8) > 127).astype(np.int64)
        if self.augment:
            if np.random.rand() < self.flip:
                x, y = x[:, ::-1], y[:, ::-1]
            if np.random.rand() < self.color:
                x = np.clip(x * np.float32(np.random.uniform(1 - self.color_scale, 1 + self.color_scale)), 0, 1)
        x = ((x - MEAN) / STD).astype(np.float32)
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), torch.from_numpy(y.copy()), torch.from_numpy(ids)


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
            "Precision": float(tp[1] / max(tp[1] + fp[1], 1e-9)),
            "Recall": float(tp[1] / max(tp[1] + fn[1], 1e-9)),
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
    outdir = Path(cfg["out"])
    outdir.mkdir(parents=True, exist_ok=True)

    model = SegformerForSemanticSegmentation.from_pretrained(
        cfg["segformer"], num_labels=int(cfg["num_classes"]), ignore_mismatched_sizes=True
    ).to(dev)

    size, batch, workers, epochs = int(cfg["size"]), int(cfg["batch"]), int(cfg["workers"]), int(cfg["epochs"])
    crop_mode = bool(cfg["crop"]) or bool(cfg["patch_sampler"])
    sampler, index = None, None
    if crop_mode:
        items = [l.strip() for l in index_file(root, cfg, "train").read_text().splitlines() if l.strip()]
        cache = ROOT / "runs" / "cache" / f"cells_{index_tag(cfg)}_train_{size}_{int(cfg['patch_size'])}.npz"
        index = CellIndex(root, items, size, int(cfg["patch_size"]), cache)
        tr = DataLoader(TPCropDataset(root, index, size, True, cfg), batch, shuffle=False,
                        num_workers=workers, pin_memory=True, drop_last=True)
        samples = max(int(cfg["samples_per_epoch"]) // batch * batch, batch)
        tr.dataset.set_plan(np.arange(samples, dtype=np.int64))
        steps = samples // batch
        if bool(cfg["patch_sampler"]):
            sampler = PatchSampler(index, float(cfg["alpha"]), float(cfg["beta_start"]), float(cfg["beta_end"]),
                                   float(cfg["bg_patch_weight"]), float(cfg["patch_cap"]), int(cfg["seed"]))
        print(f"cell 网格 {index.n_cells} 个 patch，每轮采样 {samples} 个")
    else:
        tr = DataLoader(TPDataset(root, "train", size, True, cfg), batch, shuffle=True,
                        num_workers=workers, pin_memory=True, drop_last=True)
        steps = len(tr)
    va = DataLoader(TPDataset(root, "val", size, False, cfg), int(cfg["val_batch"]), num_workers=workers)
    mode = "patch 难例采样" if sampler else ("裁剪(均匀)" if crop_mode else "整图 resize")
    print(f"train {len(tr.dataset)} / val {len(va.dataset)} | {cfg['segformer']} @ {size} | {mode}")

    opt = build_optimizer(model, cfg)
    total = max(steps * epochs, 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (1 - s / total) ** float(cfg["poly_power"]))
    amp = bool(cfg["amp"]) and dev.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    best = -1.0

    for ep in range(1, epochs + 1):
        if crop_mode:
            if sampler is not None:
                tr.dataset.set_plan(sampler.sample(steps * batch, ep, epochs))
            else:
                rng = np.random.default_rng(int(cfg["seed"]) + ep)
                tr.dataset.set_plan(rng.choice(index.n_cells, steps * batch, replace=False))
        if int(cfg["freeze_epochs"]) and ep == int(cfg["freeze_epochs"]) + 1:
            for p in model.parameters():
                p.requires_grad_(True)
            print(f"[ep{ep}] 解冻编码器")
        if ep <= int(cfg["freeze_epochs"]):
            for n, p in model.named_parameters():
                p.requires_grad_(n.startswith("decode_head"))

        model.train()
        t0 = time.time()
        for it, batch_data in enumerate(tr):
            x, y = batch_data[0].to(dev, non_blocking=True), batch_data[1].to(dev, non_blocking=True)
            cid = batch_data[2] if len(batch_data) > 2 else None
            with torch.autocast("cuda", enabled=amp):
                logits = F.interpolate(model(pixel_values=x).logits, size=y.shape[-2:], mode="bilinear", align_corners=False)
                ce_map = F.cross_entropy(logits, y, reduction="none")
                loss = float(cfg["ce_weight"]) * ce_map.mean() + float(cfg["dice_weight"]) * dice_loss(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if float(cfg["grad_clip"]) > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            scaler.step(opt)
            scaler.update()
            sched.step()
            if sampler is not None:
                # 逐 cell 平均损失 → 更新难度 EMA（只做统计，不回传梯度）
                k = tr.dataset.k
                b_, h_, w_ = y.shape
                cell_loss = ce_map.detach().float().reshape(b_, k, h_ // k, k, w_ // k).mean(dim=(2, 4)).reshape(b_, -1)
                sampler.update(cid.numpy(), cell_loss.cpu().numpy())
            if it % int(cfg["log_every"]) == 0:
                print(f"  ep{ep} it{it}/{steps} loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e}", flush=True)

        model.eval()
        meter = SegMeter()
        with torch.no_grad():
            for x, y in va:
                x, y = x.to(dev), y.to(dev)
                lg = F.interpolate(model(pixel_values=x).logits, size=y.shape[-2:], mode="bilinear", align_corners=False)
                meter.update(lg.float(), y)
        m = meter.compute()
        print(f"[ep{ep}] " + " ".join(f"{k}={v:.4f}" for k, v in m.items()) + f" | {time.time() - t0:.0f}s")
        if sampler is not None:
            st = sampler.history[-1]
            print(f"  sampler β={st['beta']:.2f} 含盲道={st['sel_fg_ratio']:.2f} "
                  f"权重增益={st['weight_gain']:.2f} 难例占比={st['hard_share']:.2f}", flush=True)

        if m["mIoU"] > best:
            best = m["mIoU"]
            torch.save(model.state_dict(), outdir / "best.pth")
            json.dump(m, open(outdir / "best_metrics.json", "w"), indent=1)
            print("  -> best", round(best, 4))
        if int(cfg["save_period"]) > 0 and ep % int(cfg["save_period"]) == 0:
            torch.save(model.state_dict(), outdir / f"ep{ep}.pth")

    json.dump(cfg, open(outdir / "config.json", "w"), indent=1, ensure_ascii=False)
    if sampler is not None:
        sampler.save(outdir / "patch_sampler")
    print("完成，最佳 mIoU =", best)


if __name__ == "__main__":
    main()
