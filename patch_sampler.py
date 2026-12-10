# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Patch 级难例采样器（对应开题报告 3.3 节）。

把训练图按 `patch` 边长划成网格，每个 patch 维护一个损失 EMA：
    L_p^t = alpha * L_p^(t-1) + (1 - alpha) * l_p^t
每个 epoch 结束时用上一轮的统计重算采样权重：
    A_p = L_p / (mean(L) + eps)            # 难度项，归一化到均值 1
    f_p = 1 if patch 含前景 else bg_weight  # 类别频率项
    w_p = (1 - beta) * f_p + beta * A_p     # beta 随轮次从 beta_start 升到 beta_end
连续多轮被选中的 patch 按 1 / (1 + max(0, hits - cap)) 降权，避免只刷少数难样本。

用法（在 train_seg.py 内部）：
    cells = CellIndex.build(root, items, size=512, patch=128)
    sampler = PatchSampler(cells, alpha=0.9, ...)
    ids = sampler.sample(2000, epoch, epochs)     # 本轮要采的 patch
    dataset.set_plan(ids)
    ... 训练后 ...
    sampler.update(cell_ids_of_batch, cell_loss_of_batch)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

__all__ = ("CellIndex", "PatchSampler")


class CellIndex:
    """按 patch 网格建立 cell 索引，并统计每个 cell 的前景占比。"""

    def __init__(self, root: Path, items: list[str], size: int, patch: int, cache: Path | None = None):
        """读取（或命中缓存）每个 cell 的前景占比。"""
        self.root, self.items, self.size, self.patch = Path(root), items, size, patch
        cache = Path(cache) if cache else None
        if cache and cache.exists():
            z = np.load(cache, allow_pickle=True)
            if len(z["items"]) == len(items) and str(z["items"][0]) == items[0]:
                self._load(z)
                return
        self._build()
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                cache, items=np.array(items, dtype=object), wh=self.wh, nx=self.nx, ny=self.ny,
                offsets=self.offsets, fg=self.fg, img=self.img, iy=self.iy, ix=self.ix,
            )

    def _load(self, z) -> None:
        """从 npz 恢复。"""
        self.wh, self.nx, self.ny = z["wh"], z["nx"], z["ny"]
        self.offsets, self.fg, self.img, self.iy, self.ix = z["offsets"], z["fg"], z["img"], z["iy"], z["ix"]
        self.n_cells = int(len(self.fg))

    def _build(self) -> None:
        """遍历一次掩码，按 patch 网格统计前景占比（0~1）。"""
        wh, nx, ny, fg, img, iy_l, ix_l = [], [], [], [], [], [], []
        off, p = 0, self.patch
        for i, rel in enumerate(self.items):
            w, h = Image.open(self.root / "JPEGImages" / f"{rel}.jpg").size
            s = self.size / min(w, h)
            W, H = max(int(round(w * s)), self.size), max(int(round(h * s)), self.size)
            gx, gy = W // p, H // p
            m = Image.open(self.root / "GroundTruth" / f"{rel}.png").convert("L").resize((W, H), Image.NEAREST)
            m = (np.asarray(m, np.uint8) > 127)[: gy * p, : gx * p].reshape(gy, p, gx, p)
            ratio = m.mean(axis=(1, 3), dtype=np.float32)
            fy, fx = np.meshgrid(np.arange(gy), np.arange(gx), indexing="ij")
            wh.append([W, H])
            nx.append(gx)
            ny.append(gy)
            fg.append(ratio.ravel())
            img.append(np.full(gy * gx, i, np.int32))
            iy_l.append(fy.ravel().astype(np.int32))
            ix_l.append(fx.ravel().astype(np.int32))
            off += gy * gx
            if (i + 1) % 200 == 0:
                print(f"  cell 索引 {i + 1}/{len(self.items)}", flush=True)
        self.wh, self.nx, self.ny = np.array(wh), np.array(nx), np.array(ny)
        self.fg = np.concatenate(fg)
        self.img, self.iy, self.ix = np.concatenate(img), np.concatenate(iy_l), np.concatenate(ix_l)
        self.offsets = np.concatenate([[0], np.cumsum(np.array(self.nx) * np.array(self.ny))[:-1]]).astype(np.int64)
        self.n_cells = int(len(self.fg))

    def crop_of(self, cell: int, k: int, rng: np.random.Generator) -> tuple[int, int, int, np.ndarray]:
        """给一个 cell，返回包含它的 k×k 裁剪：图像号、(a,b) 原点、裁剪内 cell id（行优先）。"""
        i = int(self.img[cell])
        iy, ix, gx, gy = int(self.iy[cell]), int(self.ix[cell]), int(self.nx[i]), int(self.ny[i])
        a = int(rng.integers(max(0, ix - k + 1), min(ix, gx - k) + 1))
        b = int(rng.integers(max(0, iy - k + 1), min(iy, gy - k) + 1))
        ids = (self.offsets[i] + (np.arange(b, b + k)[:, None] * gx + np.arange(a, a + k)[None, :])).ravel()
        return i, a, b, ids.astype(np.int64)


class PatchSampler:
    """难度 EMA + 类别频率的组合采样器。"""

    def __init__(self, index: CellIndex, alpha: float = 0.9, beta_start: float = 0.3, beta_end: float = 0.7,
                 bg_weight: float = 0.05, cap: float = 3.0, seed: int = 42):
        """初始化统计量；未观测到的 cell 难度按 1 处理。"""
        self.index = index
        self.n = index.n_cells
        self.alpha, self.beta_start, self.beta_end = float(alpha), float(beta_start), float(beta_end)
        self.bg_weight, self.cap = float(bg_weight), float(cap)
        self.rng = np.random.default_rng(seed)
        self.loss = np.zeros(self.n, np.float64)   # EMA 难度
        self.seen = np.zeros(self.n, bool)
        self.hits = np.zeros(self.n, np.float64)   # 近期被选中次数（每轮衰减一半）
        self.history: list[dict] = []

    def beta_at(self, epoch: int, epochs: int) -> float:
        """β 随轮次线性升温：前期以类别频率为主，后期转向难度。"""
        if epochs <= 1:
            return self.beta_end
        return self.beta_start + (self.beta_end - self.beta_start) * (epoch - 1) / (epochs - 1)

    def weights(self, beta: float) -> np.ndarray:
        """类别频率项与难度项线性组合，并施加采样上限惩罚。

        难度项写成 f·d 而不是直接 d：未观测 patch 的难度恒为 1，若直接线性组合，
        β 升高后纯背景 patch 会被抬到与前景同量级；乘上 f 后背景始终被压制。
        """
        f = np.where(self.index.fg > 0, 1.0, self.bg_weight)
        f = f / max(f.mean(), 1e-9)
        if self.seen.any():
            d = np.ones(self.n)
            d[self.seen] = self.loss[self.seen] / max(self.loss[self.seen].mean(), 1e-9)
        else:
            d = np.ones(self.n)
        w = (1.0 - beta) * f + beta * (f * d)
        w = w / (1.0 + np.maximum(0.0, self.hits - self.cap))
        return w / w.sum()

    def sample(self, k: int, epoch: int, epochs: int) -> np.ndarray:
        """按当前权重抽 k 个 cell（不放回），并更新命中计数。"""
        beta = self.beta_at(epoch, epochs)
        self.hits *= 0.5
        p = self.weights(beta)
        k = min(k, self.n)
        ids = self.rng.choice(self.n, size=k, replace=False, p=p)
        self.hits[ids] += 1.0
        p_sel = p[ids]
        med = float(np.median(self.loss[self.seen])) if self.seen.any() else 0.0
        self.history.append({
            "epoch": epoch, "beta": round(beta, 3),
            "sel_fg_ratio": round(float((self.index.fg[ids] > 0).mean()), 4),
            "weight_gain": round(float(p_sel.mean() / p.mean()), 3),
            "hard_share": round(float((self.loss[ids] > med).mean()), 4),
            "seen": int(self.seen.sum()),
        })
        return ids

    def update(self, ids: np.ndarray, loss: np.ndarray) -> None:
        """用本 batch 的逐 cell 损失更新 EMA。"""
        ids = np.asarray(ids).ravel()
        loss = np.asarray(loss, np.float64).ravel()
        self.loss[ids] = np.where(self.seen[ids], self.alpha * self.loss[ids] + (1 - self.alpha) * loss, loss)
        self.seen[ids] = True

    def save(self, path: Path) -> None:
        """落盘统计量与逐轮记录，便于复现和事后分析。"""
        np.savez_compressed(path.with_suffix(".npz"), loss=self.loss, seen=self.seen, hits=self.hits)
        json.dump(self.history, open(path.with_suffix(".json"), "w", encoding="utf-8"), indent=1)