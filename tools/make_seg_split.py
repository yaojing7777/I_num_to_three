# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""盲道分割：段级（segment-level）重划分。

原 Index/{train,val,predict}.txt 是帧级随机划分，同一段视频的相邻帧会同时出现在
训练与验证/测试中（实测 95.7% 的验证帧与某个训练帧相距 <= 2 帧），泄漏使指标虚高。
本脚本按"连续时间段"重新划分，同一个 run 整体只进一个 split，run 与 run 之间留
guard 帧不参与任何 split，因此任意 train/val/test 帧在时间上至少隔 guard 帧。

两种布局：
  cycle  （默认）block 轮转 + 同归属相邻块合并。val/test 在时间轴上分散，
                  只在"归属发生变化"的交界处丢 guard，交界两侧同属一个 split 的空档全部回收。
  thirds 每个 Part 按 60/20/20 切三段，只在两条边界各丢 guard，保留帧最多，
                  代价是 val/test 恒位于每段视频尾部。

    python tools/make_seg_split.py --dry-run                 # 看 cycle 分配表
    python tools/make_seg_split.py --layout thirds --dry-run  # 对比保留率
    python tools/make_seg_split.py                            # 落盘到 Index/seg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BLOCK = 40  # cycle 布局的 block 长度上限
GUARD = 12  # run 之间丢弃的帧数（时间上至少隔这么多帧）
MIN_BLOCK = 20  # 小于此长度的尾块并入上一块
MIN_PART = 60  # 帧数少于此的 Part 整体进 train（切不出三段，硬切必泄漏）
CYCLE = ["train", "train", "val", "train", "train", "predict"]  # 4:1:1
CODE = {"train": 0, "val": 1, "predict": 2}
NAME = {0: "train", 1: "val", 2: "predict"}


def collect(root: Path) -> dict[str, list[str]]:
    """按 Part 收集可用帧（图片与掩码都存在），按帧号排序。"""
    parts: dict[str, list[str]] = {}
    for d in sorted((root / "JPEGImages").iterdir()):
        if not d.is_dir():
            continue
        stems = sorted(
            p.stem for p in d.glob("*.jpg") if (root / "GroundTruth" / d.name / f"{p.stem}.png").exists()
        )
        if stems:
            parts[d.name] = stems
    return parts


def block_len(n: int) -> int:
    """帧数少时缩短 block，保证能切出 3 块（train/val/test 各一块）。"""
    if n >= 170:
        return BLOCK
    return max(MIN_BLOCK, min(BLOCK, (n - 2 * GUARD) // 3))


def plan_cycle(n: int) -> np.ndarray:
    """按 block 轮转打标签，未标注为 -1。

    块数很少时用固定归属（1→train，2→train+predict，3→train+val+predict，4→train+val+train+predict），
    否则沿用 4:1:1 的轮转节律，保证每个 Part 都能进到 val/test 而不至于全是 train。
    """
    b = block_len(n)
    spans, i, s = [], 0, 0
    while s + MIN_BLOCK <= n:
        spans.append((s, min(s + b, n)))
        i += 1
        s += b + GUARD
    k = len(spans)
    if k == 1:
        assign = ["train"]
    elif k == 2:
        assign = ["train", "predict"]
    elif k == 3:
        assign = ["train", "val", "predict"]
    elif k == 4:
        assign = ["train", "val", "train", "predict"]
    else:
        assign = [CYCLE[j % len(CYCLE)] for j in range(k)]
    lab = np.full(n, -1, dtype=np.int8)
    for (s, e), name in zip(spans, assign):
        lab[s:e] = CODE[name]
    return lab


def plan_thirds(n: int) -> np.ndarray:
    """按 60/20/20 连续切三段，两条边界各留 GUARD 帧空档。"""
    lab = np.full(n, -1, dtype=np.int8)
    b1, b2 = round(0.6 * n), round(0.8 * n)
    h = GUARD // 2
    lab[: max(0, b1 - h)] = CODE["train"]
    lab[min(n, b1 + h) : max(0, b2 - h)] = CODE["val"]
    lab[min(n, b2 + h) :] = CODE["predict"]
    return lab


def fill_gaps(lab: np.ndarray) -> np.ndarray:
    """把同归属之间的空档补回该归属，尾部空档并入最后一个归属（全为空档则不动）。"""
    out, n = lab.copy(), len(lab)
    i = 0
    while i < n:
        if out[i] != -1:
            i += 1
            continue
        j = i
        while j < n and out[j] == -1:
            j += 1
        left = out[i - 1] if i > 0 else -1
        right = out[j] if j < n else -1
        if left != -1 and left == right:
            out[i:j] = left
        i = j
    if n and out[-1] == -1:
        k = n - 1
        while k >= 0 and out[k] == -1:
            k -= 1
        if k >= 0:
            out[k + 1 :] = out[k]
    return out


def plan_part(n: int, layout: str) -> np.ndarray:
    """一个 Part 的逐帧归属；帧数过少则整体进 train。"""
    if n < MIN_PART:
        return np.zeros(n, dtype=np.int8)
    lab = plan_cycle(n) if layout == "cycle" else plan_thirds(n)
    return fill_gaps(lab)


def runs_of(lab: np.ndarray) -> list[dict]:
    """把逐帧归属压成连续 run 列表。"""
    out, i, n = [], 0, len(lab)
    while i < n:
        if lab[i] == -1:  # guard 空档，跳过
            i += 1
            continue
        j = i
        while j < n and lab[j] == lab[i]:
            j += 1
        out.append({"start": i, "end": j, "split": NAME[int(lab[i])]})
        i = j
    return out


def leakage_stats(pool: dict[str, dict[str, list[int]]], parts: dict[str, list[str]]) -> list[dict]:
    """每个 Part 内统计跨 split 的最近距离。

    `pos_gap` 是按帧序号（Part 内排序位置）算的间隔，代表"时间上隔了多少帧"，是真正的泄漏指标；
    `id_gap` 是文件编号差，Part06 这类稀疏序列（编号不连续）上会明显偏大，仅作参考。
    """
    out = []
    for part, by_split in sorted(pool.items()):
        order = {int(f): i for i, f in enumerate(sorted(parts[part], key=int))}
        pos = {s: sorted(order[f] for f in v) for s, v in by_split.items() if v}
        ids = {s: sorted(v) for s, v in by_split.items() if v}
        names, pg, ig = sorted(pos), None, None
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                for x in pos[names[i]]:
                    d = min(abs(x - y) for y in pos[names[j]])
                    pg = d if pg is None else min(pg, d)
                for x in ids[names[i]]:
                    d = min(abs(x - y) for y in ids[names[j]])
                    ig = d if ig is None else min(ig, d)
        out.append({"part": part, "splits": {s: len(v) for s, v in ids.items()}, "pos_gap": pg, "id_gap": ig})
    return out


def build(parts: dict[str, list[str]], layout: str):
    """产出逐 Part 的 run 表与 {part: {split: 帧号}} 池。"""
    runs, pools = [], {p: {} for p in parts}
    for part, stems in parts.items():
        lab = plan_part(len(stems), layout)
        for r in runs_of(lab):
            ids = [int(f) for f in stems[r["start"] : r["end"]]]
            pools[part].setdefault(r["split"], []).extend(ids)
            runs.append({"part": part, "split": r["split"], "n": len(ids), "id_range": [ids[0], ids[-1]]})
    return runs, pools


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets/TP-Dataset")
    ap.add_argument("--out-dir", default="Index/seg")
    ap.add_argument("--layout", choices=["cycle", "thirds"], default="cycle")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    root = Path(args.root)
    parts = collect(root)
    total = sum(len(v) for v in parts.values())
    runs, pools = build(parts, args.layout)

    counts = {s: sum(len(pools[p].get(s, [])) for p in pools) for s in ("train", "val", "predict")}
    used = sum(counts.values())
    print(f"布局 {args.layout} | 总帧 {total}，使用 {used}（{used / total:.1%}），丢弃 {total - used}")
    print("划分规模:", counts, {k: f"{v / used:.1%}" for k, v in counts.items()})
    print(f"{'part':8s}{'split':9s}{'n':>5s}{'id_range':>16s}")
    for r in runs:
        print(f"{r['part']:8s}{r['split']:9s}{r['n']:5d}{str(r['id_range']):>16s}")

    gaps = leakage_stats(pools, parts)
    print("\n跨 split 最近距离（pos=帧序号间隔，id=文件编号差）：")
    for g in gaps:
        print(f"  {g['part']:8s} {g['splits']}  pos_gap={g['pos_gap']}  id_gap={g['id_gap']}")

    if args.dry_run:
        return

    out = root / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "predict"):
        lines = [f"{part}/{fid:04d}" for part in sorted(pools) for fid in sorted(pools[part].get(split, []))]
        (out / f"{split}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"写入 {out / f'{split}.txt'} ({len(lines)})")
    (out / "split_meta.json").write_text(json.dumps({
        "layout": args.layout,
        "params": {"block": BLOCK, "guard": GUARD, "min_block": MIN_BLOCK, "min_part": MIN_PART, "cycle": CYCLE},
        "counts": counts, "frames_total": total, "frames_used": used,
        "runs": runs, "leakage": gaps,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()