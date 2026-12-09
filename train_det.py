# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Sidewalk defect detection training.

All training settings live in `ultralytics/cfg/sidewalk/det.yaml`; anything can be
overridden from the command line with repeatable `--opt key=value`.

    python train_det.py                                   # 用默认配置
    python train_det.py --opt model=yolo11s-sw-full.yaml --opt slide=true --opt nwd=true
    python train_det.py --opt name=smoke --opt epochs=1 --opt batch=4 --opt imgsz=320
    python train_det.py --data-path /root/autodl-tmp/datasets/mrdd
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
PKG = ROOT / "ultralytics"
CFG_DIR = PKG / "cfg" / "models" / "11"
DEFAULT_CFG = PKG / "cfg" / "sidewalk" / "det.yaml"

# 这些键由本脚本自己消费，不透传给 model.train()
CUSTOM_KEYS = {"model", "pretrained", "data", "data_path", "slide", "nwd", "nwd_ratio", "class_weights"}


def check_keys(cfg: dict) -> None:
    """Reject unknown keys so a typo does not silently fall back to the default."""
    from ultralytics.cfg import DEFAULT_CFG_DICT

    unknown = sorted(set(cfg) - CUSTOM_KEYS - set(DEFAULT_CFG_DICT))
    if unknown:
        raise SystemExit(f"未知配置项 {unknown}\n可用：{sorted(set(DEFAULT_CFG_DICT) | CUSTOM_KEYS)}")


def resolve_data(path: Path, data_path: str | None) -> str:
    """Resolve the dataset YAML; `data_path` overrides its `path` entry."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    base = Path(data_path).resolve() if data_path else Path(cfg["path"])
    if not base.is_absolute():
        base = (Path(path).parent / base).resolve()
    cfg["path"] = str(base)
    tmp = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8")
    yaml.safe_dump(cfg, tmp, allow_unicode=True, sort_keys=False)
    tmp.close()
    return tmp.name


def class_weights(data_yaml: str, nc: int):
    """Inverse-frequency class weights computed from the training labels."""
    import torch

    cfg = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    counts = torch.zeros(nc)
    for lab in (Path(cfg["path"]) / "labels" / "train").glob("*.txt"):
        for line in lab.read_text(encoding="utf-8").splitlines():
            s = line.split()
            if len(s) == 5:
                counts[int(s[0])] += 1
    counts = counts.clamp(min=1.0)
    w = counts.sum() / (counts * nc)
    print(f"[class_weights] counts={counts.tolist()} -> {[round(v, 3) for v in w.tolist()]}")
    return w


def main() -> None:
    """Build the model, attach the sidewalk losses and train."""
    from ultralytics.utils.sidewalk_cli import parse_with_cfg

    cfg, ns = parse_with_cfg(DEFAULT_CFG, __doc__)
    check_keys(cfg)
    if ns.print_cfg:
        print(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
        return

    from ultralytics import YOLO
    from ultralytics.utils.sidewalk_loss import enable_sidewalk_loss

    model_arg = str(cfg["model"])
    src = str(CFG_DIR / model_arg) if model_arg.endswith(".yaml") and not Path(model_arg).exists() else model_arg

    model = YOLO(src)
    print(f"[model] {src} | 参数 {sum(p.numel() for p in model.model.parameters()):,}")

    pre = cfg.get("pretrained")
    if pre and not Path(pre).exists():
        print(f"[init] 本地没有 {pre}，尝试自动下载…")
        try:
            YOLO(pre)                       # 触发 Ultralytics 的权重下载
        except Exception as e:
            print(f"[warn] 下载失败：{e}")
    if pre and Path(pre).exists():
        model.load(pre)
        print(f"[init] 加载预训练 {pre}")
    elif pre:
        print(f"[warn] 未加载预训练权重，本次从随机初始化训练 —— 结果会明显偏低，请先下载 {pre}")

    if cfg.get("slide") or cfg.get("nwd"):
        enable_sidewalk_loss(model.model, use_nwd=bool(cfg.get("nwd")),
                             use_slide=bool(cfg.get("slide")), nwd_ratio=float(cfg.get("nwd_ratio", 0.5)))
        print(f"[loss] NWD={cfg.get('nwd')} Slide={cfg.get('slide')}")

    data = resolve_data(Path(cfg["data"]), cfg.get("data_path"))
    if cfg.get("class_weights"):
        nc = len(yaml.safe_load(Path(data).read_text(encoding="utf-8"))["names"])
        model.model.class_weights = class_weights(data, nc)

    from ultralytics.cfg import DEFAULT_CFG_DICT

    train_kwargs = {k: v for k, v in cfg.items() if k in DEFAULT_CFG_DICT and k not in {"model", "data"}}
    train_kwargs["data"] = data
    if not Path(str(train_kwargs.get("project", ""))).is_absolute():
        train_kwargs["project"] = str((ROOT / str(train_kwargs["project"])).resolve())
    model.train(**train_kwargs)

    out = Path(train_kwargs.get("project", "runs/det")) / str(train_kwargs.get("name", "exp"))
    out.mkdir(parents=True, exist_ok=True)
    json.dump({k: v for k, v in cfg.items()}, open(out / "config.json", "w"), indent=1, ensure_ascii=False, default=str)
    print("配置已保存:", out / "config.json")


if __name__ == "__main__":
    main()
