# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Shared CLI helper: turn a YAML config into argparse flags automatically.

Every key in the config YAML becomes a flag (`epochs` -> `--epochs`, `nwd_ratio` -> `--nwd-ratio`,
booleans become `--slide/--no-slide`). `--opt key=value` stays available as an escape hatch for
keys that are not in the config file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

__all__ = ("parse_with_cfg", "load_cfg")


def load_cfg(path: str | Path) -> dict:
    """Read a YAML config file into a dict."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def _bool(text: str) -> bool:
    """Parse true/false/1/0/yes/no (case-insensitive)."""
    if isinstance(text, bool):
        return text
    t = str(text).strip().lower()
    if t in {"1", "true", "yes", "y", "on"}:
        return True
    if t in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"无法解析为布尔值：{text}")


def _flag(key: str) -> str:
    return "--" + key.replace("_", "-")


def parse_with_cfg(default_cfg: str | Path, description: str = "", argv: list[str] | None = None):
    """Parse CLI args against a YAML config; returns (merged_cfg, namespace).

    Precedence: YAML defaults < dedicated `--flag` values < `--opt key=value`.
    """
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--cfg", default=str(default_cfg))
    known, _ = pre.parse_known_args(argv)
    cfg = load_cfg(known.cfg)

    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cfg", default=str(default_cfg), help="配置文件路径")
    p.add_argument("--opt", action="append", default=[], metavar="KEY=VALUE", help="覆盖任意配置项，可重复")
    p.add_argument("--print-cfg", action="store_true", help="打印合并后的配置后退出")

    for key, val in cfg.items():
        flag = _flag(key)
        if isinstance(val, bool):
            # --slide / --slide true / --slide false / --no-slide 都支持
            p.add_argument(flag, nargs="?", const=True, type=_bool,
                           default=argparse.SUPPRESS, dest=key, metavar="BOOL")
            p.add_argument("--no" + flag[1:], action="store_false", default=argparse.SUPPRESS, dest=key,
                           help=argparse.SUPPRESS)
        elif isinstance(val, int):
            p.add_argument(flag, type=int, default=argparse.SUPPRESS, dest=key)
        elif isinstance(val, float):
            p.add_argument(flag, type=float, default=argparse.SUPPRESS, dest=key)
        else:
            # 字符串 / null：按 YAML 解析，这样 --conf 0.5 或 --conf null 都能用
            p.add_argument(flag, type=str, default=argparse.SUPPRESS, dest=key)

    ns = p.parse_args(argv)

    merged = dict(cfg)
    for key, val in cfg.items():
        if not hasattr(ns, key):
            continue
        new = getattr(ns, key)
        if not isinstance(new, bool) and isinstance(val, str):
            try:
                new = yaml.safe_load(new)
            except Exception:
                pass
        merged[key] = new

    for item in ns.opt:
        if "=" not in item:
            raise SystemExit(f"--opt 需要 key=value 形式，收到：{item}")
        k, v = item.split("=", 1)
        merged[k.strip()] = yaml.safe_load(v)

    return merged, ns
