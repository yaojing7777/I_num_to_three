# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Cascade inference: defect detection + blind-path segmentation + parking rule.

    python infer.py --det runs/det/p6_nwd/weights/best.pt --seg runs/seg/best.pth \
                    --source demo.jpg --background bg.jpg
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

DAMAGE_NAMES = ["Pothole", "Abscission", "Crack", "Undulation"]
VEHICLE_CLASSES = [1, 2, 3, 5, 7]  # COCO: bicycle, car, motorcycle, bus, truck


def load_segformer(ckpt: str, arch: str = "nvidia/mit-b1", device: str = "cuda"):
    """Rebuild SegFormer and load the state dict."""
    from transformers import SegformerForSemanticSegmentation

    m = SegformerForSemanticSegmentation.from_pretrained(arch, num_labels=2, ignore_mismatched_sizes=True)
    m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return m.to(device).eval()


@torch.no_grad()
def blind_mask(model, img_bgr, size: int = 512, thr: float = 0.5):
    """Binary blind-path mask at the original image size (uint8)."""
    import cv2

    h, w = img_bgr.shape[:2]
    x = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), (size, size)).astype(np.float32) / 255.0
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    t = torch.from_numpy(x.transpose(2, 0, 1)[None].copy()).to(next(model.parameters()).device)
    with torch.autocast("cuda", enabled=t.device.type == "cuda"):
        logits = model(pixel_values=t).logits
    p = logits.softmax(1)[0, 1].float().cpu().numpy()
    return (cv2.resize(p, (w, h)) > thr).astype(np.uint8)


def occlusion_ratio(box, mask_cur, mask_back):
    """1 - visible/background blind pixels inside the box; None when the background is empty."""
    x1, y1, x2, y2 = [int(v) for v in box]
    cur = int(mask_cur[y1:y2, x1:x2].sum())
    back = int(mask_back[y1:y2, x1:x2].sum())
    return (None, cur, back) if back == 0 else (1.0 - cur / back, cur, back)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True)
    ap.add_argument("--seg", required=True)
    ap.add_argument("--veh", default="yolo11s.pt")
    ap.add_argument("--no-veh", action="store_true")
    ap.add_argument("--source", default="demo.jpg")
    ap.add_argument("--background", default=None, help="fixed-camera empty background image")
    ap.add_argument("--thr", type=float, default=0.55)
    ap.add_argument("--dwell", type=float, default=20.0)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default="runs/infer")
    args = ap.parse_args()

    import cv2
    from ultralytics import YOLO

    device = "cuda" if torch.cuda.is_available() else "cpu"
    det, veh = YOLO(args.det), (None if args.no_veh else YOLO(args.veh))
    seg = load_segformer(args.seg, device=device)

    back_mask = None
    if args.background:
        back_mask = blind_mask(seg, cv2.imread(args.background))
        print(f"背景盲道像素 {int(back_mask.sum())}")

    src = Path(args.source)
    if src.is_dir():
        frames = [(p.name, cv2.imread(str(p))) for p in sorted(src.glob("*.jpg"))]
    elif src.suffix.lower() in {".mp4", ".avi", ".mov"}:
        cap, fps, i, frames = cv2.VideoCapture(str(src)), cv2.VideoCapture(str(src)).get(cv2.CAP_PROP_FPS) or 25, 0, []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append((i / fps, f)); i += 1
        cap.release()
    else:
        frames = [(src.name, cv2.imread(str(src)))]

    out, tracks = [], defaultdict(lambda: {"first": None, "last": None, "hit": 0})
    for ts, img in frames:
        if img is None:
            continue
        r = det.predict(img, conf=args.conf, verbose=False)[0]
        defects = [{"cls": DAMAGE_NAMES[int(c)] if int(c) < 4 else str(int(c)),
                    "box": [round(v, 1) for v in b.tolist()], "conf": round(float(s), 3)}
                   for b, s, c in zip(r.boxes.xyxy, r.boxes.conf, r.boxes.cls)]
        mask = blind_mask(seg, img)
        parking = []

        if veh is not None and back_mask is not None and isinstance(ts, float):
            v = veh.track(img, persist=True, tracker="botsort.yaml", conf=args.conf,
                          classes=VEHICLE_CLASSES, verbose=False)[0]
            if v.boxes.id is not None:
                for box, tid in zip(v.boxes.xyxy, v.boxes.id):
                    tid = int(tid)
                    if mask[int(box[1]):int(box[3]), int(box[0]):int(box[2])].sum() == 0:
                        continue
                    ratio, _, _ = occlusion_ratio(box.tolist(), mask, back_mask)
                    if ratio is None:
                        continue
                    t = tracks[tid]
                    t["first"] = ts if t["first"] is None else t["first"]
                    t["last"] = ts
                    t["hit"] += ratio >= args.thr
                    if t["hit"] >= 3 and t["last"] - t["first"] >= args.dwell:
                        parking.append({"track": tid, "ratio": round(ratio, 3),
                                        "dwell": round(t["last"] - t["first"], 1)})
        out.append({"frame": str(ts), "defects": defects, "parking": parking})

    Path(args.out).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(Path(args.out) / "result.json", "w"), ensure_ascii=False, indent=1)
    print(f"处理 {len(out)} 帧 | 缺陷 {sum(len(r['defects']) for r in out)} 个 | "
          f"违停轨迹 {len({p['track'] for r in out for p in r['parking']})} 条")


if __name__ == "__main__":
    main()
