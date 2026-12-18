"""Evaluate trained weights on the held-out test split.

Writes outputs/eval_metrics.json with overall mAP, precision, recall and per-class AP@0.5.
"""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="data/yolo/data.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=None, help="default: the size the model was trained at")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="outputs/eval_metrics.json")
    args = ap.parse_args()

    model = YOLO(args.weights)
    imgsz = args.imgsz or model.ckpt.get("train_args", {}).get("imgsz", 640)
    m = model.val(data=args.data, split=args.split, imgsz=imgsz, device=args.device,
                  project=str(Path("runs").resolve()), name=f"eval_{args.split}", exist_ok=True)

    names = m.names
    per_class = {names[int(c)]: float(ap50) for c, ap50 in zip(m.box.ap_class_index, m.box.ap50)}
    result = {
        "split": args.split,
        "weights": str(args.weights),
        "imgsz": imgsz,
        "map50": float(m.box.map50),
        "map50_95": float(m.box.map),
        "precision": float(m.box.mp),
        "recall": float(m.box.mr),
        "per_class_ap50": per_class,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))

    print(f"\nTest split results ({args.split})")
    print("| Metric | Value |\n|---|---|")
    for k in ("map50", "map50_95", "precision", "recall"):
        print(f"| {k} | {result[k]:.3f} |")
    print("\n| Class | AP@0.5 |\n|---|---|")
    for c, v in per_class.items():
        print(f"| {c} | {v:.3f} |")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
