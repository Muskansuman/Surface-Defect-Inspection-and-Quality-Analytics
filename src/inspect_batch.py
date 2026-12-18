"""Run the detector on a batch of images and write detections.csv.

One row per detection. Images with no detection get one row with an empty class_name,
so every inspected part is counted. Detections are saved down to --conf (default 0.05)
so quality_metrics.py and the dashboard can apply a stricter pass/fail threshold later.

--images        folders of parts known to be defective (for example the NEU-DET test split)
--clean-images  folders of parts known to be defect-free (optional, from make_clean_crops.py)
The gt_defective column records which group each image came from.
"""
import argparse
import csv
import sys
from pathlib import Path

from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import IMAGE_EXTS  # noqa: E402

FIELDS = ["image", "source", "gt_defective", "class_name", "confidence", "x1", "y1", "x2", "y2"]


def list_images(folders):
    for folder in folders or []:
        for p in sorted(Path(folder).iterdir()):
            if p.suffix.lower() in IMAGE_EXTS:
                yield p


def detect(model, path, conf, imgsz):
    """Return a list of (class_name, confidence, x1, y1, x2, y2) for one image."""
    r = model.predict(str(path), conf=conf, imgsz=imgsz, verbose=False)[0]
    out = []
    for b in r.boxes:
        x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
        out.append((r.names[int(b.cls)], float(b.conf), x1, y1, x2, y2))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--clean-images", nargs="*", default=[])
    ap.add_argument("--conf", type=float, default=0.05, help="lowest confidence to record")
    ap.add_argument("--imgsz", type=int, default=None, help="default: the size the model was trained at")
    ap.add_argument("--out", default="outputs/detections.csv")
    args = ap.parse_args()

    model = YOLO(args.weights)
    imgsz = args.imgsz or model.ckpt.get("train_args", {}).get("imgsz", 640)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    n_parts = n_det = 0
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        groups = [(p, "neu_det", 1) for p in list_images(args.images)]
        groups += [(p, "clean_crop", 0) for p in list_images(args.clean_images)]
        for path, source, gt in groups:
            n_parts += 1
            dets = detect(model, path, args.conf, imgsz)
            base = {"image": path.name, "source": source, "gt_defective": gt}
            if not dets:
                w.writerow({**base, "class_name": "", "confidence": ""})
            for cls, c, x1, y1, x2, y2 in dets:
                n_det += 1
                w.writerow({**base, "class_name": cls, "confidence": f"{c:.4f}",
                            "x1": f"{x1:.1f}", "y1": f"{y1:.1f}", "x2": f"{x2:.1f}", "y2": f"{y2:.1f}"})
    print(f"Inspected {n_parts} parts, {n_det} detections at conf>={args.conf} -> {args.out}")


if __name__ == "__main__":
    main()
