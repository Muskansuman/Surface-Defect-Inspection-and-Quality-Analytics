"""Train a YOLO detector on the converted NEU-DET data.

Weights end up in <project>/<name>/weights/best.pt (default runs/train/weights/best.pt).
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--data", default="data/yolo/data.yaml")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="e.g. 0 for GPU, cpu for CPU; default: auto")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--project", default="runs")
    ap.add_argument("--name", default="train")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        seed=args.seed,
        deterministic=True,
        project=str(Path(args.project).resolve()),
        name=args.name,
        exist_ok=True,
        # Steel strip images have no "up": vertical flips are a valid augmentation.
        flipud=0.5,
        plots=True,
    )


if __name__ == "__main__":
    main()
