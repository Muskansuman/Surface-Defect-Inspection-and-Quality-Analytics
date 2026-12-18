"""Make defect-free images by cropping regions with no labelled defect.

Every NEU-DET image contains a defect, so a batch of NEU-DET images alone always gives a
100% defect rate. To get realistic pass/fail behaviour, this script finds the largest
square region in each image that does not overlap any labelled box (with a margin),
crops it, and resizes it to the original image size.

Caveat: NEU-DET labels are not exhaustive, so a "clean" crop can still contain faint
unlabelled defect texture. Crops are resized up, which changes the texture scale.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import IMAGE_EXTS  # noqa: E402


def box_mask(label_path: Path, w: int, h: int, margin: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    if label_path.exists():
        for line in label_path.read_text().split("\n"):
            if not line.strip():
                continue
            _, cx, cy, bw, bh = map(float, line.split())
            x1 = int((cx - bw / 2) * w) - margin
            y1 = int((cy - bh / 2) * h) - margin
            x2 = int((cx + bw / 2) * w) + margin
            y2 = int((cy + bh / 2) * h) + margin
            mask[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = 1
    return mask


def largest_free_square(mask: np.ndarray):
    """Largest all-zero square in a binary mask (dynamic programming). Returns x, y, size."""
    h, w = mask.shape
    dp = np.zeros((h + 1, w + 1), dtype=np.int32)
    best, bx, by = 0, 0, 0
    for y in range(h):
        row = mask[y]
        for x in range(w):
            if row[x] == 0:
                v = 1 + min(dp[y, x + 1], dp[y + 1, x], dp[y, x])
                dp[y + 1, x + 1] = v
                if v > best:
                    best, bx, by = v, x - v + 1, y - v + 1
    return bx, by, best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--dst", required=True, type=Path)
    ap.add_argument("--min-size", type=int, default=64, help="smallest crop side in pixels")
    ap.add_argument("--margin", type=int, default=4, help="pixels kept clear around each box")
    args = ap.parse_args()

    args.dst.mkdir(parents=True, exist_ok=True)
    made = skipped = 0
    for img_path in sorted(p for p in args.images.iterdir() if p.suffix.lower() in IMAGE_EXTS):
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        mask = box_mask(args.labels / f"{img_path.stem}.txt", w, h, args.margin)
        x, y, s = largest_free_square(mask)
        if s < args.min_size:
            skipped += 1
            continue
        crop = cv2.resize(img[y:y + s, x:x + s], (w, h), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(args.dst / f"clean_{img_path.stem}.jpg"), crop)
        made += 1
    print(f"Made {made} clean crops (min side {args.min_size}px), skipped {skipped} -> {args.dst}")


if __name__ == "__main__":
    main()
