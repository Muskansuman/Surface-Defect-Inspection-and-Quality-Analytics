"""Split converted YOLO data into train/val/test, stratified by defect class.

Reads <src>/images and <src>/labels (from convert_voc_to_yolo.py), copies files to
<src>/{train,val,test}/{images,labels}, and writes <src>/data.yaml for Ultralytics.
The class of an image is taken from its NEU-DET file name (one class per image).
"""
import argparse
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASS_NAMES, IMAGE_EXTS, class_from_filename  # noqa: E402


def stratified_split(names, val, test, seed):
    by_class = defaultdict(list)
    for n in sorted(names):
        by_class[class_from_filename(n)].append(n)
    rng = random.Random(seed)
    out = {"train": [], "val": [], "test": []}
    for cls in sorted(by_class):
        items = by_class[cls]
        rng.shuffle(items)
        n_test = round(len(items) * test)
        n_val = round(len(items) * val)
        out["test"] += items[:n_test]
        out["val"] += items[n_test:n_test + n_val]
        out["train"] += items[n_test + n_val:]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    args = ap.parse_args()

    images = [p.name for p in (args.src / "images").iterdir() if p.suffix.lower() in IMAGE_EXTS]
    splits = stratified_split(images, args.val, args.test, args.seed)
    for split, names in splits.items():
        img_dir, lbl_dir = args.src / split / "images", args.src / split / "labels"
        if img_dir.exists():
            shutil.rmtree(img_dir)
        if lbl_dir.exists():
            shutil.rmtree(lbl_dir)
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)
        for n in names:
            stem = n.rsplit(".", 1)[0]
            shutil.copy2(args.src / "images" / n, img_dir / n)
            shutil.copy2(args.src / "labels" / f"{stem}.txt", lbl_dir / f"{stem}.txt")
        (args.src / f"{split}.txt").write_text("\n".join(sorted(names)) + "\n")
        print(f"{split}: {len(names)} images")

    yaml = [f"path: {args.src.resolve()}", "train: train/images", "val: val/images",
            "test: test/images", "names:"]
    yaml += [f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES)]
    (args.src / "data.yaml").write_text("\n".join(yaml) + "\n")
    print(f"Wrote {args.src / 'data.yaml'}")


if __name__ == "__main__":
    main()
