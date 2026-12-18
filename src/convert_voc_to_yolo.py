"""Convert NEU-DET Pascal VOC XML annotations to YOLO-format labels.

Expected input layout (any nesting works, files are found recursively):
    <src>/**/*.jpg   images
    <src>/**/*.xml   one VOC annotation per image, same stem as the image

Output layout:
    <dst>/images/<stem>.jpg
    <dst>/labels/<stem>.txt    lines: "class_id cx cy w h" (normalised 0-1)
"""
import argparse
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASS_NAMES, IMAGE_EXTS  # noqa: E402

# Some NEU-DET copies spell class names differently.
ALIASES = {
    "pitted surface": "pitted_surface",
    "rolled-in scale": "rolled-in_scale",
    "rolled_in_scale": "rolled-in_scale",
}


def voc_to_yolo_lines(xml_path: Path) -> list[str]:
    root = ET.parse(xml_path).getroot()
    w = float(root.findtext("size/width"))
    h = float(root.findtext("size/height"))
    lines = []
    for obj in root.findall("object"):
        name = obj.findtext("name").strip()
        name = ALIASES.get(name, name)
        if name not in CLASS_NAMES:
            raise ValueError(f"{xml_path}: unknown class '{name}'")
        bb = obj.find("bndbox")
        x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        # Clip to the image and skip degenerate boxes.
        x1, x2 = max(0.0, min(x1, x2)), min(w, max(x1, x2))
        y1, y2 = max(0.0, min(y1, y2)), min(h, max(y1, y2))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        lines.append(f"{CLASS_NAMES.index(name)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--dst", required=True, type=Path)
    args = ap.parse_args()

    images = {p.stem: p for p in args.src.rglob("*") if p.suffix.lower() in IMAGE_EXTS}
    xmls = {p.stem: p for p in args.src.rglob("*.xml")}
    (args.dst / "images").mkdir(parents=True, exist_ok=True)
    (args.dst / "labels").mkdir(parents=True, exist_ok=True)

    n_img = n_box = 0
    missing = sorted(set(images) - set(xmls))
    for stem, img in sorted(images.items()):
        if stem not in xmls:
            continue
        lines = voc_to_yolo_lines(xmls[stem])
        shutil.copy2(img, args.dst / "images" / img.name)
        (args.dst / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        n_img += 1
        n_box += len(lines)
    print(f"Converted {n_img} images, {n_box} boxes -> {args.dst}")
    if missing:
        print(f"Skipped {len(missing)} images with no annotation, e.g. {missing[:3]}")


if __name__ == "__main__":
    main()
