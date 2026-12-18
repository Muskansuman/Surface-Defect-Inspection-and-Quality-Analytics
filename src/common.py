"""Shared constants for the surface defect inspection project."""

# Fixed class order. The index in this list is the YOLO class id.
CLASS_NAMES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def class_from_filename(name: str) -> str:
    """NEU-DET file names look like 'pitted_surface_12.jpg'. Return the class part."""
    stem = name.rsplit(".", 1)[0]
    return stem.rsplit("_", 1)[0]
