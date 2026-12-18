import math
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quality_metrics import (  # noqa: E402
    defect_rate,
    defects_per_class,
    first_pass_yield,
    inspection_confusion,
    pareto_table,
    part_status,
    summarize,
)


def table(rows, gt=None):
    df = pd.DataFrame(rows, columns=["image", "class_name", "confidence"])
    df["class_name"] = df["class_name"].replace("", pd.NA)
    if gt is not None:
        df["gt_defective"] = df["image"].map(gt)
    return df


def test_no_detections_all_pass():
    df = table([("a.jpg", "", None), ("b.jpg", "", None), ("c.jpg", "", None)])
    parts = part_status(df, 0.25)
    assert list(parts["status"]) == ["pass", "pass", "pass"]
    assert defect_rate(parts) == 0.0
    assert first_pass_yield(parts) == 1.0
    assert defects_per_class(df, 0.25).empty
    assert pareto_table(defects_per_class(df, 0.25)).empty
    s = summarize(df, 0.25)
    assert s["total_defects"] == 0 and s["top_defect_classes"] is None


def test_all_failures():
    df = table([("a.jpg", "crazing", 0.9), ("b.jpg", "patches", 0.8), ("b.jpg", "patches", 0.7)])
    parts = part_status(df, 0.25)
    assert (parts["status"] == "fail").all()
    assert defect_rate(parts) == 1.0
    assert first_pass_yield(parts) == 0.0
    assert parts.set_index("image").loc["b.jpg", "n_defects"] == 2


def test_threshold_controls_pass_fail():
    df = table([("a.jpg", "crazing", 0.20), ("b.jpg", "patches", 0.25), ("c.jpg", "", None)])
    parts = part_status(df, 0.25).set_index("image")
    assert parts.loc["a.jpg", "status"] == "pass"   # below threshold
    assert parts.loc["b.jpg", "status"] == "fail"   # threshold is inclusive
    assert parts.loc["c.jpg", "status"] == "pass"
    assert math.isclose(defect_rate(parts.reset_index()), 1 / 3)
    assert math.isclose(defect_rate(parts.reset_index()) + first_pass_yield(parts.reset_index()), 1.0)


def test_tied_class_counts_are_sorted_by_name():
    df = table([
        ("a.jpg", "scratches", 0.9), ("b.jpg", "scratches", 0.9),
        ("c.jpg", "crazing", 0.9), ("d.jpg", "crazing", 0.9),
        ("e.jpg", "inclusion", 0.9),
    ])
    p = pareto_table(defects_per_class(df, 0.25))
    assert list(p["class_name"]) == ["crazing", "scratches", "inclusion"]
    assert list(p["count"]) == [2, 2, 1]
    assert p["cumulative_percent"].iloc[-1] == pytest.approx(100.0)
    assert p["percent"].tolist() == pytest.approx([40.0, 40.0, 20.0])
    assert summarize(df, 0.25)["top_defect_classes"] == ["crazing", "scratches"]


def test_pareto_is_monotonic():
    df = table([("a.jpg", c, 0.9) for c in ["x"] * 5 + ["y"] * 3 + ["z"] * 1])
    p = pareto_table(defects_per_class(df, 0.25))
    assert p["count"].is_monotonic_decreasing
    assert p["cumulative_percent"].is_monotonic_increasing


def test_empty_table():
    df = table([])
    parts = part_status(df, 0.25)
    assert len(parts) == 0
    assert math.isnan(defect_rate(parts)) and math.isnan(first_pass_yield(parts))


def test_confusion_against_ground_truth():
    df = table(
        [("d1.jpg", "crazing", 0.9), ("d2.jpg", "", None), ("g1.jpg", "patches", 0.5), ("g2.jpg", "", None)],
        gt={"d1.jpg": 1, "d2.jpg": 1, "g1.jpg": 0, "g2.jpg": 0},
    )
    c = inspection_confusion(part_status(df, 0.25))
    assert c["defective_caught"] == 1 and c["defective_escaped"] == 1
    assert c["good_falsely_rejected"] == 1 and c["good_passed"] == 1
    assert c["escape_rate"] == 0.5 and c["false_reject_rate"] == 0.5
