"""Quality metrics from an inspection run: defect rate, first-pass yield, defects per class, Pareto.

Input: detections.csv from inspect_batch.py. One row per detection, plus one row with an
empty class_name for every image that had no detection at all, so every inspected part
appears at least once. Optional column gt_defective (1/0) enables the inspection
confusion matrix (escapes and false rejects).

A part FAILS if it has at least one detection with confidence >= the threshold.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {"image", "class_name", "confidence"}


def load_detections(path) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=True)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"detections file is missing columns: {sorted(missing)}")
    return df


def _kept(df: pd.DataFrame, conf: float) -> pd.DataFrame:
    """Detections at or above the threshold (rows with no class are placeholders)."""
    has_cls = df["class_name"].notna() & (df["class_name"].astype(str) != "")
    return df[has_cls & (df["confidence"] >= conf)]


def part_status(df: pd.DataFrame, conf: float = 0.25) -> pd.DataFrame:
    """One row per inspected image: n_defects at threshold and pass/fail status."""
    parts = pd.DataFrame({"image": pd.unique(df["image"])})
    counts = _kept(df, conf).groupby("image").size()
    parts["n_defects"] = parts["image"].map(counts).fillna(0).astype(int)
    parts["status"] = parts["n_defects"].map(lambda n: "fail" if n > 0 else "pass")
    if "gt_defective" in df.columns:
        gt = df.groupby("image")["gt_defective"].first()
        parts["gt_defective"] = parts["image"].map(gt).astype(int)
    return parts


def defect_rate(parts: pd.DataFrame) -> float:
    if len(parts) == 0:
        return float("nan")
    return float((parts["status"] == "fail").sum() / len(parts))


def first_pass_yield(parts: pd.DataFrame) -> float:
    if len(parts) == 0:
        return float("nan")
    return float((parts["status"] == "pass").sum() / len(parts))


def defects_per_class(df: pd.DataFrame, conf: float = 0.25) -> pd.Series:
    """Count of detections per class at the threshold, highest first, ties by class name."""
    counts = _kept(df, conf)["class_name"].value_counts()
    if counts.empty:
        return pd.Series(dtype=int, name="count")
    out = counts.rename_axis("class_name").reset_index(name="count")
    out = out.sort_values(["count", "class_name"], ascending=[False, True])
    return out.set_index("class_name")["count"]


def pareto_table(counts: pd.Series) -> pd.DataFrame:
    """Classes sorted by count with percent and cumulative percent."""
    cols = ["class_name", "count", "percent", "cumulative_percent"]
    if len(counts) == 0 or counts.sum() == 0:
        return pd.DataFrame(columns=cols)
    t = counts.rename_axis("class_name").reset_index(name="count")
    t = t.sort_values(["count", "class_name"], ascending=[False, True]).reset_index(drop=True)
    total = t["count"].sum()
    t["percent"] = 100 * t["count"] / total
    t["cumulative_percent"] = t["percent"].cumsum()
    return t[cols]


def inspection_confusion(parts: pd.DataFrame) -> dict | None:
    """Compare pass/fail with ground truth, if known. Escapes are missed defective parts."""
    if "gt_defective" not in parts.columns:
        return None
    fail = parts["status"] == "fail"
    gt = parts["gt_defective"] == 1
    tp, fn = int((fail & gt).sum()), int((~fail & gt).sum())
    fp, tn = int((fail & ~gt).sum()), int((~fail & ~gt).sum())
    return {
        "defective_caught": tp,
        "defective_escaped": fn,
        "good_falsely_rejected": fp,
        "good_passed": tn,
        "escape_rate": fn / (tp + fn) if tp + fn else float("nan"),
        "false_reject_rate": fp / (fp + tn) if fp + tn else float("nan"),
        "accuracy": (tp + tn) / len(parts) if len(parts) else float("nan"),
    }


def summarize(df: pd.DataFrame, conf: float = 0.25) -> dict:
    parts = part_status(df, conf)
    counts = defects_per_class(df, conf)
    pareto = pareto_table(counts)
    top = None
    if len(pareto):
        top_count = pareto["count"].iloc[0]
        top = sorted(pareto.loc[pareto["count"] == top_count, "class_name"].tolist())
    s = {
        "conf_threshold": conf,
        "parts_inspected": int(len(parts)),
        "parts_failed": int((parts["status"] == "fail").sum()),
        "parts_passed": int((parts["status"] == "pass").sum()),
        "defect_rate": defect_rate(parts),
        "first_pass_yield": first_pass_yield(parts),
        "total_defects": int(counts.sum()) if len(counts) else 0,
        "defects_per_class": {k: int(v) for k, v in counts.items()},
        "top_defect_classes": top,
    }
    conf_m = inspection_confusion(parts)
    if conf_m is not None:
        s["inspection_vs_ground_truth"] = conf_m
    return s


def plot_pareto(pareto: pd.DataFrame, path, title="Pareto of defect types"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = range(len(pareto))
    ax.bar(x, pareto["count"], color="#4C72B0")
    ax.set_xticks(list(x))
    ax.set_xticklabels(pareto["class_name"], rotation=20, ha="right")
    ax.set_ylabel("Defect count")
    ax.set_title(title)
    ax2 = ax.twinx()
    ax2.plot(list(x), pareto["cumulative_percent"], color="#DD8452", marker="o")
    ax2.axhline(80, color="grey", linestyle="--", linewidth=1)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Cumulative %")
    for side in ("top",):
        ax.spines[side].set_visible(False)
        ax2.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detections", default="outputs/detections.csv")
    ap.add_argument("--conf", type=float, default=0.25, help="pass/fail confidence threshold")
    ap.add_argument("--out-dir", default="outputs")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = load_detections(args.detections)
    summary = summarize(df, args.conf)
    parts = part_status(df, args.conf)
    pareto = pareto_table(defects_per_class(df, args.conf))

    parts.to_csv(out / "parts.csv", index=False)
    pareto.to_csv(out / "pareto.csv", index=False)
    (out / "quality_summary.json").write_text(json.dumps(summary, indent=2))
    if len(pareto):
        plot_pareto(pareto, out / "pareto.png")

    print(json.dumps(summary, indent=2))
    print("\nPareto:\n" + pareto.to_string(index=False, float_format=lambda v: f"{v:.1f}"))


if __name__ == "__main__":
    main()
