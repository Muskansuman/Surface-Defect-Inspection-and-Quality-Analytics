"""Streamlit dashboard: batch quality analytics and single-image inspection.

Run from the project root:  streamlit run app/dashboard.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quality_metrics import (  # noqa: E402
    defects_per_class,
    load_detections,
    pareto_table,
    part_status,
    summarize,
)

st.set_page_config(page_title="Surface Defect Inspection", layout="wide")
st.title("Surface defect inspection and quality analytics")
st.caption("YOLO detector trained on the public NEU-DET steel surface dataset. Not factory data.")

with st.sidebar:
    st.header("Settings")
    weights = st.text_input("Model weights", str(ROOT / "runs/train/weights/best.pt"))
    detections_path = st.text_input("Detections CSV", str(ROOT / "outputs/detections.csv"))
    conf = st.slider("Pass/fail confidence threshold", 0.05, 0.95, 0.25, 0.05,
                     help="A part fails if any detection has confidence at or above this value.")


@st.cache_resource
def load_model(path):
    from ultralytics import YOLO
    return YOLO(path)


@st.cache_data
def read_detections(path, mtime):
    return load_detections(path)


tab_batch, tab_single, tab_model = st.tabs(["Batch quality", "Inspect an image", "Model metrics"])

with tab_batch:
    p = Path(detections_path)
    if not p.exists():
        st.info("No detections file yet. Run src/inspect_batch.py first.")
    else:
        df = read_detections(str(p), p.stat().st_mtime)
        s = summarize(df, conf)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Parts inspected", s["parts_inspected"])
        c2.metric("Defect rate", f"{s['defect_rate']:.1%}")
        c3.metric("First-pass yield", f"{s['first_pass_yield']:.1%}")
        c4.metric("Top defect class", ", ".join(s["top_defect_classes"] or ["none"]))

        if "inspection_vs_ground_truth" in s:
            g = s["inspection_vs_ground_truth"]
            d1, d2, d3 = st.columns(3)
            d1.metric("Escape rate (defective parts passed)", f"{g['escape_rate']:.1%}")
            d2.metric("False reject rate (good parts failed)", f"{g['false_reject_rate']:.1%}")
            d3.metric("Pass/fail accuracy", f"{g['accuracy']:.1%}")

        pareto = pareto_table(defects_per_class(df, conf))
        left, right = st.columns([3, 2])
        with left:
            st.subheader("Pareto of defect types")
            if len(pareto):
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(figsize=(7, 4))
                ax.bar(pareto["class_name"], pareto["count"], color="#4C72B0")
                ax.tick_params(axis="x", rotation=20)
                ax.set_ylabel("Defect count")
                ax2 = ax.twinx()
                ax2.plot(pareto["class_name"], pareto["cumulative_percent"], color="#DD8452", marker="o")
                ax2.axhline(80, color="grey", linestyle="--", linewidth=1)
                ax2.set_ylim(0, 105)
                ax2.set_ylabel("Cumulative %")
                fig.tight_layout()
                st.pyplot(fig)
            else:
                st.write("No defects at this threshold.")
        with right:
            st.subheader("Defects per class")
            st.dataframe(pareto.round(1), hide_index=True, width="stretch")

        st.subheader("Parts")
        status_filter = st.multiselect("Show", ["fail", "pass"], default=["fail", "pass"])
        parts = part_status(df, conf)
        st.dataframe(parts[parts["status"].isin(status_filter)], hide_index=True, width="stretch")

with tab_single:
    up = st.file_uploader("Upload a part image", type=["jpg", "jpeg", "png", "bmp"])
    if up is not None:
        if not Path(weights).exists():
            st.error(f"Weights not found: {weights}")
        else:
            import cv2
            import numpy as np
            img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
            model = load_model(weights)
            imgsz = model.ckpt.get("train_args", {}).get("imgsz", 640)
            r = model.predict(img, conf=conf, imgsz=imgsz, verbose=False)[0]
            n = len(r.boxes)
            if n:
                st.error(f"FAIL: {n} defect(s) at confidence >= {conf:.2f}")
            else:
                st.success(f"PASS: no defect at confidence >= {conf:.2f}")
            st.image(r.plot()[:, :, ::-1], caption=up.name, width=400)
            if n:
                st.dataframe(pd.DataFrame({
                    "class": [r.names[int(c)] for c in r.boxes.cls],
                    "confidence": [round(float(c), 3) for c in r.boxes.conf],
                }), hide_index=True)

with tab_model:
    ev = ROOT / "outputs/eval_metrics.json"
    if ev.exists():
        m = json.loads(ev.read_text())
        st.write(f"Held-out {m['split']} split, image size {m['imgsz']}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("mAP@0.5", f"{m['map50']:.3f}")
        c2.metric("mAP@0.5:0.95", f"{m['map50_95']:.3f}")
        c3.metric("Precision", f"{m['precision']:.3f}")
        c4.metric("Recall", f"{m['recall']:.3f}")
        st.dataframe(pd.DataFrame({"class": list(m["per_class_ap50"]),
                                   "AP@0.5": [round(v, 3) for v in m["per_class_ap50"].values()]}),
                     hide_index=True)
    else:
        st.info("No evaluation yet. Run src/evaluate.py first.")
