"""
Edge AI Object Detection & Counting  |  ExecuTorch + Streamlit
Hackathon PS2: AI for Safer Communities

Runs a pretrained YOLO11n model (exported to ExecuTorch .pte, XNNPACK CPU backend)
on a short video or a set of images, counts objects per frame, and reports
inference time and throughput. Works locally on a Raspberry Pi
(`streamlit run app.py`) or on any machine / Streamlit Community Cloud.
"""
import glob, io, json, os, platform, tempfile, time, urllib.request, zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from executorch.runtime import Runtime

st.set_page_config(page_title="Edge AI Counter", page_icon="🚦", layout="wide")

COCO = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
PRESETS = {
    "Traffic observation (car, motorcycle, bus, truck)": [2, 3, 5, 7],
    "Pedestrian monitoring (person)": [0],
    "Public-space utilisation (person, bicycle, vehicles)": [0, 1, 2, 3, 5, 7],
}
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".webm")


# ---------------------------------------------------------------- helpers
def device_name():
    try:
        with open("/proc/device-tree/model", "rb") as f:
            return f.read().decode(errors="ignore").strip("\x00\n ")
    except Exception:
        return f"{platform.system()} {platform.machine()} (not a Raspberry Pi)"


@st.cache_resource(show_spinner="Loading ExecuTorch model...")
def load_method(model_path: str):
    program = Runtime.get().load_program(model_path)
    return program.load_method("forward")


def run_frame(method, frame, size, conf_thr, iou_thr, keep):
    h, w = frame.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    canvas = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = cv2.resize(frame, (nw, nh))
    x = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)[None]))

    t0 = time.perf_counter()
    out = method.execute([x])[0].numpy()
    infer_ms = (time.perf_counter() - t0) * 1000

    p = out[0]
    if p.shape[0] < p.shape[1]:
        p = p.T
    if p[:, :4].max() <= 1.5:      # normalised boxes -> pixels
        p = p.copy()
        p[:, :4] *= size
    scores = p[:, 4:]
    cls, conf = scores.argmax(1), scores.max(1)
    m = (conf >= conf_thr) & np.isin(cls, keep)
    dets = []
    if m.any():
        b, c, s = p[m, :4], cls[m], conf[m]
        x1 = np.clip((b[:, 0] - b[:, 2] / 2 - left) / r, 0, w - 1)
        y1 = np.clip((b[:, 1] - b[:, 3] / 2 - top) / r, 0, h - 1)
        x2 = np.clip((b[:, 0] + b[:, 2] / 2 - left) / r, 0, w - 1)
        y2 = np.clip((b[:, 1] + b[:, 3] / 2 - top) / r, 0, h - 1)
        nms_in = [[float(x1[i] + c[i] * 10000), float(y1[i]),
                   float(x2[i] - x1[i]), float(y2[i] - y1[i])] for i in range(len(c))]
        idx = cv2.dnn.NMSBoxes(nms_in, s.astype(float).tolist(), conf_thr, iou_thr)
        for i in (np.array(idx).flatten() if len(idx) else []):
            dets.append((int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i]), int(c[i]), float(s[i])))
    return dets, infer_ms, float(conf.max()), out.shape


def annotate(frame, dets, counts):
    vis = frame.copy()
    for x1, y1, x2, y2, c, s in dets:
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(vis, f"{COCO[c]} {s:.2f}", (x1, max(y1 - 5, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    label = ", ".join(f"{k}: {v}" for k, v in counts.items() if v) or "no objects"
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(vis, "Counts - " + label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2)
    return vis


def read_frames(uploads, max_frames):
    frames = []
    videos = [u for u in uploads if u.name.lower().endswith(VIDEO_EXT)]
    if videos:
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(videos[0].name).suffix) as t:
            t.write(videos[0].getbuffer()); path = t.name
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        wanted = None
        if total > 0 and max_frames < total:
            wanted = set(np.linspace(0, total - 1, max_frames).astype(int).tolist())
        i = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if wanted is None or i in wanted:
                frames.append((f"frame_{i:05d}", fr))
            i += 1
        cap.release()
        os.unlink(path)
        info = f"Video: {videos[0].name} | {total} frames | {fps:.0f} fps | "\
               f"{(total / fps if fps else 0):.1f} s | processing {len(frames)} frames"
    else:
        for u in uploads[:max_frames]:
            arr = np.frombuffer(u.getbuffer(), np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                frames.append((Path(u.name).stem, img))
        info = f"{len(frames)} image(s)"
    return frames, info


# ---------------------------------------------------------------- sidebar
st.sidebar.title("⚙️ Settings")
local_models = sorted(glob.glob("models/*.pte"))
model_path = None
if local_models:
    model_path = st.sidebar.selectbox("Model (.pte)", local_models)
up_model = st.sidebar.file_uploader("...or upload a .pte model", type=["pte"])
if up_model is not None:
    os.makedirs("models", exist_ok=True)
    model_path = os.path.join("models", up_model.name)
    with open(model_path, "wb") as f:
        f.write(up_model.getbuffer())

size = st.sidebar.selectbox("Model input size (must match export)", [320, 416, 640], index=0)
preset = st.sidebar.selectbox("Application", list(PRESETS.keys()))
conf_thr = st.sidebar.slider("Confidence threshold", 0.05, 0.9, 0.30, 0.05)
iou_thr = st.sidebar.slider("NMS IoU threshold", 0.2, 0.9, 0.45, 0.05)
max_frames = st.sidebar.slider("Max frames to process", 5, 60, 20, 1)
keep = PRESETS[preset]

# ---------------------------------------------------------------- main
st.title("🚦 Edge AI Object Detection & Counting")
st.caption("ExecuTorch (XNNPACK, CPU) • YOLO11n pretrained on COCO • runs fully offline on the device")

tab_run, tab_about = st.tabs(["▶ Run detection", "📖 Societal issue & application"])

with tab_about:
    st.markdown("""
**Societal issue.** Many towns and public spaces cannot afford the sensors or cloud
analytics needed to measure how many vehicles or people use a road, crossing or plaza.
Without data, safety decisions (crossings, signals, speed calming, patrols) rely on guesswork.

**How detection and counting helps.** Counting converts raw video into simple numbers:
how many cars, buses, two-wheelers or pedestrians appear, and when it is busiest.
Those numbers support evidence-based decisions about where safety measures are needed.

**Why edge.** A small device (e.g. Raspberry Pi) runs the model locally with no cloud
connection, lower cost, and no need to upload video, so only counts leave the device.

**Practical application.** A Pi at a school gate or junction logs vehicle and pedestrian
counts per minute. A municipality reviews a week of counts and decides where a crossing
or traffic calming is needed.

**Limitations.** Counts are per frame, not unique objects (no tracking, as per scope).
A COCO-pretrained model may miss small, occluded or night-time objects.
""")

with tab_run:
    if not model_path or not os.path.exists(model_path):
        st.error("No model found. Add a `.pte` file to the `models/` folder in the repo, "
                 "or upload one in the sidebar.")
        st.stop()

    st.write(f"**Model:** `{Path(model_path).name}` "
             f"({os.path.getsize(model_path) / 1e6:.1f} MB) • **Device:** {device_name()}")

    uploads = st.file_uploader(
        "Upload the organiser's 10–20 s video OR 10–20 images",
        type=["mp4", "avi", "mov", "mkv", "webm", "jpg", "jpeg", "png"],
        accept_multiple_files=True)
    use_sample = st.checkbox("No data yet? Use 2 sample images (downloads from the internet)")

    if st.button("Run detection", type="primary"):
        frames, info = [], ""
        if uploads:
            frames, info = read_frames(uploads, max_frames)
        elif use_sample:
            for u in ["https://ultralytics.com/images/bus.jpg",
                      "https://ultralytics.com/images/zidane.jpg"]:
                try:
                    data = urllib.request.urlopen(u, timeout=20).read()
                    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                    frames.append((Path(u).stem, img))
                except Exception as e:
                    st.warning(f"Could not download {u}: {e}")
            info = f"{len(frames)} sample image(s)"
        if not frames:
            st.error("No frames to process. Upload a video/images or tick the sample option.")
            st.stop()
        st.info(info)

        try:
            method = load_method(model_path)
            for _ in range(3):  # warm-up, excluded from timing
                method.execute([torch.zeros(1, 3, size, size)])
        except Exception as e:
            st.error(f"Could not load/run the model: {e}")
            st.stop()

        names = [COCO[k] for k in keep]
        rows, times, annotated, best_scores = [], [], [], []
        shape = None
        bar = st.progress(0.0, text="Processing...")
        t_wall = time.perf_counter()
        for n, (name, fr) in enumerate(frames, 1):
            try:
                dets, ms, best, shape = run_frame(method, fr, size, conf_thr, iou_thr, keep)
            except Exception as e:
                st.error(f"Inference failed on {name}: {e}. "
                         f"Check the model input size ({size}) matches the export.")
                st.stop()
            counts = {k: 0 for k in names}
            for d in dets:
                counts[COCO[d[4]]] += 1
            rows.append({"frame": name, **counts, "inference_ms": round(ms, 2)})
            times.append(ms); best_scores.append(best)
            annotated.append((name, cv2.cvtColor(annotate(fr, dets, counts), cv2.COLOR_BGR2RGB), counts))
            bar.progress(n / len(frames), text=f"Processing {n}/{len(frames)}")
        wall = time.perf_counter() - t_wall
        bar.empty()

        df = pd.DataFrame(rows)
        total = {k: int(df[k].sum()) for k in names}
        summary = {
            "device": device_name(),
            "model_file": Path(model_path).name,
            "model_size_mb": round(os.path.getsize(model_path) / 1e6, 2),
            "runtime": "ExecuTorch (XNNPACK, CPU)",
            "input_resolution": size,
            "application": preset,
            "categories": names,
            "conf_threshold": conf_thr,
            "frames_processed": len(frames),
            "avg_inference_ms": round(float(np.mean(times)), 2),
            "p95_inference_ms": round(float(np.percentile(times, 95)), 2),
            "throughput_fps_inference_only": round(1000 / float(np.mean(times)), 2),
            "throughput_fps_end_to_end": round(len(frames) / wall, 2),
            "total_detections_summed_over_frames": total,
            "avg_count_per_frame": {k: round(float(df[k].mean()), 2) for k in names},
            "peak_count_in_single_frame": {k: int(df[k].max()) for k in names},
        }

        st.subheader("Results")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Avg inference", f"{summary['avg_inference_ms']} ms/frame")
        c2.metric("Throughput (inference)", f"{summary['throughput_fps_inference_only']} FPS")
        c3.metric("Frames processed", len(frames))
        c4.metric("Model size", f"{summary['model_size_mb']} MB")

        if sum(total.values()) == 0:
            st.warning(f"No detections. Best score seen was {max(best_scores):.2f}. "
                       f"Try lowering the confidence threshold. Model output shape: {shape}.")

        left, right = st.columns([3, 2])
        with left:
            st.markdown("**Per-frame counts**")
            st.dataframe(df, use_container_width=True, hide_index=True)
        with right:
            st.markdown("**Total detections (summed over frames)**")
            st.bar_chart(pd.Series(total))
            st.markdown("**Summary**")
            st.json(summary, expanded=False)

        st.subheader("Annotated outputs")
        cols = st.columns(3)
        for i, (name, img, counts) in enumerate(annotated):
            cap = ", ".join(f"{k}:{v}" for k, v in counts.items() if v) or "no objects"
            cols[i % 3].image(img, caption=f"{name} — {cap}", use_container_width=True)

        # downloads
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("counts.csv", df.to_csv(index=False))
            z.writestr("summary.json", json.dumps(summary, indent=2))
            for name, img, _ in annotated:
                ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                if ok:
                    z.writestr(f"annotated/{name}.jpg", jpg.tobytes())
        d1, d2, d3 = st.columns(3)
        d1.download_button("⬇ counts.csv", df.to_csv(index=False), "counts.csv", "text/csv")
        d2.download_button("⬇ summary.json", json.dumps(summary, indent=2), "summary.json")
        d3.download_button("⬇ all results (zip)", zbuf.getvalue(), "results.zip", "application/zip")

        st.caption(f"Timings were measured on: {summary['device']}. "
                   "Inference time covers only the ExecuTorch model call; "
                   "end-to-end FPS includes pre/post-processing and annotation.")
