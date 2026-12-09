import json
import tempfile
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from detector import EdgeTrafficDetector, TARGET_NAMES


st.set_page_config(
    page_title="Edge Traffic Detector",
    page_icon="🚦",
    layout="wide",
)

st.title("Edge-Based Traffic Object Detection and Counting")
st.caption(
    "Detects cars, bikes, buses, trucks and traffic signals locally. "
    "Designed as an ExecuTorch and Raspberry Pi proof of concept."
)

with st.sidebar:
    st.header("Detection settings")

    runtime = st.selectbox(
        "Inference runtime",
        options=["ExecuTorch", "PyTorch fallback"],
        help=(
            "Use ExecuTorch on Raspberry Pi. PyTorch fallback makes development "
            "and Streamlit Cloud testing easier."
        ),
    )

    confidence = st.slider(
        "Confidence threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.35,
        step=0.05,
    )

    iou_threshold = st.slider(
        "NMS IoU threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.45,
        step=0.05,
    )

    frame_skip = st.number_input(
        "Process every Nth video frame",
        min_value=1,
        max_value=30,
        value=3,
    )

    max_frames = st.number_input(
        "Maximum processed video frames",
        min_value=1,
        max_value=500,
        value=120,
    )

    selected_categories = st.multiselect(
        "Categories",
        options=TARGET_NAMES,
        default=TARGET_NAMES,
    )

    model_path = st.text_input(
        "ExecuTorch model path",
        value="models/model.pte",
        disabled=runtime != "ExecuTorch",
    )

    metadata_path = st.text_input(
        "Model metadata path",
        value="models/metadata.yaml",
        disabled=runtime != "ExecuTorch",
    )

uploaded_files = st.file_uploader(
    "Upload 10-20 images or one 10-20 second video",
    type=["jpg", "jpeg", "png", "bmp", "mp4", "avi", "mov", "mkv"],
    accept_multiple_files=True,
)

if not selected_categories:
    st.warning("Select at least one category.")
    st.stop()

if not uploaded_files:
    st.info("Upload images or a short video to start.")
    st.stop()

video_extensions = {".mp4", ".avi", ".mov", ".mkv"}
image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

uploaded_video_count = sum(
    Path(upload.name).suffix.lower() in video_extensions
    for upload in uploaded_files
)

if uploaded_video_count > 1:
    st.error("Upload only one video at a time.")
    st.stop()

if uploaded_video_count == 1 and len(uploaded_files) > 1:
    st.error("Use either one video or a collection of images, not both.")
    st.stop()

run_button = st.button(
    "Run edge detection",
    type="primary",
    use_container_width=True,
)

if not run_button:
    st.stop()

try:
    detector = EdgeTrafficDetector(
        runtime=runtime,
        model_path=model_path,
        metadata_path=metadata_path,
        confidence=confidence,
        iou_threshold=iou_threshold,
        selected_categories=selected_categories,
    )
except Exception as exc:
    st.error(f"Could not initialise detector: {exc}")
    st.stop()

output_directory = Path("outputs")
output_directory.mkdir(parents=True, exist_ok=True)

all_rows = []
sample_images = []
progress = st.progress(0)
status = st.empty()

try:
    first_extension = Path(uploaded_files[0].name).suffix.lower()

    if first_extension in image_extensions:
        total = len(uploaded_files)

        for index, uploaded_file in enumerate(uploaded_files):
            status.write(f"Processing image {index + 1} of {total}")

            file_bytes = uploaded_file.getvalue()
            encoded = cv2.imdecode(
                __import__("numpy").frombuffer(file_bytes, dtype="uint8"),
                cv2.IMREAD_COLOR,
            )

            if encoded is None:
                st.warning(f"Could not decode {uploaded_file.name}.")
                continue

            result = detector.detect(encoded)

            output_path = output_directory / f"annotated_{index + 1:03d}.jpg"
            cv2.imwrite(str(output_path), result.annotated_frame)

            if len(sample_images) < 2:
                sample_images.append(
                    (
                        cv2.cvtColor(
                            result.annotated_frame,
                            cv2.COLOR_BGR2RGB,
                        ),
                        uploaded_file.name,
                    )
                )

            row = {
                "source": uploaded_file.name,
                "frame": index + 1,
                **result.counts,
                "total_objects": sum(result.counts.values()),
                "inference_ms": round(result.inference_ms, 2),
            }
            all_rows.append(row)
            progress.progress((index + 1) / total)

    elif first_extension in video_extensions:
        suffix = Path(uploaded_files[0].name).suffix.lower()

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix,
        ) as temporary:
            temporary.write(uploaded_files[0].getvalue())
            input_video_path = temporary.name

        capture = cv2.VideoCapture(input_video_path)

        if not capture.isOpened():
            raise RuntimeError("OpenCV could not open the uploaded video.")

        source_fps = capture.get(cv2.CAP_PROP_FPS)
        source_fps = source_fps if source_fps and source_fps > 0 else 25.0

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_source_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        expected_processed = min(
            int(max_frames),
            max(1, (total_source_frames + int(frame_skip) - 1) // int(frame_skip)),
        )

        output_video_path = output_directory / "annotated_video.mp4"
        writer = cv2.VideoWriter(
            str(output_video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            max(1.0, source_fps / int(frame_skip)),
            (width, height),
        )

        source_frame_number = 0
        processed_number = 0

        while capture.isOpened() and processed_number < int(max_frames):
            success, frame = capture.read()

            if not success:
                break

            source_frame_number += 1

            if (source_frame_number - 1) % int(frame_skip) != 0:
                continue

            processed_number += 1
            status.write(
                f"Processing video frame {processed_number} "
                f"from source frame {source_frame_number}"
            )

            result = detector.detect(frame)
            writer.write(result.annotated_frame)

            if len(sample_images) < 2:
                sample_path = (
                    output_directory /
                    f"sample_detection_{len(sample_images) + 1}.jpg"
                )
                cv2.imwrite(str(sample_path), result.annotated_frame)

                sample_images.append(
                    (
                        cv2.cvtColor(
                            result.annotated_frame,
                            cv2.COLOR_BGR2RGB,
                        ),
                        f"Source frame {source_frame_number}",
                    )
                )

            row = {
                "source": uploaded_files[0].name,
                "frame": source_frame_number,
                **result.counts,
                "total_objects": sum(result.counts.values()),
                "inference_ms": round(result.inference_ms, 2),
            }
            all_rows.append(row)

            progress.progress(
                min(1.0, processed_number / expected_processed)
            )

        capture.release()
        writer.release()

    else:
        st.error("Unsupported file format.")
        st.stop()

except Exception as exc:
    st.error(f"Detection failed: {exc}")
    st.stop()

finally:
    status.empty()

if not all_rows:
    st.error("No frames or images were processed.")
    st.stop()

results_dataframe = pd.DataFrame(all_rows)
average_ms = float(results_dataframe["inference_ms"].mean())
throughput = 1000.0 / average_ms if average_ms > 0 else 0.0

st.success(f"Processed {len(results_dataframe)} images or sampled frames.")

metric_columns = st.columns(4)
metric_columns[0].metric("Model", detector.model_name)
metric_columns[1].metric("Runtime", detector.runtime_name)
metric_columns[2].metric("Average inference", f"{average_ms:.2f} ms")
metric_columns[3].metric("Approx. throughput", f"{throughput:.2f} FPS")

st.subheader("Category totals")

total_columns = st.columns(len(selected_categories))

for column, category in zip(total_columns, selected_categories):
    column.metric(
        category.title(),
        int(results_dataframe[category].sum()),
    )

st.subheader("Sample detection outputs")

sample_columns = st.columns(2)

for index, (sample, caption) in enumerate(sample_images):
    sample_columns[index].image(
        sample,
        caption=caption,
        width="stretch",
    )

st.subheader("Per-frame or per-image results")
st.dataframe(results_dataframe, width="stretch", hide_index=True)

csv_data = results_dataframe.to_csv(index=False).encode("utf-8")

summary = {
    "model": detector.model_name,
    "runtime": detector.runtime_name,
    "processed_items": len(results_dataframe),
    "average_inference_ms": round(average_ms, 2),
    "approximate_throughput_fps": round(throughput, 2),
    "selected_categories": selected_categories,
    "category_totals": {
        category: int(results_dataframe[category].sum())
        for category in selected_categories
    },
}

download_columns = st.columns(2)

download_columns[0].download_button(
    "Download counts CSV",
    data=csv_data,
    file_name="detection_counts.csv",
    mime="text/csv",
    use_container_width=True,
)

download_columns[1].download_button(
    "Download summary JSON",
    data=json.dumps(summary, indent=2),
    file_name="inference_summary.json",
    mime="application/json",
    use_container_width=True,
)

if first_extension in video_extensions:
    output_video = Path("outputs/annotated_video.mp4")

    if output_video.exists():
        st.subheader("Annotated output video")
        st.video(str(output_video))

st.subheader("Hackathon explanation")

st.markdown(
    """
Traffic observation normally depends on expensive servers, cloud
connectivity or continuous video transmission. This PoC performs object
detection locally on a Raspberry Pi, reducing bandwidth requirements and
allowing the original visual data to remain at the edge.

Counts of cars, bikes, buses, trucks and traffic signals can support road
utilisation studies, congestion analysis, safer junction planning and
infrastructure maintenance. A practical deployment could process short
traffic surveys at an intersection and export only anonymous category
counts instead of transmitting continuous surveillance footage.
"""
)
