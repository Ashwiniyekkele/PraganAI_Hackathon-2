from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Sequence

import cv2
import numpy as np


COCO_TARGETS = {
    1: "bike",             # bicycle
    2: "car",
    3: "bike",             # motorcycle
    5: "bus",
    7: "truck",
    9: "traffic signal",   # traffic light
}

TARGET_NAMES = [
    "car",
    "bike",
    "bus",
    "truck",
    "traffic signal",
]

COLORS = {
    "car": (0, 200, 255),
    "bike": (255, 170, 0),
    "bus": (0, 220, 0),
    "truck": (255, 80, 80),
    "traffic signal": (180, 0, 255),
}


@dataclass
class DetectionResult:
    annotated_frame: np.ndarray
    counts: Dict[str, int]
    inference_ms: float


class EdgeTrafficDetector:
    def __init__(
        self,
        runtime: str,
        model_path: str,
        metadata_path: str,
        confidence: float,
        iou_threshold: float,
        selected_categories: Sequence[str],
    ):
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.selected_categories = list(selected_categories)

        if runtime == "ExecuTorch":
            self._initialise_executorch(model_path, metadata_path)
        else:
            self._initialise_fallback()

    def _initialise_fallback(self):
        from ultralytics import YOLO

        self.runtime_name = "PyTorch fallback"
        self.model_name = "YOLO11n COCO"
        self.model = YOLO("yolo11n.pt")
        self.mode = "fallback"

    def _initialise_executorch(
        self,
        model_path: str,
        metadata_path: str,
    ):
        model_file = Path(model_path)

        if not model_file.exists():
            raise FileNotFoundError(
                f"{model_file} was not found. Run export_model.py or copy "
                "the approved .pte artifact into the models directory."
            )

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Install ultralytics and the ARM64 ExecuTorch runtime."
            ) from exc

        model_directory = model_file.parent

        if not Path(metadata_path).exists():
            raise FileNotFoundError(
                f"{metadata_path} was not found beside the .pte model."
            )

        self.runtime_name = "ExecuTorch with XNNPACK"
        self.model_name = "YOLO11n ExecuTorch COCO"
        self.model = YOLO(str(model_directory))
        self.mode = "executorch"

    def detect(self, frame: np.ndarray) -> DetectionResult:
        started = perf_counter()

        predictions = self.model.predict(
            source=frame,
            conf=self.confidence,
            iou=self.iou_threshold,
            verbose=False,
            device="cpu",
        )

        inference_ms = (perf_counter() - started) * 1000.0
        detections = self._extract_detections(predictions[0], frame.shape)

        counts = {
            category: 0
            for category in self.selected_categories
        }

        annotated = frame.copy()

        for detection in detections:
            category = detection["category"]

            if category not in self.selected_categories:
                continue

            counts[category] += 1
            self._draw_detection(annotated, detection)

        self._draw_counts(annotated, counts)

        return DetectionResult(
            annotated_frame=annotated,
            counts=counts,
            inference_ms=inference_ms,
        )

    def _extract_detections(
        self,
        result,
        frame_shape,
    ) -> List[dict]:
        detections = []

        if result.boxes is None:
            return detections

        height, width = frame_shape[:2]

        for box in result.boxes:
            class_id = int(box.cls.item())

            if class_id not in COCO_TARGETS:
                continue

            confidence = float(box.conf.item())
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()

            detections.append(
                {
                    "category": COCO_TARGETS[class_id],
                    "confidence": confidence,
                    "box": (
                        max(0, min(width - 1, int(x1))),
                        max(0, min(height - 1, int(y1))),
                        max(0, min(width - 1, int(x2))),
                        max(0, min(height - 1, int(y2))),
                    ),
                }
            )

        return detections

    def _draw_detection(
        self,
        frame: np.ndarray,
        detection: dict,
    ):
        category = detection["category"]
        confidence = detection["confidence"]
        x1, y1, x2, y2 = detection["box"]
        color = COLORS[category]

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            2,
        )

        label = f"{category} {confidence:.2f}"
        label_y = max(24, y1)

        cv2.rectangle(
            frame,
            (x1, label_y - 23),
            (x1 + max(125, len(label) * 9), label_y),
            color,
            -1,
        )

        cv2.putText(
            frame,
            label,
            (x1 + 4, label_y - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

    def _draw_counts(
        self,
        frame: np.ndarray,
        counts: Dict[str, int],
    ):
        panel_height = 38 + (len(counts) * 30)

        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (10, 10),
            (280, panel_height),
            (20, 20, 20),
            -1,
        )

        cv2.addWeighted(
            overlay,
            0.75,
            frame,
            0.25,
            0,
            frame,
        )

        cv2.putText(
            frame,
            "OBJECT COUNTS",
            (24, 39),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        for index, (category, count) in enumerate(counts.items()):
            y_position = 70 + index * 30

            cv2.putText(
                frame,
                f"{category}: {count}",
                (24, y_position),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                COLORS[category],
                2,
                cv2.LINE_AA,
            )
