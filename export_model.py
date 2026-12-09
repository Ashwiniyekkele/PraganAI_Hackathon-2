from pathlib import Path

from ultralytics import YOLO


def main():
    output_directory = Path("models")
    output_directory.mkdir(parents=True, exist_ok=True)

    model = YOLO("yolo11n.pt")

    exported_path = model.export(
        format="executorch",
        imgsz=640,
        device="cpu",
    )

    print(f"Export completed: {exported_path}")
    print(
        "Copy model.pte and metadata.yaml from the exported directory "
        "into the models directory if they were created elsewhere."
    )


if __name__ == "__main__":
    main()
