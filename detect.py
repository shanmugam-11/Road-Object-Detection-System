"""Detect road objects in images and videos using a pretrained YOLOv8 Nano model."""
from collections import Counter
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from ultralytics import YOLO

# Class numbers used by the pretrained model for the objects we care about
ROAD_CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

BASE_DIR = Path(__file__).parent
IMAGE_OUTPUT = BASE_DIR / "output" / "images"
VIDEO_OUTPUT = BASE_DIR / "output" / "videos"


def load_model():
    """Load YOLOv8 Nano. The file is downloaded automatically the first time."""
    return YOLO("yolov8n.pt")


def detect_frame(model, frame, confidence):
    """Detect objects in one frame. Return the annotated frame and the counts."""
    result = model.predict(frame, conf=confidence, classes=list(ROAD_CLASSES), verbose=False)[0]
    counts = Counter(ROAD_CLASSES[int(class_id)] for class_id in result.boxes.cls)
    annotated = result.plot()  # draws boxes, names and confidence scores
    return annotated, counts


def process_image(model, input_path, confidence=0.4):
    """Detect objects in an image. Return (output_path, counts)."""
    image = cv2.imread(str(input_path))
    if image is None:
        raise ValueError(f"Could not read the image: {input_path}")

    annotated, counts = detect_frame(model, image, confidence)

    IMAGE_OUTPUT.mkdir(parents=True, exist_ok=True)
    output_path = IMAGE_OUTPUT / f"{Path(input_path).stem}_detected.jpg"
    if not cv2.imwrite(str(output_path), annotated):
        raise ValueError(f"Could not save the image: {output_path}")
    return output_path, dict(counts)


def process_video(model, input_path, confidence=0.4, on_progress=None):
    """
    Detect objects in a video. Return (output_path, counts).

    counts holds the MOST objects of each type seen in a single frame.
    (Adding every frame together would count the same car again and again.)
    """
    video = cv2.VideoCapture(str(input_path))
    if not video.isOpened():
        raise ValueError(f"Could not open the video: {input_path}")

    fps = video.get(cv2.CAP_PROP_FPS) or 10
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    VIDEO_OUTPUT.mkdir(parents=True, exist_ok=True)
    output_path = VIDEO_OUTPUT / f"{Path(input_path).stem}_detected.mp4"

    # H.264 video plays in web browsers (OpenCV's default mp4 format often does not)
    writer = imageio_ffmpeg.write_frames(
        str(output_path), (width, height), fps=fps,
        codec="libx264", pix_fmt_in="bgr24", macro_block_size=2,
    )
    writer.send(None)  # start the writer

    max_counts = Counter()
    frame_number = 0
    try:
        while True:
            success, frame = video.read()
            if not success:
                break
            annotated, counts = detect_frame(model, frame, confidence)
            writer.send(np.ascontiguousarray(annotated))
            max_counts |= counts  # keep the larger value for each type
            frame_number += 1
            if on_progress and total > 0:
                on_progress(min(frame_number / total, 1.0))
    finally:
        video.release()
        writer.close()

    if frame_number == 0:
        raise ValueError("The video has no readable frames.")
    return output_path, dict(max_counts)
