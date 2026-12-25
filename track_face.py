#!/usr/bin/env python3
"""Track MediaPipe face landmarks in a video and save an overlay plus JSON."""

import argparse
import json
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


def get_model(path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".download")
        print(f"Downloading Face Landmarker model to {path}")
        urllib.request.urlretrieve(MODEL_URL, temporary)
        temporary.replace(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Input video file")
    parser.add_argument("--output", type=Path, help="Annotated video path (default: <input>_landmarks.mp4)")
    parser.add_argument("--json", dest="json_path", type=Path, help="Landmark JSON path (default: <input>_landmarks.json)")
    parser.add_argument("--model", type=Path, default=Path("models/face_landmarker.task"), help="Face Landmarker .task model path")
    parser.add_argument("--max-faces", type=int, default=1, help="Maximum faces to track")
    parser.add_argument("--no-video", action="store_true", help="Write landmark JSON without an annotated MP4")
    args = parser.parse_args()

    input_path = args.video
    output_path = args.output or input_path.with_name(f"{input_path.stem}_landmarks.mp4")
    json_path = args.json_path or input_path.with_name(f"{input_path.stem}_landmarks.json")
    if not input_path.is_file():
        parser.error(f"video not found: {input_path}")

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    if not args.no_video:
        writer = cv2.VideoWriter(
            str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Could not create output video: {output_path}")

    base_options = python.BaseOptions(model_asset_path=str(get_model(args.model)))
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=args.max_faces,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=False,
    )
    frames = []
    frame_index = 0
    try:
        with vision.FaceLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                timestamp_ms = round(frame_index * 1000.0 / fps)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                result = landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms
                )
                faces = []
                for face in result.face_landmarks:
                    faces.append([
                        {"x": point.x, "y": point.y, "z": point.z}
                        for point in face
                    ])
                    if writer is not None:
                        drawing_utils.draw_landmarks(
                            image=rgb,
                            landmark_list=face,
                            connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION,
                        )
                blendshapes = [
                    {category.category_name: category.score for category in categories}
                    for categories in result.face_blendshapes
                ]
                if writer is not None:
                    writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                frames.append({
                    "frame": frame_index,
                    "timestamp_ms": timestamp_ms,
                    "faces": faces,
                    "blendshapes": blendshapes,
                })
                frame_index += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    data = {
        "video": str(input_path),
        "width": width,
        "height": height,
        "fps": fps,
        "landmarks_per_face": 478,
        "coordinate_note": "x and y are normalized to image dimensions; z is relative depth.",
        "blendshape_note": "blendshapes[i] contains MediaPipe ARKit-style category scores for faces[i].",
        "frames": frames,
    }
    json_path.write_text(json.dumps(data, separators=(",", ":")))
    print(f"Processed {frame_index} frames")
    if writer is not None:
        print(f"Annotated video: {output_path}")
    print(f"Landmark data:   {json_path}")


if __name__ == "__main__":
    main()
