#!/usr/bin/env python3
"""Turn an MP4 into an ICT-FaceKit Blender animation."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent


def find_blender(explicit):
    candidates = [explicit, os.environ.get("BLENDER"), shutil.which("blender")]
    candidates.extend([
        "/Applications/Blender.app/Contents/MacOS/Blender",
        str(Path.home() / "Applications/Blender.app/Contents/MacOS/Blender"),
    ])
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(Path(candidate).resolve())
    return None


def find_facekit(explicit):
    candidates = [explicit, os.environ.get("ICT_FACEKIT")]
    candidates.extend([
        PROJECT_DIR / "ict-facekit" / "FaceXModel",
        PROJECT_DIR / "ICT-FaceKit" / "FaceXModel",
        Path.cwd() / "ict-facekit" / "FaceXModel",
        Path.cwd() / "ICT-FaceKit" / "FaceXModel",
    ])
    for candidate in candidates:
        if candidate:
            path = Path(candidate).expanduser().resolve()
            if (path / "generic_neutral_mesh.obj").is_file():
                return path
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Input MP4 video")
    parser.add_argument("--facekit", type=Path, help="ICT-FaceKit FaceXModel folder")
    parser.add_argument("--blender", help="Blender executable path")
    parser.add_argument("--output", type=Path, help="Output .blend path")
    args = parser.parse_args()

    video = args.video.expanduser().resolve()
    if not video.is_file():
        parser.error(f"video not found: {video}")
    if video.suffix.lower() not in {".mp4", ".mov", ".m4v"}:
        parser.error("input must be an MP4, MOV, or M4V video")

    blender = find_blender(args.blender)
    if not blender:
        parser.error(
            "Blender was not found. Install Blender, add it to PATH, or pass --blender /path/to/Blender."
        )
    facekit = find_facekit(args.facekit)
    if not facekit:
        parser.error(
            "ICT-FaceKit model files were not found. Clone USC-ICT/ICT-FaceKit into "
            "this folder as ict-facekit, or pass --facekit /path/to/FaceXModel."
        )

    output = (args.output or video.with_name(f"{video.stem}_ict_animation.blend")).expanduser().resolve()
    tracker = PROJECT_DIR / "track_face.py"
    builder = PROJECT_DIR / "build_ict_facekit_blend.py"
    model = PROJECT_DIR / "models" / "face_landmarker.task"
    if not tracker.is_file() or not builder.is_file():
        parser.error("track_face.py and build_ict_facekit_blend.py must be beside this launcher")

    with tempfile.TemporaryDirectory(prefix="facekit_capture_") as temp_dir:
        landmark_json = Path(temp_dir) / "landmarks.json"
        print("Tracking face landmarks and expressions…", flush=True)
        subprocess.run([
            sys.executable,
            str(tracker),
            str(video),
            "--json", str(landmark_json),
            "--model", str(model),
            "--no-video",
        ], check=True, cwd=PROJECT_DIR)

        print("Building Blender animation…", flush=True)
        subprocess.run([
            blender,
            "--background",
            "--python", str(builder),
            "--",
            str(landmark_json),
            str(facekit),
            str(output),
        ], check=True, cwd=PROJECT_DIR)

    print(f"Done: {output}")


if __name__ == "__main__":
    main()
