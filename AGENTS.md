# Repository Guidelines

## Project Structure & Module Organization

This repository is a small Python pipeline for turning a face video into an ICT-FaceKit Blender animation.

- `make_face_animation.py` is the one-command launcher.
- `track_face.py` runs MediaPipe and writes landmark and blendshape data.
- `build_ict_facekit_blend.py` creates and animates the Blender head.
- `apply_ict_materials.py` updates materials on an existing `.blend` file.
- `fac1.mp4` is the sample input. Runtime assets are local: `models/face_landmarker.task` and `ict-facekit/FaceXModel/`.

## Build, Test, and Development Commands

Create and activate a virtual environment, then install Python dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Generate a Blender animation from a video:

```bash
./make_face_animation.py fac1.mp4
```

This requires Blender and a local ICT-FaceKit checkout. It writes `<video>_ict_animation.blend` beside the input. For direct landmark extraction, use `python track_face.py fac1.mp4`; for rebuilding materials on an existing scene, use Blender with `apply_ict_materials.py` as described in `README.md`.

## Coding Style & Naming Conventions

Use Python with four-space indentation, `snake_case` for functions and variables, and descriptive names for Blender objects and shape keys. Keep command-line options documented through `argparse` help strings. Avoid adding dependencies when the standard library, MediaPipe, OpenCV, or Blender APIs cover the task. Keep generated files and local third-party assets out of commits; `.gitignore` lists these paths.

## Testing Guidelines

There is no automated test suite currently. When changing tracking or Blender behavior, run the one-command pipeline on `fac1.mp4` and inspect the resulting timeline and first frame in Blender. Do not commit generated `.blend`, landmark JSON, or annotated video outputs.

## Commit & Pull Request Guidelines

The repository has no commit history yet, so no established message pattern is available. Use a short imperative subject, such as `Fix iris visibility in Blender output`. Pull requests should describe the change, give the command used to check it, and include a Blender screenshot when the visible scene changes. Mention any new local asset or dependency requirement.

## Security & Configuration

The Face Landmarker model is downloaded locally on first use. Keep it, the ICT-FaceKit checkout, and user videos out of commits unless the repository explicitly needs them. Use the ICT-FaceKit Light model assets from the official project checkout.
