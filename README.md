# Face landmark tracking

This folder contains `fac1.mp4` and a MediaPipe Face Landmarker runner. It uses MediaPipe's video mode, which tracks faces across frames and returns 478 3D landmarks for each detected face.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python track_face.py fac1.mp4
```

The first run downloads Google's `face_landmarker.task` model into `models/`. The command writes:

- `fac1_landmarks.mp4`: the video with a face mesh overlay
- `fac1_landmarks.json`: one record per frame; each detected face has normalized `x` and `y` coordinates and relative `z` depth for each landmark, plus MediaPipe's ARKit-style blendshape scores

To process more than one face, pass `--max-faces 2` (or another positive count). Use `--model`, `--output`, and `--json` to choose different paths. The overlay video does not include the source audio.

## Build an ICT-FaceKit Blender animation

The Blender script fits ICT-FaceKit's documented 68 landmark vertices to the MediaPipe face for head pose, then drives the ICT expression meshes with MediaPipe's ARKit-style scores. It needs the ICT-FaceKit Light model files and Blender 3.3 or newer. It assigns separate materials to skin, lips, tongue, gums, teeth, sclera, irises, eye details, and lashes.

One command now runs tracking and builds the Blender file:

```bash
python make_face_animation.py fac1.mp4
```

It writes `fac1_ict_animation.blend` next to the input video. On first use, the MediaPipe model is downloaded automatically. Blender and the ICT-FaceKit Light model files must be available locally. The launcher looks for a checkout named `ict-facekit` in this folder and Blender in `PATH` or `/Applications/Blender.app`.

If needed, clone FaceKit once:

```bash
git clone https://github.com/USC-ICT/ICT-FaceKit.git ict-facekit
```

To use different locations, pass `--facekit` and `--blender`:

```bash
python make_face_animation.py fac1.mp4 \
  --facekit /path/to/ICT-FaceKit/FaceXModel \
  --blender /Applications/Blender.app/Contents/MacOS/Blender
```

Open `fac1_ict_animation.blend` in Blender and play the timeline. The generated head uses ICT-FaceKit's generic neutral identity; MediaPipe drives its pose and expression shapes. The current setup does not estimate a personalized identity shape from the video.
