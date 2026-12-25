#!/usr/bin/env python3
"""Apply ICT-FaceKit materials to an already generated Blender animation."""

import importlib.util
import sys
from pathlib import Path

import bpy


def main():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(args) != 2:
        raise SystemExit("Expected: <existing.blend> <ICT FaceXModel folder>")
    blend_path = Path(args[0]).resolve()
    model_dir = Path(args[1]).resolve()
    neutral_path = model_dir / "generic_neutral_mesh.obj"
    if not blend_path.is_file():
        raise SystemExit(f"Blend file not found: {blend_path}")
    if not neutral_path.is_file():
        raise SystemExit(f"ICT neutral mesh not found: {neutral_path}")

    builder_path = Path(__file__).with_name("build_ict_facekit_blend.py")
    spec = importlib.util.spec_from_file_location("ict_facekit_builder", builder_path)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)

    if not bpy.data.filepath or Path(bpy.data.filepath).resolve() != blend_path:
        bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    head = bpy.data.objects.get("ICT FaceKit Head")
    if head is None or head.type != "MESH":
        raise SystemExit("The selected blend file does not contain ICT FaceKit Head")
    vertices, faces, face_materials = builder.read_obj(neutral_path)
    if len(head.data.vertices) != len(vertices):
        raise RuntimeError("ICT head vertex count does not match the FaceXModel neutral mesh")
    builder.bring_irises_forward(head)
    builder.assign_face_materials(head, vertices, face_materials)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"Applied ICT materials and saved {blend_path}")


if __name__ == "__main__":
    main()
