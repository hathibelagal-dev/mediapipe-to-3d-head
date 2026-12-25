#!/usr/bin/env python3
"""Build a Blender scene with an ICT-FaceKit head driven by tracker JSON.

Run inside Blender:
  blender --background --python build_ict_facekit_blend.py -- \
    fac1_landmarks.json ict-facekit/FaceXModel fac1_ict_animation.blend
"""

import json
import sys
from collections import Counter
from pathlib import Path

import bpy
from mathutils import Matrix


# Standard 68-point order: dlib/Multi-PIE semantic landmarks.
MEDIAPIPE_68 = [
    162, 234, 93, 58, 172, 136, 149, 148, 152, 377, 378, 365, 397, 288, 323, 454, 389,
    71, 63, 105, 66, 107, 336, 296, 334, 293, 301,
    168, 197, 5, 4, 75, 97, 2, 326, 305,
    33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
    61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181, 78, 82, 13, 312, 308, 317, 14, 87,
]

# ICT-FaceKit's documented Multi-PIE 68 landmark vertex indices.
ICT_68 = [
    1225, 1888, 1052, 367, 1719, 1722, 2199, 1447, 966, 3661, 4390, 3927, 3924, 2608,
    3272, 4088, 3443, 268, 493, 1914, 2044, 1401, 3615, 4240, 4114, 2734, 2509, 978,
    4527, 4942, 4857, 1140, 2075, 1147, 4269, 3360, 1507, 1542, 1537, 1528, 1518,
    1511, 3742, 3751, 3756, 3721, 3725, 3732, 5708, 5695, 2081, 0, 4275, 6200, 6213,
    6346, 6461, 5518, 5957, 5841, 5702, 5711, 5533, 6216, 6207, 6470, 5517, 5966,
]

# Nose bridge, nose and eyes are used for stable rigid head-pose fitting.
POSE_LANDMARKS = list(range(27, 48))
IRIS_VERTEX_RANGES = ((22221, 23021), (23791, 24591))
IRIS_SURFACE_OFFSET = 0.16


def read_obj(path):
    vertices = []
    faces = []
    face_materials = []
    current_material = "M_Face"
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if line.startswith("v "):
                parts = line.split()
                vertices.append(tuple(float(v) for v in parts[1:4]))
            elif line.startswith("usemtl "):
                current_material = line.split(maxsplit=1)[1].strip()
            elif line.startswith("f "):
                face = [int(part.split("/", 1)[0]) - 1 for part in line.split()[1:]]
                if len(face) >= 3:
                    faces.append(face)
                    face_materials.append(current_material)
    if not vertices or not faces:
        raise RuntimeError(f"OBJ has no usable mesh geometry: {path}")
    return vertices, faces, face_materials


def make_material(name, color, roughness):
    material = bpy.data.materials.new(name)
    material.diffuse_color = color
    material.use_nodes = True
    shader = material.node_tree.nodes.get("Principled BSDF")
    if shader:
        shader.inputs["Base Color"].default_value = color
        shader.inputs["Roughness"].default_value = roughness
    return material


def point_in_polygon(point, outline):
    x, y = point
    inside = False
    previous = outline[-1]
    for current in outline:
        x1, y1 = previous
        x2, y2 = current
        if (y1 > y) != (y2 > y):
            crossing_x = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < crossing_x:
                inside = not inside
        previous = current
    return inside


def assign_face_materials(obj, vertices, face_materials):
    if len(obj.data.polygons) != len(face_materials):
        raise RuntimeError(
            f"Face material map has {len(face_materials)} faces but the mesh has "
            f"{len(obj.data.polygons)} polygons"
        )
    obj.data.materials.clear()
    colors = {
        "ICT Skin": ((0.52, 0.265, 0.205, 1.0), 0.52),
        "ICT Lips": ((0.38, 0.105, 0.115, 1.0), 0.40),
        "ICT Tongue": ((0.52, 0.12, 0.19, 1.0), 0.36),
        "ICT Gums": ((0.25, 0.035, 0.055, 1.0), 0.44),
        "ICT Teeth": ((0.88, 0.81, 0.66, 1.0), 0.28),
        "ICT Sclera": ((0.93, 0.91, 0.86, 1.0), 0.24),
        "ICT Iris": ((0.24, 0.105, 0.035, 1.0), 0.3),
        "ICT Eye Detail": ((0.24, 0.15, 0.12, 1.0), 0.36),
        "ICT Eyelashes": ((0.055, 0.025, 0.02, 1.0), 0.38),
    }
    slots = {}
    for name, (color, roughness) in colors.items():
        slots[name] = len(obj.data.materials)
        obj.data.materials.append(make_material(name, color, roughness))

    source_slots = {
        "M_Face": slots["ICT Skin"],
        "M_BackHead": slots["ICT Skin"],
        "M_GumsTongue": slots["ICT Gums"],
        "M_Teeth": slots["ICT Teeth"],
        "M_ScleraLeft": slots["ICT Sclera"],
        "M_ScleraRight": slots["ICT Sclera"],
        "M_IrisLeft": slots["ICT Iris"],
        "M_IrisRight": slots["ICT Iris"],
        "M_LacrimalFluid": slots["ICT Eye Detail"],
        "M_EyeBlend": slots["ICT Eye Detail"],
        "M_EyeOcclusion": slots["ICT Skin"],
        "M_EyeLashes": slots["ICT Eyelashes"],
    }
    lip_outline = [(vertices[index][0], vertices[index][1]) for index in ICT_68[48:60]]
    for polygon, source_material in zip(obj.data.polygons, face_materials):
        center = polygon.center
        if source_material == "M_Face" and point_in_polygon(
            (center.x, center.y), lip_outline
        ):
            polygon.material_index = slots["ICT Lips"]
        elif source_material == "M_GumsTongue" and center.y < -3.35:
            # ICT groups gums and tongue together; the lower oral surface is
            # given a separate tongue material using its neutral mesh region.
            polygon.material_index = slots["ICT Tongue"]
        else:
            polygon.material_index = source_slots.get(
                source_material, slots["ICT Skin"]
            )
    counts = Counter(
        obj.data.materials[polygon.material_index].name
        for polygon in obj.data.polygons
    )
    print("Assigned face materials:", dict(counts), flush=True)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.shading.color_type = "MATERIAL"


def bring_irises_forward(obj):
    """Expose the iris surfaces that sit just behind ICT's sclera shells."""
    shape_keys = obj.data.shape_keys
    if shape_keys is None:
        raise RuntimeError("ICT head must have shape keys before adjusting the irises")
    previous_offset = float(obj.get("ict_iris_surface_offset", 0.0))
    adjustment = IRIS_SURFACE_OFFSET - previous_offset
    if abs(adjustment) < 1e-8:
        return
    for start, end in IRIS_VERTEX_RANGES:
        if end > len(obj.data.vertices):
            raise RuntimeError("ICT iris vertex range exceeds the head topology")
        for key in shape_keys.key_blocks:
            for index in range(start, end):
                key.data[index].co.z += adjustment
    obj["ict_iris_surface_offset"] = IRIS_SURFACE_OFFSET


def import_neutral(path):
    vertices, faces, face_materials = read_obj(path)
    mesh = bpy.data.meshes.new("ICT FaceKit Mesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new("ICT FaceKit Head", mesh)
    bpy.context.collection.objects.link(obj)
    assign_face_materials(obj, vertices, face_materials)
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    return obj, vertices


def fit_similarity(source, target):
    """Return a 4x4 matrix mapping row-vector source points onto target points."""
    count = len(source)
    source_mean = [sum(point[i] for point in source) / count for i in range(3)]
    target_mean = [sum(point[i] for point in target) / count for i in range(3)]
    src = [[p[i] - source_mean[i] for i in range(3)] for p in source]
    dst = [[p[i] - target_mean[i] for i in range(3)] for p in target]

    # Small 3x3 SVD, using Blender's bundled numpy.
    import numpy as np
    src_array = np.asarray(src, dtype=float)
    dst_array = np.asarray(dst, dtype=float)
    u, singular, vt = np.linalg.svd(src_array.T @ dst_array)
    correction = np.eye(3)
    correction[2, 2] = 1.0 if np.linalg.det(u @ vt) >= 0 else -1.0
    rotation_row = u @ correction @ vt
    scale = float(np.sum(singular * np.diag(correction)) / np.sum(src_array * src_array))
    translation_row = np.asarray(target_mean) - np.asarray(source_mean) @ rotation_row * scale

    # Coordinates are converted to a Blender-friendly camera space: x right,
    # y up, and positive z toward the camera.
    convert = np.diag([2.0, -2.0, -2.0])
    convert_offset = np.asarray([-1.0, 1.0, 0.0])
    linear_col = convert @ (scale * rotation_row.T)
    translation_col = convert @ translation_row + convert_offset
    matrix = Matrix.Identity(4)
    for row in range(3):
        for col in range(3):
            matrix[row][col] = float(linear_col[row, col])
        matrix[row][3] = float(translation_col[row])
    return matrix


def shape_key_for_category(category, available):
    side = None
    root = category
    if category.endswith("Left"):
        root, side = category[:-4], "L"
    elif category.endswith("Right"):
        root, side = category[:-5], "R"
    candidates = []
    if side:
        candidates.append(f"{root}_{side}")
    elif category in {"browInnerUp", "cheekPuff"}:
        candidates.extend([f"{category}_L", f"{category}_R"])
    else:
        candidates.append(category)
    return [name for name in candidates if name in available]


def parse_args():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(args) != 3:
        raise SystemExit(
            "Expected: <landmarks.json> <ICT FaceXModel folder> <output.blend>"
        )
    return Path(args[0]).resolve(), Path(args[1]).resolve(), Path(args[2]).resolve()


def main():
    json_path, model_dir, blend_path = parse_args()
    neutral_path = model_dir / "generic_neutral_mesh.obj"
    if not neutral_path.is_file():
        raise SystemExit(f"Missing {neutral_path}; point to ICT-FaceKit/FaceXModel")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if not data.get("frames"):
        raise SystemExit(f"No frames in {json_path}")

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    head, neutral_vertices = import_neutral(neutral_path)
    if len(neutral_vertices) <= max(ICT_68):
        raise RuntimeError("ICT neutral mesh is missing vertices referenced by its 68-point map")

    head.shape_key_add(name="Basis")
    key_names = []
    for path in sorted(model_dir.glob("*.obj")):
        name = path.stem
        if name == "generic_neutral_mesh" or name.startswith("identity") or name.startswith("PupilDilate"):
            continue
        coords, _, _ = read_obj(path)
        if len(coords) != len(neutral_vertices):
            print(f"Skipping {path.name}: vertex count differs from neutral mesh")
            continue
        key = head.shape_key_add(name=name)
        for point, co in zip(key.data, coords):
            point.co = co
        key_names.append(name)
    available = set(key_names)
    if not available:
        raise SystemExit(f"No ICT expression OBJ files found in {model_dir}")
    bring_irises_forward(head)

    source_points = [neutral_vertices[index] for index in ICT_68]
    scene = bpy.context.scene
    scene.render.fps = max(1, round(float(data.get("fps", 30))))
    scene.render.resolution_x = int(data.get("width", 1080))
    scene.render.resolution_y = int(data.get("height", 1920))
    scene.render.resolution_percentage = 100
    scene.frame_start = 1
    scene.frame_end = len(data["frames"])

    last_pose = None
    for item in data["frames"]:
        frame_number = int(item["frame"]) + 1
        faces = item.get("faces", [])
        scores_by_face = item.get("blendshapes", [])
        if faces:
            face = faces[0]
            if len(face) < 478:
                raise RuntimeError(f"Frame {item['frame']} has fewer than 478 landmarks")
            target_points = []
            height_width = float(data.get("height", 1920)) / float(data.get("width", 1080))
            for landmark_index in range(68):
                point = face[MEDIAPIPE_68[landmark_index]]
                target_points.append((
                    float(point["x"]),
                    float(point["y"]) * height_width,
                    float(point["z"]),
                ))
            pose = fit_similarity(
                [source_points[i] for i in POSE_LANDMARKS],
                [target_points[i] for i in POSE_LANDMARKS],
            )
            last_pose = pose
        elif last_pose is not None:
            pose = last_pose
        else:
            pose = Matrix.Identity(4)

        location, rotation, scale = pose.decompose()
        head.location = location
        head.rotation_mode = "QUATERNION"
        head.rotation_quaternion = rotation
        head.scale = scale
        head.keyframe_insert(data_path="location", frame=frame_number)
        head.keyframe_insert(data_path="rotation_quaternion", frame=frame_number)
        head.keyframe_insert(data_path="scale", frame=frame_number)

        scores = scores_by_face[0] if scores_by_face else {}
        values = {name: 0.0 for name in available}
        for category, score in scores.items():
            for key_name in shape_key_for_category(category, available):
                values[key_name] = max(0.0, min(1.0, float(score)))
        for key_name, value in values.items():
            key = head.data.shape_keys.key_blocks[key_name]
            key.value = value
            key.keyframe_insert(data_path="value", frame=frame_number)

    camera_data = bpy.data.cameras.new("FaceKit Camera")
    camera = bpy.data.objects.new("FaceKit Camera", camera_data)
    bpy.context.collection.objects.link(camera)
    camera.location = (0.0, 0.0, 3.2)
    camera.rotation_euler = (0.0, 0.0, 0.0)
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = 2.4
    scene.camera = camera
    light_data = bpy.data.lights.new("FaceKit Softbox", type="AREA")
    light_data.energy = 800
    light_data.shape = "DISK"
    light_data.size = 4.0
    light = bpy.data.objects.new("FaceKit Softbox", light_data)
    bpy.context.collection.objects.link(light)
    light.location = (0.0, 0.0, 2.5)
    # Blender 4.2+ calls the engine BLENDER_EEVEE_NEXT; earlier builds use
    # BLENDER_EEVEE. Pick from the engines exposed by this Blender version.
    engines = {item.identifier for item in scene.render.bl_rna.properties["engine"].enum_items}
    if "BLENDER_EEVEE_NEXT" in engines:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    elif "BLENDER_EEVEE" in engines:
        scene.render.engine = "BLENDER_EEVEE"
    else:
        scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.image_settings.file_format = "PNG"
    scene.frame_set(1)
    bpy.ops.object.select_all(action="DESELECT")
    head.select_set(True)
    bpy.context.view_layer.objects.active = head

    blend_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"Saved {blend_path} with {len(key_names)} expression shape keys")


if __name__ == "__main__":
    main()
