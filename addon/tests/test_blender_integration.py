#!/usr/bin/env python3
"""Blender integration test for the SAM 3D extension.

Builds a MakeHuman style armature from the pose JSON's own bone hierarchy,
applies the pose with the extension's pose applier and checks the resulting
world rotations against the ones the retargeter produced.  It also applies the
52 ARKit blendshapes to a mesh with shape keys.

Run with:
    blender --background --factory-startup \
        --python addon/tests/test_blender_integration.py -- pose.json face.json
"""

from __future__ import annotations

import json
import pathlib
import sys

import bpy
from mathutils import Matrix, Quaternion

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "addon"))

import sam3d_blender  # noqa: E402
from sam3d_blender import face_applier, pose_applier, rigs  # noqa: E402

FAILURES: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        FAILURES.append(message)


def build_armature(parents: dict, names: list) -> bpy.types.Object:
    """Creates an armature whose bones all share the same rest orientation."""
    armature_data = bpy.data.armatures.new("SAM3DTestRig")
    obj = bpy.data.objects.new("SAM3DTestRig", armature_data)
    bpy.context.collection.objects.link(obj)

    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")

    length = 0.25
    depth_of: dict[str, int] = {}

    def depth_of_bone(name: str) -> int:
        if name in depth_of:
            return depth_of[name]
        parent = parents.get(name) or ""
        value = 0 if not parent else depth_of_bone(parent) + 1
        depth_of[name] = value
        return value

    edit_bones = armature_data.edit_bones
    for name in names:
        depth = depth_of_bone(name)
        bone = edit_bones.new(name)
        bone.head = (0.0, depth * length, 0.0)
        bone.tail = (0.0, (depth + 1) * length, 0.0)
        bone.use_connect = False

    for name in names:
        parent = parents.get(name) or ""
        if parent and parent in edit_bones:
            edit_bones[name].parent = edit_bones[parent]

    bpy.ops.object.mode_set(mode="OBJECT")
    return obj


def test_pose_application(pose_path: str) -> None:
    with open(pose_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    person = (data.get("people") or [data])[0]
    parents = person.get("bone_parents") or {}
    world_raw = person.get("bone_world_rotations") or {}

    names = [name for name in world_raw if name in rigs.MAKEHUMAN_BONES]
    check(len(names) >= 38, f"expected at least the body skeleton, got {len(names)} bones")

    armature = build_armature(parents, names)

    mapping = rigs.resolve("makehuman", names, [b.name for b in armature.pose.bones], "")
    check(len(mapping) == len(names), "every pose bone must map onto the rig")

    applied = pose_applier.apply_pose(armature, person, mapping)
    check(applied == len(names), f"expected {len(names)} bones to be driven, got {applied}")

    # The applied local rotations must reproduce the world rotations of the
    # retargeter when they are accumulated along the hierarchy.
    accumulated: dict[str, Matrix] = {}
    for pb in pose_applier._hierarchy_order(armature):
        if pb.name not in mapping:
            continue
        local = pb.rotation_quaternion.to_matrix()
        parent = pb.parent
        if parent is not None and parent.name in accumulated:
            world = accumulated[parent.name] @ local
        else:
            world = local
        accumulated[pb.name] = world

        expected = Quaternion(world_raw[mapping[pb.name]]).to_matrix()
        error = max(
            abs(world[row][col] - expected[row][col])
            for row in range(3)
            for col in range(3)
        )
        check(error < 1e-3, f"world rotation mismatch for {pb.name}: {error:.6f}")

    bpy.data.objects.remove(armature, do_unlink=True)


def test_face_application(face_path: str) -> None:
    with open(face_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    faces = data.get("faces") or []
    if not faces:
        check(False, "the face payload contains no faces")
        return

    scores = face_applier.scores_from_result(faces[0])
    check(len(scores) == 52, f"expected 52 blendshape scores, got {len(scores)}")

    mesh_data = bpy.data.meshes.new("SAM3DTestFace")
    mesh = bpy.data.objects.new("SAM3DTestFace", mesh_data)
    bpy.context.collection.objects.link(mesh)

    # Shape keys that use a different naming style than the ARKit names.
    key_names = {
        "jawOpen": "Jaw Open",
        "mouthSmileLeft": "Smile.L",
        "mouthSmileRight": "Smile.R",
        "eyeBlinkLeft": "Blink_L",
    }
    mesh.shape_key_add(name="Basis")
    for name in key_names.values():
        key = mesh.shape_key_add(name=name)
        # Blender 5.x creates shape keys with a value of 1.0.
        key.value = 0.0

    report = face_applier.apply_blendshapes(mesh, scores)
    check(report["matched"] == len(key_names), f"expected {len(key_names)} matches, got {report['matched']}")

    for arkit, key_name in key_names.items():
        block = mesh.data.shape_keys.key_blocks[key_name]
        expected = max(0.0, min(1.0, float(scores.get(arkit, 0.0))))
        check(
            abs(block.value - expected) < 1e-5,
            f"shape key {key_name} is {block.value}, expected {expected}",
        )

    bpy.data.objects.remove(mesh, do_unlink=True)


def main() -> int:
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    assets = pathlib.Path(__file__).resolve().parent / "assets"
    if len(args) < 2:
        # Fall back to the captured fixtures so the test runs without the
        # SAM 3D Body model bundle.
        args = [str(assets / "pose_fixture.json"), str(assets / "face_fixture.json")]

    # The extension must import cleanly inside Blender.
    check(hasattr(sam3d_blender, "register"), "the extension does not expose register()")

    test_pose_application(args[0])
    test_face_application(args[1])

    if FAILURES:
        for message in FAILURES:
            print("FAIL:", message)
        print(f"{len(FAILURES)} check(s) failed")
        return 1

    print("Blender integration test passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
