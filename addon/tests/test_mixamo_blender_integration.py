#!/usr/bin/env python3
"""Headless Blender integration test for the Mixamo rig preset.

The target fixtures were captured from MPFB2's Mixamo and Mixamo (unity
extensions) armatures.  This test rebuilds both rigs from their exact rest
data, applies a body-and-hands pose and checks every driven chord as well as
the elbow and knee bend axes.

Run with:
    blender --background --factory-startup \
        --python addon/tests/test_mixamo_blender_integration.py
"""

from __future__ import annotations

import copy
import json
import math
import pathlib
import sys

import bpy
from mathutils import Quaternion, Vector

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "addon"))

import sam3d_blender  # noqa: E402
from sam3d_blender import pose_applier, rigs  # noqa: E402

ASSETS = pathlib.Path(__file__).resolve().parent / "assets"
FAILURES: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        FAILURES.append(message)


def _pose_with_hands() -> dict:
    """Adds deterministic rotations for all five finger chains."""
    with open(ASSETS / "pose_fixture.json", "r", encoding="utf-8") as handle:
        pose = json.load(handle)

    pose = copy.deepcopy(pose)
    rotations = pose["bone_world_rotations"]
    parents = pose["bone_parents"]

    for side in ("L", "R"):
        for metacarpal in range(1, 5):
            parents[f"metacarpal{metacarpal}.{side}"] = f"wrist.{side}"

        sign = 1.0 if side == "L" else -1.0
        for finger in range(1, 6):
            previous = (
                f"wrist.{side}"
                if finger == 1
                else f"metacarpal{finger - 1}.{side}"
            )
            for segment in range(1, 4):
                name = f"finger{finger}-{segment}.{side}"
                angle = math.radians(sign * (finger * 5 + segment * 2))
                rotations[name] = [math.cos(angle / 2), math.sin(angle / 2), 0.0, 0.0]
                parents[name] = previous
                previous = name

    return pose


def _build_source_reference(pose: dict) -> bpy.types.Object:
    """Builds the MakeHuman reference and applies the source pose to it."""
    source = rigs.mixamo_source_rig_data()
    positions = source["positions"]

    armature_data = bpy.data.armatures.new("MakeHumanMixamoReference")
    obj = bpy.data.objects.new("MakeHumanMixamoReference", armature_data)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")

    for name, (head, tail) in positions.items():
        bone = armature_data.edit_bones.new(name)
        bone.head = head
        bone.tail = tail
        bone.use_connect = False

    parents = pose.get("bone_parents") or {}
    for name in positions:
        parent = parents.get(name) or ""
        if parent and parent in armature_data.edit_bones:
            armature_data.edit_bones[name].parent = armature_data.edit_bones[parent]

    bpy.ops.object.mode_set(mode="OBJECT")

    mapping = {
        name: name
        for name in positions
        if name in (pose.get("bone_world_rotations") or {})
    }
    pose_applier.apply_pose(obj, pose, mapping)
    bpy.context.view_layer.update()
    return obj


def _build_target(payload: dict) -> bpy.types.Object:
    """Builds a Mixamo armature from MPFB2's captured rest data."""
    armature_data = bpy.data.armatures.new(payload["armature_name"])
    obj = bpy.data.objects.new(payload["armature_name"], armature_data)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")

    for spec in payload["bones"]:
        bone = armature_data.edit_bones.new(spec["name"])
        bone.head = spec["head_local"]
        bone.tail = spec["tail_local"]
        bone.roll = spec["roll"]

    for spec in payload["bones"]:
        bone = armature_data.edit_bones[spec["name"]]
        parent = spec["parent"]
        if parent:
            bone.parent = armature_data.edit_bones[parent]
        bone.use_connect = spec["use_connect"]
        bone.use_inherit_rotation = spec["use_inherit_rotation"]

    bpy.ops.object.mode_set(mode="OBJECT")
    return obj


def _chain_vector(armature: bpy.types.Object, names: list[str]) -> Vector:
    total = Vector((0.0, 0.0, 0.0))
    for name in names:
        pose_bone = armature.pose.bones.get(name)
        if pose_bone is None:
            return Vector((0.0, 0.0, 0.0))
        total += pose_bone.tail - pose_bone.head
    return total


def _target_vector(armature: bpy.types.Object, name: str) -> Vector:
    pose_bone = armature.pose.bones[name]
    return pose_bone.tail - pose_bone.head


def _angle_degrees(first: Vector, second: Vector) -> float:
    return math.degrees(first.normalized().angle(second.normalized()))


def _axis_error_degrees(first: Vector, second: Vector) -> float:
    """Bend axes have no preferred sign, so compare both directions."""
    direct = _angle_degrees(first, second)
    flipped = _angle_degrees(first, -second)
    return min(direct, flipped)


def _matrix_error(got, expected) -> float:
    return max(
        abs(got[row][col] - expected[row][col])
        for row in range(3)
        for col in range(3)
    )


def _test_mixamo_rig(rig_name: str, payload: dict, pose: dict) -> None:
    expected_count = 52 if rig_name == "mixamo" else 64
    check(
        payload["bone_count"] == expected_count,
        f"{rig_name}: expected {expected_count} bones, got {payload['bone_count']}",
    )

    target_names = [spec["name"] for spec in payload["bones"]]
    check(
        set(rigs.MIXAMO_CORE_BONES).issubset(target_names),
        f"{rig_name}: the core Mixamo skeleton is incomplete",
    )

    # The fixtures deliberately cover the two different rest poses: MPFB's
    # Mixamo arms are horizontal, while the Unity extension uses an A-pose.
    left_arm = next(
        spec for spec in payload["bones"] if spec["name"] == "mixamorig:LeftArm"
    )
    arm_vector = Vector(left_arm["tail_local"]) - Vector(left_arm["head_local"])
    if rig_name == "mixamo":
        check(
            arm_vector.x > 0.2 and abs(arm_vector.z) < 0.05,
            "the Mixamo fixture is not in the horizontal T-pose",
        )
    else:
        check(
            arm_vector.x > 0.1 and arm_vector.z < -0.1,
            "the Mixamo Unity fixture is not in the A-pose",
        )

    reference = _build_source_reference(pose)
    target = _build_target(payload)

    mapping = rigs.resolve(
        "mixamo",
        rigs.MAKEHUMAN_BONES,
        target_names,
        "",
    )
    auto_mapping = rigs.resolve("auto", rigs.MAKEHUMAN_BONES, target_names, "")
    check(mapping == auto_mapping, f"{rig_name}: auto detection did not select Mixamo")
    check(
        set(mapping.values()) == set(rigs.MIXAMO_CORE_BONES),
        f"{rig_name}: the Mixamo mapping does not cover the core skeleton",
    )

    applied = pose_applier.apply_pose(
        target,
        pose,
        mapping,
        source_rig=rigs.mixamo_source_rig_data(),
    )
    bpy.context.view_layer.update()
    check(applied == 52, f"{rig_name}: expected 52 driven bones, got {applied}")

    # The Unity extension bones have no MakeHuman counterpart and must stay
    # at their rest rotation.
    extras = set(target_names) - set(rigs.MIXAMO_CORE_BONES)
    identity = Quaternion((1.0, 0.0, 0.0, 0.0))
    for name in extras:
        check(name not in mapping.values(), f"{rig_name}: {name} must stay unmapped")
        check(
            abs(target.pose.bones[name].rotation_quaternion.dot(identity)) > 0.999999,
            f"{rig_name}: {name} was moved unexpectedly",
        )

    depths = pose_applier._source_depths(pose)
    chains = pose_applier._source_chains(
        {"mapping": mapping, "depths": depths}
    )

    max_chord_error = 0.0
    for target_name, source_chain in sorted(chains.items()):
        if target_name == "mixamorig:Hips":
            # The root direction is a rig convention rather than an
            # anatomical direction, so it is verified as a global rotation.
            continue
        source_vector = _chain_vector(reference, source_chain)
        target_vector = _target_vector(target, target_name)
        check(
            source_vector.length > 1.0e-6 and target_vector.length > 1.0e-6,
            f"{rig_name}: degenerate chord for {target_name}",
        )
        if source_vector.length <= 1.0e-6 or target_vector.length <= 1.0e-6:
            continue
        error = _angle_degrees(source_vector, target_vector)
        max_chord_error = max(max_chord_error, error)
        check(
            error < 2.0,
            f"{rig_name}: chord error for {target_name} is {error:.3f} degrees",
        )

    # The hips/root delta is global and keeps the target's own rest frame.
    root_delta = pose_applier._world_rotations(pose)["root"]
    hips = target.pose.bones["mixamorig:Hips"]
    expected_hips = root_delta @ hips.bone.matrix_local.to_3x3()
    error = _matrix_error(hips.matrix.to_3x3(), expected_hips)
    check(error < 1.0e-4, f"{rig_name}: hips orientation error is {error:.6f}")

    bend_cases = (
        (
            "left elbow",
            ["upperarm01.L", "upperarm02.L"],
            "mixamorig:LeftArm",
            ["lowerarm01.L", "lowerarm02.L"],
            "mixamorig:LeftForeArm",
        ),
        (
            "right elbow",
            ["upperarm01.R", "upperarm02.R"],
            "mixamorig:RightArm",
            ["lowerarm01.R", "lowerarm02.R"],
            "mixamorig:RightForeArm",
        ),
        (
            "left knee",
            ["upperleg01.L", "upperleg02.L"],
            "mixamorig:LeftUpLeg",
            ["lowerleg01.L", "lowerleg02.L"],
            "mixamorig:LeftLeg",
        ),
        (
            "right knee",
            ["upperleg01.R", "upperleg02.R"],
            "mixamorig:RightUpLeg",
            ["lowerleg01.R", "lowerleg02.R"],
            "mixamorig:RightLeg",
        ),
    )
    for label, upper_source, upper_target, lower_source, lower_target in bend_cases:
        source_axis = _chain_vector(reference, upper_source).cross(
            _chain_vector(reference, lower_source)
        )
        target_axis = _target_vector(target, upper_target).cross(
            _target_vector(target, lower_target)
        )
        check(
            source_axis.length > 1.0e-6 and target_axis.length > 1.0e-6,
            f"{rig_name}: degenerate {label} bend axis",
        )
        if source_axis.length <= 1.0e-6 or target_axis.length <= 1.0e-6:
            continue
        error = _axis_error_degrees(source_axis, target_axis)
        check(
            error < 2.0,
            f"{rig_name}: {label} bend-axis error is {error:.3f} degrees",
        )

    # Assigning a Mixamo armature to the scene setting selects the preset.
    settings = bpy.context.scene.sam3d_pose
    old_preset = settings.rig_preset
    old_armature = settings.armature
    settings.rig_preset = "makehuman"
    settings.armature = target
    check(
        settings.rig_preset == "mixamo",
        f"{rig_name}: assigning the armature did not select the Mixamo preset",
    )
    settings.armature = old_armature
    settings.rig_preset = old_preset

    print(
        f"{rig_name}: {applied} core bones driven, "
        f"maximum chord error {max_chord_error:.4f} degrees"
    )

    bpy.data.objects.remove(reference, do_unlink=True)
    bpy.data.objects.remove(target, do_unlink=True)


def main() -> int:
    import addon_utils

    try:
        addon_utils.enable("sam3d_blender", default_set=True, persistent=False)
    except Exception as exc:  # noqa: BLE001
        check(False, f"enabling the extension failed: {exc}")

    with open(ASSETS / "mpfb2_mixamo_rigs.json", "r", encoding="utf-8") as handle:
        fixtures = json.load(handle)

    pose = _pose_with_hands()
    _test_mixamo_rig("mixamo", fixtures["mixamo"], pose)
    _test_mixamo_rig("mixamo_unity", fixtures["mixamo_unity"], pose)

    if FAILURES:
        for message in FAILURES:
            print("FAIL:", message)
        print(f"{len(FAILURES)} check(s) failed")
        return 1

    print("Mixamo Blender integration test passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
