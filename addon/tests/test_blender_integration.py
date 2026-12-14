#!/usr/bin/env python3
"""Blender integration test for the SAM 3D extension.

Builds a source-style armature from the pose JSON's own bone hierarchy,
applies the pose with the extension's pose applier and checks the resulting
world rotations against the ones the retargeter produced.  It also applies the
52 ARKit blendshapes to a mesh with shape keys.

The last section is an exhaustive A/B regression matrix: it loads the add-on
modules as they were before the pose refactor (``aec128c~1``) straight out of
git and drives every option combination on both a MakeHuman/MPFB-style rig and
a Rigify-style rig, comparing every pose matrix, rotation, location, mesh
minimum and keyframe - and every face shape key, f-curve and panel warning.
It is the guard that the batched-evaluation optimisation stays transparent.

Run with:
    blender --background --factory-startup \
        --python addon/tests/test_blender_integration.py -- pose.json face.json
"""

from __future__ import annotations

import copy
import json
import math
import os
import pathlib
import re
import sys
import tempfile

import bpy
from mathutils import Matrix, Quaternion, Vector

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "addon"))

import sam3d_blender  # noqa: E402
from sam3d_blender import face_applier, pose_applier, rigs  # noqa: E402

FAILURES: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        FAILURES.append(message)


def build_armature(parents: dict, names: list, roll_step: float = 0.0) -> bpy.types.Object:
    """Creates an armature whose bones follow the given hierarchy.

    `roll_step` rolls every bone by that many radians per level of the
    hierarchy, which gives the bones different rest orientations.
    """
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
        bone.roll = roll_step * depth
        bone.use_connect = False

    for name in names:
        parent = parents.get(name) or ""
        if parent and parent in edit_bones:
            edit_bones[name].parent = edit_bones[parent]

    bpy.ops.object.mode_set(mode="OBJECT")
    return obj


def _world_error(got: Matrix, expected: Matrix) -> float:
    return max(
        abs(got[row][col] - expected[row][col])
        for row in range(3)
        for col in range(3)
    )


def _identity_mapping(names) -> dict:
    """The identity map that drives a rig carrying the reference bone names.

    The reference source rig is not a preset of its own any more, but it
    is still the rig the retargeter's deltas describe; the tests build it to
    check the Rigify preset against it.
    """
    return {name: name for name in names}


def _default_source_rig() -> dict:
    """The reference source rig, which follows every posed chain chord.

    A target that keeps every source bone of an anatomical segment aims its
    bones at the chord of that segment - the same direction the single
    control of a Rigify rig follows.  The source data enables that prediction
    for every consumer, so the reference rig and Rigify use the same chains.
    """
    return dict(rigs.source_rig_data())


def test_pose_application(pose_path: str) -> None:
    with open(pose_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    person = (data.get("people") or [data])[0]
    parents = person.get("bone_parents") or {}
    world_raw = person.get("bone_world_rotations") or {}

    names = [name for name in world_raw if name in rigs.SOURCE_BONES]
    check(len(names) >= 38, f"expected at least the body skeleton, got {len(names)} bones")

    armature = build_armature(parents, names)

    mapping = _identity_mapping(names)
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
        error = _world_error(world, expected)
        check(error < 1e-3, f"world rotation mismatch for {pb.name}: {error:.6f}")

    bpy.data.objects.remove(armature, do_unlink=True)


def test_pose_application_with_rest_orientations(pose_path: str) -> None:
    """A rig whose bones rest in different orientations.

    The delta of the retargeter is a world frame rotation, so it goes on the
    left of the rest orientation: the bone has to end up in
    ``delta * rest`` and not in the delta itself.
    """
    with open(pose_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    person = (data.get("people") or [data])[0]
    parents = person.get("bone_parents") or {}
    world_raw = person.get("bone_world_rotations") or {}

    names = [name for name in world_raw if name in rigs.SOURCE_BONES]
    armature = build_armature(parents, names, roll_step=0.25)

    mapping = _identity_mapping(names)
    pose_applier.apply_pose(armature, person, mapping)
    bpy.context.view_layer.update()

    for pb in pose_applier._hierarchy_order(armature):
        if pb.name not in mapping:
            continue
        delta = Quaternion(world_raw[pb.name]).to_matrix()
        rest = pb.bone.matrix_local.to_3x3()
        expected = delta @ rest
        error = _world_error(pb.matrix.to_3x3(), expected)
        check(error < 1e-3, f"world orientation mismatch for {pb.name}: {error:.6f}")

    bpy.data.objects.remove(armature, do_unlink=True)


def test_pose_application_with_source_rig(pose_path: str) -> None:
    """The source rig supplies direction, but not its axial roll.

    The delta is relative to the rest orientation of the source bone.  The
    target bone follows the source chain's direction, while the roll around
    that direction remains the target rig's convention.  Copying the source
    roll would twist the mesh around joints such as the shoulder.
    """
    with open(pose_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    person = (data.get("people") or [data])[0]
    parents = person.get("bone_parents") or {}
    world_raw = person.get("bone_world_rotations") or {}

    names = [name for name in world_raw if name in rigs.SOURCE_BONES]
    armature = build_armature(parents, names, roll_step=0.25)

    # A source rig that rests in the same bones, twisted around their own
    # axis.  The twist must not leak into the target rig.
    orientations = {}
    positions = {}
    for bone in armature.data.bones:
        rest = bone.matrix_local.to_3x3()
        axis = rest @ Vector((0.0, 1.0, 0.0))
        orientations[bone.name] = tuple(
            Quaternion(axis, 0.4) @ rest.to_quaternion()
        )
        positions[bone.name] = (
            tuple(bone.head_local),
            tuple(bone.tail_local),
        )

    mapping = _identity_mapping(names)
    source_rig = {"orientations": orientations, "positions": positions}

    pose_applier.apply_pose(armature, person, mapping, source_rig=source_rig)
    bpy.context.view_layer.update()

    for pb in pose_applier._hierarchy_order(armature):
        if pb.name not in mapping:
            continue
        delta = Quaternion(world_raw[pb.name]).to_matrix()
        target_rest = pb.bone.matrix_local.to_3x3()
        expected = delta @ target_rest
        error = _world_error(pb.matrix.to_3x3(), expected)
        check(error < 1e-3, f"world orientation mismatch for {pb.name}: {error:.6f}")

    bpy.data.objects.remove(armature, do_unlink=True)


def _direction_joint_coords(chains) -> list:
    """Builds a joint array whose chains point at the given directions.

    `chains` is a sequence of ``(joint_indices, direction_vectors)``.  The
    first joint of every chain sits at the origin and every following joint
    is the sum of the preceding vectors, so the joint pairs of one chain
    describe a consistent segment.  The vectors are in the source frame
    and the array is written in the engine's mirrored MHR frame.
    """
    joints = [0.0] * (127 * 3)

    def to_mhr(vector):
        x, y, z = vector
        return (x, -z, y)

    def place(index, point):
        joints[index * 3:index * 3 + 3] = list(point)

    for indices, vectors in chains:
        point = (0.0, 0.0, 0.0)
        place(indices[0], point)
        for index, vector in zip(indices[1:], vectors):
            step = to_mhr(vector)
            point = tuple(a + b for a, b in zip(point, step))
            place(index, point)
    return joints


def _toe_directions(pose: dict) -> dict:
    """The direction every toe is given: its emitted rotation on the source chord.

    MHR has no toe-tip joint, so the retargeter emits the ball joint's
    rotation for ``toe2-1`` instead of a joint pair.  The applier turns the
    source toe rest chord with that rotation.
    """
    rotations = pose.get("bone_world_rotations") or {}
    positions = rigs.source_rig_data().get("positions") or {}
    directions = {}
    for name in ("toe2-1.L", "toe2-1.R"):
        quat = rotations.get(name)
        if quat is None or name not in positions:
            continue
        head, tail = positions[name]
        chord = (Vector(tail) - Vector(head)).normalized()
        directions[name] = Quaternion(quat).to_matrix() @ chord
    return directions


def test_distal_directions(pose_path: str) -> None:
    """The foot, toe and wrist follow the exact MHR segment directions.

    A delta is relative to the neutral orientation of one MHR joint.  It
    cannot describe the foot, whose chord runs over four joints, and it is
    applied to a source rest chord that is not the neutral direction of
    its joint either.  The exact joint coordinates therefore have to drive
    those bones, and both rigs have to agree on the result.  The toe has no
    joint pair of its own, so it follows the ball joint's rotation on the
    source toe chord instead.
    """
    with open(pose_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    base = (data.get("people") or [data])[0]
    pose = _extreme_pose(base)

    # A pose in which every distal segment points somewhere else than its
    # rest chord, so the deltas alone would leave the bones behind.
    joints = _direction_joint_coords((
        ((2, 3, 4, 8),
         ((0.2, 0.1, 0.97), (-0.3, 0.4, 0.86), (0.5, -0.5, 0.7))),
        ((18, 19, 20, 24),
         ((-0.2, 0.3, 0.93), (0.4, -0.2, 0.89), (-0.4, 0.6, 0.7))),
        ((74, 75, 76, 78, 88),
         ((0.1, 0.2, 0.97), (0.3, -0.1, 0.95),
          (0.0, 0.4, 0.9), (0.6, 0.2, -0.77))),
        ((38, 39, 40, 42, 52),
         ((0.1, -0.2, 0.97), (-0.3, 0.1, 0.95),
          (0.1, -0.4, 0.9), (-0.6, 0.2, -0.77))),
    ))
    pose["source_joint_coords"] = joints
    expected = rigs.source_directions(joints)
    expected.update(_toe_directions(pose))

    positions = _reference_positions()
    reference = _reference_rig(pose, positions)
    rigify = _rigify_rig(positions)

    try:
        reference_names = [bone.name for bone in reference.pose.bones]
        rigify_names = [bone.name for bone in rigify.pose.bones]

        reference_mapping = _identity_mapping(reference_names)
        rigify_mapping = rigs.resolve("rigify", rigs.SOURCE_BONES, rigify_names, "")

        pose_applier.apply_pose(
            reference, pose, reference_mapping,
            source_rig=_default_source_rig(),
        )
        pose_applier.apply_pose(
            rigify, pose, rigify_mapping,
            source_rig=rigs.source_rig_data(),
        )
        bpy.context.view_layer.update()

        checks = (
            (reference, "foot.L", "foot.L"),
            (reference, "toe2-1.L", "toe2-1.L"),
            (reference, "wrist.L", "wrist.L"),
            (rigify, "foot_fk.L", "foot.L"),
            (rigify, "toe_fk.L", "toe2-1.L"),
            (rigify, "hand_fk.L", "wrist.L"),
        )
        worst = 0.0
        for armature, target, source in checks:
            pose_bone = armature.pose.bones.get(target)
            check(pose_bone is not None, f"the rig has no {target} bone")
            if pose_bone is None:
                continue
            vector = pose_bone.tail - pose_bone.head
            error = _angle_degrees(vector, Vector(expected[source]))
            worst = max(worst, error)
            check(
                error < 0.01,
                f"{target} is {error:.3f} degrees away from the exact "
                f"{source} direction",
            )

        # The reference rig and Rigify have to land on the same distal
        # directions.
        for label, sources in (
            ("foot", ("foot.L",)),
            ("toe", ("toe2-1.L",)),
            ("wrist", ("wrist.L",)),
        ):
            reference_vector = _chain_vector(reference, sources)
            for target_name, armature, targets in (
                ("rigify", rigify, ("foot_fk.L",) if label == "foot"
                 else ("toe_fk.L",) if label == "toe" else ("hand_fk.L",)),
            ):
                target_vector = _chain_vector(armature, targets)
                error = _angle_degrees(reference_vector, target_vector)
                worst = max(worst, error)
                check(
                    error < CROSS_RIG_TOLERANCE,
                    f"the {label} direction of {target_name} is {error:.3f} "
                    f"degrees away from the reference",
                )

        print(f"distal directions: maximum error {worst:.4f} degrees")
    finally:
        for armature in (reference, rigify):
            bpy.data.objects.remove(armature, do_unlink=True)


# The MHR joints behind every source finger phalanx: head then tail.  The
# third joint of the green keypoint overlay is the metacarpophalangeal joint,
# the first is the distal interphalangeal joint and the tip is the next joint
# of the chain.  The numbering is the one of ``default_rig_retargeter.cpp``.
_FINGER_JOINTS = {
    (1, "L"): (97, 98, 99, 100),
    (2, "L"): (92, 93, 94, 95),
    (3, "L"): (88, 89, 90, 91),
    (4, "L"): (84, 85, 86, 87),
    (5, "L"): (80, 81, 82, 83),
    (1, "R"): (61, 62, 63, 64),
    (2, "R"): (56, 57, 58, 59),
    (3, "R"): (52, 53, 54, 55),
    (4, "R"): (48, 49, 50, 51),
    (5, "R"): (44, 45, 46, 47),
}


def _finger_joint_coords() -> list:
    """Joint coordinates in which every finger is extended and spread."""
    chains = []
    for (finger, side), indices in _FINGER_JOINTS.items():
        sign = 1.0 if side == "L" else -1.0
        chains.append((
            indices,
            (
                (0.15 * (finger - 3), 0.10 * sign, 0.98),
                (0.25 * (finger - 3), -0.15 * sign, 0.90),
                (0.35 * (finger - 3), 0.20 * sign, 0.80),
            ),
        ))
    return _direction_joint_coords(chains)


def test_finger_directions(pose_path: str) -> None:
    """Every finger phalanx follows its exact MHR joint chain.

    A finger bone spans one MHR joint of a finger to the next, but the rest
    chord of the source hand is not that direction.  The delta alone
    therefore curls an extended hand inwards; the exact joint coordinates
    have to aim every phalanx.
    """
    with open(pose_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    base = (data.get("people") or [data])[0]
    pose = _extreme_pose(base)
    joints = _finger_joint_coords()
    pose["source_joint_coords"] = joints
    expected = rigs.source_directions(joints)

    positions = _reference_positions()
    reference = _reference_rig(pose, positions)
    rigify = _rigify_rig(positions)

    try:
        reference_mapping = _identity_mapping(
            [bone.name for bone in reference.pose.bones]
        )
        rigify_mapping = rigs.resolve(
            "rigify", rigs.SOURCE_BONES,
            [bone.name for bone in rigify.pose.bones], "",
        )

        pose_applier.apply_pose(
            reference, pose, reference_mapping,
            source_rig=_default_source_rig(),
        )
        pose_applier.apply_pose(
            rigify, pose, rigify_mapping,
            source_rig=rigs.source_rig_data(),
        )
        bpy.context.view_layer.update()

        worst = 0.0
        for source, source_chain, rigify_chain in _finger_segments():
            check(source in expected, f"the exact direction of {source} is missing")
            direction = Vector(expected.get(source, (0.0, 1.0, 0.0)))
            for label, armature, names in (
                ("reference", reference, source_chain),
                ("rigify", rigify, rigify_chain),
            ):
                error = _angle_degrees(_chain_vector(armature, names), direction)
                worst = max(worst, error)
                check(
                    error < 0.01,
                    f"{label} {names[0]} is {error:.3f} degrees away from "
                    f"the exact {source} direction",
                )

        # Both rigs have to agree on every finger.
        for source, source_chain, rigify_chain in _finger_segments():
            reference_vector = _chain_vector(reference, source_chain)
            for label, armature, names in (
                ("rigify", rigify, rigify_chain),
            ):
                error = _angle_degrees(
                    reference_vector, _chain_vector(armature, names)
                )
                worst = max(worst, error)
                check(
                    error < CROSS_RIG_TOLERANCE,
                    f"{label} {names[0]} is {error:.3f} degrees away from "
                    "the reference finger",
                )

        print(f"finger directions: maximum error {worst:.4f} degrees")
    finally:
        for armature in (reference, rigify):
            bpy.data.objects.remove(armature, do_unlink=True)


def _pose_snapshot(armature, names) -> dict:
    """The world direction, head, tail and lateral axis of every named bone."""
    bpy.context.view_layer.update()
    snapshot = {}
    for name in names:
        pb = armature.pose.bones.get(name)
        if pb is None:
            continue
        direction = pb.tail - pb.head
        if direction.length > 1.0e-9:
            direction.normalize()
        lateral = pb.matrix.to_3x3() @ Vector((1.0, 0.0, 0.0))
        snapshot[name] = (
            direction, pb.head.copy(), pb.tail.copy(), lateral.normalized()
        )
    return snapshot


def _flatten_threshold(source: str) -> float:
    """The planting threshold of the source bone a target is driven by.

    The threshold belongs to the source limb, not the target name: a target
    name cannot be used to tell a foot from a hand, because the target rig
    names its controls however it likes.
    """
    return (
        rigs.FOOT_FLOOR_THRESHOLD
        if source.startswith("foot")
        else rigs.HAND_FLOOR_THRESHOLD
    )


def _pose_floor(snapshot: dict, targets) -> float:
    """The lowest contact height of the posed limbs in the snapshot.

    The floor of a pose is its own lowest hand or foot, not the rest floor of
    the rig: a wheel pose or a side plank rests on the mat while the pelvis
    stays near its standing height.
    """
    values = [snapshot[name][1].z for name in targets if name in snapshot]
    return min(values) if values else 0.0


def _grounded(name, snapshot: dict, floor: float, threshold: float) -> bool:
    """Whether a bone in the snapshot rests within its threshold of the floor."""
    return snapshot[name][1].z <= floor + threshold


def _pitch(direction: Vector) -> float:
    """The angle of a bone's forward axis above the world XY plane, in degrees."""
    d = direction.normalized()
    return math.degrees(math.atan2(d.z, math.hypot(d.x, d.y)))


def _bank(lateral: Vector) -> float:
    """The angle of a bone's lateral axis out of the world XY plane, in degrees."""
    return math.degrees(math.asin(max(-1.0, min(1.0, lateral.z))))


def _posed_palm(armature, hand_name, index_name, pinky_name, thumb_name):
    """The geometric palm normal of a posed hand, or None."""
    hand = armature.pose.bones.get(hand_name)
    index = armature.pose.bones.get(index_name)
    pinky = armature.pose.bones.get(pinky_name)
    thumb = armature.pose.bones.get(thumb_name)
    if hand is None or index is None or pinky is None:
        return None
    thumb_direction = None
    if thumb is not None:
        thumb_direction = tuple(thumb.tail - thumb.head)
    normal = rigs.palm_normal(
        tuple(hand.tail - hand.head),
        tuple(index.head),
        tuple(pinky.head),
        thumb_direction,
    )
    return Vector(normal) if normal is not None else None


def _mapped_target(mapping: dict, source: str):
    """The first target a source maps onto, or None."""
    value = mapping.get(source)
    if isinstance(value, str):
        return value
    return value[0] if value else None


def test_flatten_to_floor(pose_path: str) -> None:
    """The hand and foot toggles level their own limbs, alone or together.

    The flattening pass has to do several things at once: find the floor of
    the pose (its lowest hand/foot contact, not the rest floor of the rig),
    keep the pitch the feet have in the rest pose - a foot control points down
    at the ball while its sole is flat - lay the hands and fingers horizontal
    with the palm down, level the toes/fingers of a grounded limb, and leave
    an airborne limb exactly as the retargeter posed it.  The hands toggle and
    the feet toggle must each do only their own half; the parents of a leveled
    bone - the shin of a foot, the forearm and shoulder of a hand - must not
    move.
    """
    # -- a small rig with one planted and one airborne limb per pair ------
    bones = {
        "root": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.1)),
        "shin.L": ((0.2, 0.0, 0.6), (0.2, 0.0, 0.12)),
        "foot_fk.L": ((0.2, 0.0, 0.12), (0.35, 0.0, 0.02)),
        "toe_fk.L": ((0.35, 0.0, 0.02), (0.45, 0.0, 0.02)),
        "shin.R": ((-0.2, 0.0, 0.6), (-0.2, 0.0, 0.5)),
        "foot_fk.R": ((-0.2, 0.0, 0.5), (-0.35, 0.0, 0.4)),
        "toe_fk.R": ((-0.35, 0.0, 0.4), (-0.45, 0.0, 0.4)),
        "forearm.L": ((0.5, 0.0, 0.6), (0.5, 0.0, 0.1)),
        "hand_fk.L": ((0.5, 0.0, 0.1), (0.62, 0.0, 0.03)),
        "f_index.01.L": ((0.62, 0.0, 0.03), (0.72, 0.0, -0.03)),
        "f_pinky.01.L": ((0.62, 0.06, 0.03), (0.68, 0.12, -0.01)),
        "thumb.01.L": ((0.60, -0.05, 0.06), (0.55, -0.09, 0.01)),
        "forearm.R": ((-0.5, 0.0, 0.6), (-0.5, 0.0, 0.5)),
        "hand_fk.R": ((-0.5, 0.0, 0.5), (-0.62, 0.0, 0.42)),
    }
    parents = {
        "root": "",
        "shin.L": "root", "foot_fk.L": "shin.L", "toe_fk.L": "foot_fk.L",
        "shin.R": "root", "foot_fk.R": "shin.R", "toe_fk.R": "foot_fk.R",
        "forearm.L": "root", "hand_fk.L": "forearm.L",
        "f_index.01.L": "hand_fk.L", "f_pinky.01.L": "hand_fk.L",
        "thumb.01.L": "hand_fk.L",
        "forearm.R": "root", "hand_fk.R": "forearm.R",
    }
    mapping = {
        "foot.L": "foot_fk.L",
        "foot.R": "foot_fk.R",
        "toe2-1.L": "toe_fk.L",
        "toe2-1.R": "toe_fk.R",
        "wrist.L": "hand_fk.L",
        "wrist.R": "hand_fk.R",
        "finger1-1.L": "thumb.01.L",
        "finger2-1.L": "f_index.01.L",
        "finger5-1.L": "f_pinky.01.L",
    }
    pose = {
        "bone_world_rotations": {name: [1.0, 0.0, 0.0, 0.0] for name in mapping},
        "bone_parents": {name: "" for name in mapping},
    }
    # Pitch every grounded limb away from the orientation flattening restores,
    # so the pass has real work to do on the contact and its toe/finger.
    for name, degrees in (
        ("foot.L", 25.0), ("toe2-1.L", 20.0),
        ("wrist.L", -20.0), ("finger2-1.L", 25.0),
        ("finger5-1.L", 25.0), ("finger1-1.L", 15.0),
    ):
        rotation = Quaternion((0.0, 1.0, 0.0), math.radians(degrees))
        pose["bone_world_rotations"][name] = [
            rotation.w, rotation.x, rotation.y, rotation.z
        ]

    rig = build_rig("SAM3DFlatten", bones, parents)
    contacts = ("foot_fk.L", "foot_fk.R", "hand_fk.L", "hand_fk.R")
    names = contacts + ("toe_fk.L", "toe_fk.R",
                        "f_index.01.L", "f_pinky.01.L", "thumb.01.L",
                        "shin.L", "shin.R", "forearm.L", "forearm.R")
    try:
        # Both toggles off must be byte-for-byte repeatable: applying the pose
        # twice without flattening gives the same result.
        pose_applier.apply_pose(rig, pose, mapping)
        default = _pose_snapshot(rig, names)
        default_palm = _posed_palm(
            rig, "hand_fk.L", "f_index.01.L", "f_pinky.01.L", "thumb.01.L"
        )
        pose_applier.apply_pose(rig, pose, mapping)
        again = _pose_snapshot(rig, names)
        for name in names:
            check(
                _angle_degrees(default[name][0], again[name][0]) < 1.0e-9,
                f"the default pose of {name} is not repeatable",
            )

        # Each toggle levels only its own kind of limb; together they do both.
        pose_applier.apply_pose(rig, pose, mapping, flatten_feet_to_floor=True)
        feet_only = _pose_snapshot(rig, names)
        feet_palm = _posed_palm(
            rig, "hand_fk.L", "f_index.01.L", "f_pinky.01.L", "thumb.01.L"
        )
        pose_applier.apply_pose(rig, pose, mapping, flatten_hands_to_floor=True)
        hands_only = _pose_snapshot(rig, names)
        hands_palm = _posed_palm(
            rig, "hand_fk.L", "f_index.01.L", "f_pinky.01.L", "thumb.01.L"
        )
        pose_applier.apply_pose(
            rig, pose, mapping,
            flatten_hands_to_floor=True, flatten_feet_to_floor=True,
        )
        flattened = _pose_snapshot(rig, names)
        both_palm = _posed_palm(
            rig, "hand_fk.L", "f_index.01.L", "f_pinky.01.L", "thumb.01.L"
        )

        floor = _pose_floor(default, contacts)
        check(abs(floor - 0.1) < 1.0e-6, f"unexpected pose floor {floor}")

        def rest_pitch(name):
            bone = rig.data.bones[name]
            return _pitch(bone.tail_local - bone.head_local)

        def check_unchanged(name, snapshot, label):
            check(
                _angle_degrees(default[name][0], snapshot[name][0]) < 1.0e-9,
                f"the {label} pass disturbed {name}",
            )
            check(
                (snapshot[name][1] - default[name][1]).length < 1.0e-9,
                f"the {label} pass moved {name}",
            )

        # Flatten feet alone: the feet and toes take their rest sole pitch,
        # while the hands and fingers keep the predicted pose untouched.
        for name in ("foot_fk.L", "toe_fk.L"):
            check(
                abs(_pitch(feet_only[name][0]) - rest_pitch(name)) < 1.0e-3,
                f"the feet-only pass left {name} at pitch "
                f"{_pitch(feet_only[name][0]):.3f}, expected "
                f"{rest_pitch(name):.3f}",
            )
            check(
                abs(_bank(feet_only[name][3])) < 1.0e-3,
                f"the feet-only pass banked {name}",
            )
        for name in ("hand_fk.L", "f_index.01.L", "f_pinky.01.L", "thumb.01.L"):
            check_unchanged(name, feet_only, "feet-only")
        check(
            default_palm is not None and feet_palm is not None
            and _angle_degrees(default_palm, feet_palm) < 1.0e-6,
            "the feet-only pass changed the palm orientation",
        )

        # Flatten hands alone: the hands and fingers lie palm down, while the
        # feet and toes keep the predicted pose untouched.
        for name in ("hand_fk.L", "f_index.01.L", "f_pinky.01.L", "thumb.01.L"):
            check(
                abs(_pitch(hands_only[name][0])) < 1.0e-3,
                f"the hands-only pass left {name} at pitch "
                f"{_pitch(hands_only[name][0]):.3f}, expected 0",
            )
        check(
            hands_palm is not None
            and hands_palm.dot(Vector((0.0, 0.0, -1.0))) > 0.99,
            f"the hands-only pass left the palm on its edge: {hands_palm}",
        )
        for name in ("foot_fk.L", "toe_fk.L"):
            check_unchanged(name, hands_only, "hands-only")

        # With both toggles on the feet keep their rest pitch (the flat sole,
        # no sideways bank) and the hands lie palm down.
        for name in ("foot_fk.L", "toe_fk.L"):
            check(
                _grounded(name, default, floor, rigs.FOOT_FLOOR_THRESHOLD),
                f"the test rig's {name} is not planted",
            )
            check(
                abs(_pitch(default[name][0]) - rest_pitch(name)) > 1.0e-3,
                f"the default pose of {name} already has the expected pitch",
            )
            check(
                abs(_pitch(flattened[name][0]) - rest_pitch(name)) < 1.0e-3,
                f"{name} has pitch {_pitch(flattened[name][0]):.3f}, "
                f"expected {rest_pitch(name):.3f}",
            )
            check(
                abs(_bank(flattened[name][3])) < 1.0e-3,
                f"{name} banked its lateral axis: "
                f"{_bank(flattened[name][3]):.6f}°",
            )

        # The hands and fingers lie horizontal with the palm straight down,
        # not standing on their pinky edge.
        check(
            _grounded("hand_fk.L", default, floor, rigs.HAND_FLOOR_THRESHOLD),
            "the test rig's hand_fk.L is not planted",
        )
        for name in ("hand_fk.L", "f_index.01.L", "f_pinky.01.L", "thumb.01.L"):
            check(
                abs(_pitch(default[name][0])) > 1.0e-3,
                f"the default pose of {name} is already level",
            )
            check(
                abs(_pitch(flattened[name][0])) < 1.0e-3,
                f"{name} has pitch {_pitch(flattened[name][0]):.3f}, expected 0",
            )
        check(both_palm is not None, "the grounded hand has no palm normal")
        if both_palm is not None:
            check(
                both_palm.dot(Vector((0.0, 0.0, -1.0))) > 0.99,
                f"the grounded hand rests on its edge, palm normal {both_palm}",
            )
        for name in ("hand_fk.L", "foot_fk.L"):
            before_heading = Vector((default[name][0].x, default[name][0].y, 0.0))
            after_heading = Vector((flattened[name][0].x, flattened[name][0].y, 0.0))
            check(
                before_heading.length > 1.0e-6
                and after_heading.length > 1.0e-6
                and _angle_degrees(before_heading, after_heading) < 1.0e-2,
                f"{name} changed its heading while flattening by "
                f"{_angle_degrees(before_heading, after_heading):.6f}°",
            )

        # The foot pitches down to its flat sole instead of hovering at the
        # ankle height, and the toe lies flat.
        check(
            flattened["foot_fk.L"][2].z < flattened["foot_fk.L"][1].z - 0.01,
            "the grounded foot was kept horizontal instead of pitching down",
        )
        check(
            abs(flattened["toe_fk.L"][2].z - flattened["toe_fk.L"][1].z) < 1.0e-6,
            "the grounded toe is not flat",
        )

        # The airborne foot, its toe and the airborne hand are untouched by
        # either toggle, alone or together.
        for name, threshold in (
            ("foot_fk.R", rigs.FOOT_FLOOR_THRESHOLD),
            ("toe_fk.R", rigs.FOOT_FLOOR_THRESHOLD),
            ("hand_fk.R", rigs.HAND_FLOOR_THRESHOLD),
        ):
            check(
                not _grounded(name, default, floor, threshold),
                f"the test rig's {name} is not airborne",
            )
            for snapshot, label in (
                (feet_only, "feet-only"),
                (hands_only, "hands-only"),
                (flattened, "combined"),
            ):
                check(
                    _angle_degrees(default[name][0], snapshot[name][0]) < 1.0e-6,
                    f"the airborne {name} was disturbed by the {label} pass: "
                    f"{default[name][0]} -> {snapshot[name][0]}",
                )
                check(
                    (snapshot[name][1] - default[name][1]).length < 1.0e-6,
                    f"the airborne {name} moved in the {label} pass",
                )
                check(
                    abs(_bank(snapshot[name][3]) - _bank(default[name][3])) < 1.0e-6,
                    f"the airborne {name} banked in the {label} pass",
                )

        for name in ("shin.L", "shin.R", "forearm.L", "forearm.R"):
            for snapshot, label in (
                (feet_only, "feet-only"),
                (hands_only, "hands-only"),
                (flattened, "combined"),
            ):
                check(
                    _angle_degrees(default[name][0], snapshot[name][0]) < 1.0e-9,
                    f"the parent {name} was disturbed by the {label} pass",
                )
    finally:
        bpy.data.objects.remove(rig, do_unlink=True)

    # -- the same pass on the reference rig and Rigify with a real pose ---
    with open(pose_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    base = (data.get("people") or [data])[0]
    pose = _extreme_pose(base)
    positions = _reference_positions()

    reference = _reference_rig(pose, positions)
    rigify = _rigify_rig(positions)

    try:
        rigs_to_check = (
            (
                "reference", reference, "reference",
                _default_source_rig(),
                ("foot.L", "foot.R", "wrist.L", "wrist.R"),
            ),
            (
                "rigify", rigify, "rigify",
                rigs.source_rig_data(),
                ("foot.L", "foot.R", "wrist.L", "wrist.R"),
            ),
        )
        leveled = 0
        for label, armature, preset, source_rig, sources in rigs_to_check:
            names_here = [bone.name for bone in armature.pose.bones]
            if preset == "reference":
                mapping = _identity_mapping(
                    [name for name in names_here if name in rigs.SOURCE_BONES]
                )
            else:
                mapping = rigs.resolve(
                    preset, rigs.SOURCE_BONES, names_here, ""
                )
            targets = {}
            for source in sources:
                value = mapping.get(source)
                if isinstance(value, str):
                    targets[source] = (value,)
                elif value:
                    targets[source] = tuple(value)
                else:
                    targets[source] = ()

            # The toes/fingers of a grounded limb.  The reference rig names
            # its bones like the sources; Rigify uses its controls.
            toes = {}
            for foot, toe in (("foot.L", "toe2-1.L"), ("foot.R", "toe2-1.R")):
                value = mapping.get(toe)
                group = (value,) if isinstance(value, str) else tuple(value or ())
                toes[foot] = tuple(
                    name for name in group
                    if armature.pose.bones.get(name) is not None
                )
            fingers = {"L": [], "R": []}
            for source_name, value in mapping.items():
                if not source_name.startswith("finger"):
                    continue
                side = source_name[-1] if source_name[-1:] in ("L", "R") else ""
                if side not in fingers:
                    continue
                group = (value,) if isinstance(value, str) else tuple(value or ())
                fingers[side].extend(
                    name for name in group
                    if armature.pose.bones.get(name) is not None
                )

            check(
                all(targets[source] for source in sources),
                f"the {label} rig does not map every hand and foot",
            )
            if not all(targets[source] for source in sources):
                continue

            contact_names = [name for group in targets.values() for name in group]
            all_names = contact_names + [
                name for group in toes.values() for name in group
            ] + [name for group in fingers.values() for name in group]

            pose_applier.apply_pose(
                armature, pose, mapping, source_rig=source_rig,
            )
            default = _pose_snapshot(armature, all_names)
            pose_applier.apply_pose(
                armature, pose, mapping, source_rig=source_rig,
                flatten_feet_to_floor=True,
            )
            feet_only = _pose_snapshot(armature, all_names)
            pose_applier.apply_pose(
                armature, pose, mapping, source_rig=source_rig,
                flatten_hands_to_floor=True,
            )
            hands_only = _pose_snapshot(armature, all_names)
            pose_applier.apply_pose(
                armature, pose, mapping, source_rig=source_rig,
                flatten_hands_to_floor=True, flatten_feet_to_floor=True,
            )
            flattened = _pose_snapshot(armature, all_names)

            def rest_pitch(name):
                bone = armature.data.bones[name]
                return _pitch(bone.tail_local - bone.head_local)

            floor = _pose_floor(default, contact_names)

            def check_state(snapshot, label, enabled):
                """Assert one toggle state: selected grounded limbs level,
                everything else keeps the default pose."""
                nonlocal leveled
                for source, group in targets.items():
                    foot = source.startswith("foot")
                    selected = (
                        enabled == "both"
                        or (enabled == "feet" and foot)
                        or (enabled == "hands" and not foot)
                    )
                    grounded = any(
                        _grounded(
                            target, default, floor,
                            _flatten_threshold(source),
                        )
                        for target in group
                    )
                    if grounded and enabled == "both":
                        leveled += 1
                    for target in group:
                        if grounded and selected:
                            expected = rest_pitch(target) if foot else 0.0
                            check(
                                abs(
                                    _pitch(snapshot[target][0]) - expected
                                ) < 1.0e-3,
                                f"the {label} {source} target {target} has "
                                f"pitch {_pitch(snapshot[target][0]):.3f}, "
                                f"expected {expected:.3f}",
                            )
                            if foot:
                                check(
                                    abs(_bank(snapshot[target][3])) < 1.0e-3,
                                    f"the {label} {source} target {target} "
                                    "banked",
                                )
                            else:
                                check(
                                    abs(
                                        snapshot[target][2].z
                                        - snapshot[target][1].z
                                    ) < 1.0e-4,
                                    f"the {label} hand {target} is not flat",
                                )
                                side = source[-1]
                                palm = _posed_palm(
                                    armature, target,
                                    _mapped_target(mapping, f"finger2-1.{side}"),
                                    _mapped_target(mapping, f"finger5-1.{side}"),
                                    _mapped_target(mapping, f"finger1-1.{side}"),
                                )
                                check(
                                    palm is not None
                                    and palm.dot(Vector((0.0, 0.0, -1.0))) > 0.99,
                                    f"the {label} hand {target} rests on its "
                                    f"edge: {palm}",
                                )
                        else:
                            check(
                                _angle_degrees(
                                    default[target][0], snapshot[target][0]
                                ) < 1.0e-6,
                                f"the {label} {source} target {target} was "
                                "disturbed",
                            )
                            check(
                                (snapshot[target][1] - default[target][1]).length
                                < 1.0e-6,
                                f"the {label} {source} target {target} moved",
                            )
                            check(
                                abs(
                                    _bank(snapshot[target][3])
                                    - _bank(default[target][3])
                                ) < 1.0e-6,
                                f"the {label} {source} target {target} banked",
                            )
                    if foot:
                        for toe_target in toes.get(source, ()):
                            if grounded and selected:
                                check(
                                    abs(
                                        _pitch(snapshot[toe_target][0])
                                        - rest_pitch(toe_target)
                                    ) < 1.0e-3,
                                    f"the {label} toe {toe_target} of "
                                    f"{source} was not leveled to its rest "
                                    "pitch",
                                )
                                check(
                                    abs(_bank(snapshot[toe_target][3])) < 1.0e-3,
                                    f"the {label} toe {toe_target} banked",
                                )
                            else:
                                check(
                                    _angle_degrees(
                                        default[toe_target][0],
                                        snapshot[toe_target][0],
                                    ) < 1.0e-6,
                                    f"the {label} toe {toe_target} was "
                                    "disturbed",
                                )
                                check(
                                    abs(
                                        _bank(snapshot[toe_target][3])
                                        - _bank(default[toe_target][3])
                                    ) < 1.0e-6,
                                    f"the {label} toe {toe_target} banked",
                                )
                    else:
                        for finger_target in fingers.get(source[-1], ()):
                            if grounded and selected:
                                check(
                                    abs(_pitch(snapshot[finger_target][0]))
                                    < 1.0e-3,
                                    f"the {label} finger {finger_target} of "
                                    f"{source} was not laid flat",
                                )
                                check(
                                    abs(_bank(snapshot[finger_target][3]))
                                    < 1.0e-3,
                                    f"the {label} finger {finger_target} banked",
                                )
                            else:
                                check(
                                    _angle_degrees(
                                        default[finger_target][0],
                                        snapshot[finger_target][0],
                                    ) < 1.0e-6,
                                    f"the {label} finger {finger_target} was "
                                    "disturbed",
                                )
                                check(
                                    abs(
                                        _bank(snapshot[finger_target][3])
                                        - _bank(default[finger_target][3])
                                    ) < 1.0e-6,
                                    f"the {label} finger {finger_target} "
                                    "banked",
                                )

            check_state(feet_only, "feet-only", "feet")
            check_state(hands_only, "hands-only", "hands")
            check_state(flattened, "combined", "both")
    finally:
        for armature in (reference, rigify):
            bpy.data.objects.remove(armature, do_unlink=True)

    print(
        f"flatten to floor: {leveled} grounded contacts were leveled by the "
        "hand and foot toggles, alone and together; airborne limbs stayed put"
    )


# -- the cross rig equivalence ---------------------------------------------

# The anatomical segments the cross rig test compares.  Every entry names the
# source bones of the segment and the Rigify control that stands for it.
# A rig that splits a segment over several bones lists all of them: the
# comparison uses the direction of the chain, so every rig may represent a
# segment the way it likes.
CROSS_RIG_SEGMENTS = (
    (
        "clavicle.L",
        ("clavicle.L", "shoulder01.L"),
        ("shoulder.L",),
    ),
    (
        "clavicle.R",
        ("clavicle.R", "shoulder01.R"),
        ("shoulder.R",),
    ),
    (
        "upperarm.L",
        ("upperarm01.L", "upperarm02.L"),
        ("upper_arm_fk.L",),
    ),
    (
        "upperarm.R",
        ("upperarm01.R", "upperarm02.R"),
        ("upper_arm_fk.R",),
    ),
    (
        "lowerarm.L",
        ("lowerarm01.L", "lowerarm02.L"),
        ("forearm_fk.L",),
    ),
    (
        "lowerarm.R",
        ("lowerarm01.R", "lowerarm02.R"),
        ("forearm_fk.R",),
    ),
    (
        "upperleg.L",
        ("upperleg01.L", "upperleg02.L"),
        ("thigh_fk.L",),
    ),
    (
        "upperleg.R",
        ("upperleg01.R", "upperleg02.R"),
        ("thigh_fk.R",),
    ),
    (
        "lowerleg.L",
        ("lowerleg01.L", "lowerleg02.L"),
        ("shin_fk.L",),
    ),
    (
        "lowerleg.R",
        ("lowerleg01.R", "lowerleg02.R"),
        ("shin_fk.R",),
    ),
    (
        "spine lower",
        ("spine05", "spine04", "spine03"),
        ("spine", "spine.001", "spine.002"),
    ),
    (
        "spine upper",
        ("spine02", "spine01"),
        ("spine.003", "spine.004"),
    ),
    (
        "neck",
        ("neck01", "neck02", "neck03"),
        ("neck",),
    ),
    (
        "head",
        ("head",),
        ("head",),
    ),
)

# The tolerance of the general comparisons.  The two rigs are different
# subdivisions of the same skeleton, so their bones cannot be identical - the
# angle between the bones of one segment is a property of the rig, not of the
# pose.  The direction of the segment itself has to agree, though.
CROSS_RIG_TOLERANCE = 2.0

# The cross-rig comparison requires the same world direction on both rigs.
# A source chain that is collapsed onto one control must follow the predicted
# posed chord, so the only error left is float noise.  The value is small
# enough that the report rounds to 0.00 degrees.
CROSS_RIG_EXACT_TOLERANCE = 0.005

# The segments whose bones share one rotation.  The MHR skeleton has one
# joint where the source rig has two bones, so every bone of such a
# segment has to point along the segment - otherwise the joint bends in the
# middle of it, the mesh tears there and the bone no longer follows the
# single control of Rigify.  The spine is not one of them: every spine bone
# is a joint of its own.
CROSS_RIG_ALIGNED = {
    "clavicle.L", "clavicle.R",
    "upperarm.L", "upperarm.R",
    "lowerarm.L", "lowerarm.R",
    "upperleg.L", "upperleg.R",
    "lowerleg.L", "lowerleg.R",
}


# The fingers of the reference rig and of Rigify.  Every finger is a chain of
# three bones.  The Rigify preset names its controls after the finger.
_RIGIFY_FINGER_BONES = {
    1: ("thumb.01", "thumb.02", "thumb.03"),
    2: ("f_index.01", "f_index.02", "f_index.03"),
    3: ("f_middle.01", "f_middle.02", "f_middle.03"),
    4: ("f_ring.01", "f_ring.02", "f_ring.03"),
    5: ("f_pinky.01", "f_pinky.02", "f_pinky.03"),
}


def _finger_segments() -> tuple:
    """The finger segments the cross rig test compares.

    A finger bone stands for a finger bone in every rig, so the comparison
    is one bone against one bone - but the finger has to be audited like
    every other segment: the curl and the spread are the two things a
    retargeter gets wrong most easily.
    """
    entries = []
    for finger in (1, 2, 3, 4, 5):
        for side in ("L", "R"):
            for segment in (1, 2, 3):
                source = f"finger{finger}-{segment}.{side}"
                rigify = f"{_RIGIFY_FINGER_BONES[finger][segment - 1]}.{side}"
                entries.append((source, (source,), (rigify,)))
    return tuple(entries)


def _reference_positions() -> dict:
    """The rest positions of the reference source rig."""
    positions = dict(rigs.source_rig_data()["positions"])
    positions.update(rigs.global_positions())
    return positions


def _chord(positions: dict, sources: tuple) -> tuple:
    """The head of the first and the tail of the last bone of a chain."""
    head = positions[sources[0]][0]
    tail = positions[sources[-1]][1]
    return tuple(head), tuple(tail)


def build_rig(name: str, bones: dict, parents: dict, roll: float = 0.0):
    """Creates an armature from explicit bone geometry.

    `bones` maps a bone name onto its ``(head, tail)`` and `parents` onto the
    name of its parent.  Every bone gets the same `roll`, so the rigs differ
    in their roll convention the way real rigs do.
    """
    armature_data = bpy.data.armatures.new(name)
    obj = bpy.data.objects.new(name, armature_data)
    bpy.context.collection.objects.link(obj)

    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")

    for bone_name, (head, tail) in bones.items():
        bone = armature_data.edit_bones.new(bone_name)
        bone.head = head
        bone.tail = tail
        bone.roll = roll
        bone.use_connect = False

    for bone_name, parent in parents.items():
        if parent and parent in armature_data.edit_bones:
            armature_data.edit_bones[bone_name].parent = armature_data.edit_bones[parent]

    bpy.ops.object.mode_set(mode="OBJECT")
    return obj


def _extreme_pose(base: dict) -> dict:
    """An extreme, asymmetric pose.

    The left arm goes overhead, the right arm reaches out to the side, the
    torso twists and both limbs are bent.  Every bone of an anatomical
    segment shares one rotation, exactly like the retargeter emits them: the
    MHR skeleton has one joint where the source rig has two bones.
    """
    pose = copy.deepcopy(base)
    rotations = pose["bone_world_rotations"]

    def turn(names, *rotations_chain):
        rotation = Quaternion((1.0, 0.0, 0.0, 0.0))
        for axis, degrees in rotations_chain:
            rotation = rotation @ Quaternion(axis, math.radians(degrees))
        for name in names:
            rotations[name] = [rotation.w, rotation.x, rotation.y, rotation.z]

    z_axis = (0.0, 0.0, 1.0)
    y_axis = (0.0, 1.0, 0.0)
    x_axis = (1.0, 0.0, 0.0)

    # The torso twists from the pelvis up to the head.
    turn(["root"], (z_axis, 15))
    turn(["pelvis.L", "pelvis.R"], (z_axis, 22))
    turn(["spine05"], (z_axis, 28))
    turn(["spine04"], (z_axis, 44))
    turn(["spine03"], (z_axis, 61))
    turn(["spine02"], (z_axis, 79))
    turn(["spine01"], (z_axis, 96))
    turn(["neck01"], (z_axis, 104))
    turn(["neck02"], (z_axis, 112))
    turn(["neck03"], (z_axis, 119))
    turn(["head"], (z_axis, 131))

    # The left arm goes overhead, the right arm reaches out to the side.
    turn(["clavicle.L", "shoulder01.L"], (y_axis, -96))
    turn(["upperarm01.L", "upperarm02.L"], (y_axis, -96), (z_axis, 21))
    turn(["lowerarm01.L", "lowerarm02.L"], (y_axis, -96), (z_axis, 21), (x_axis, 64))
    turn(["wrist.L"], (y_axis, -96), (z_axis, 21), (x_axis, 64), (z_axis, 33))

    turn(["clavicle.R", "shoulder01.R"], (y_axis, 38))
    turn(["upperarm01.R", "upperarm02.R"], (y_axis, 38), (z_axis, -27))
    turn(["lowerarm01.R", "lowerarm02.R"], (y_axis, 38), (z_axis, -27), (x_axis, -52))
    turn(["wrist.R"], (y_axis, 38), (z_axis, -27), (x_axis, -52), (z_axis, -18))

    # Both legs are bent, in opposite directions.
    turn(["upperleg01.L", "upperleg02.L"], (x_axis, 37))
    turn(["lowerleg01.L", "lowerleg02.L"], (x_axis, -24))
    turn(["foot.L"], (x_axis, 18))
    turn(["toe2-1.L"], (x_axis, 26))

    turn(["upperleg01.R", "upperleg02.R"], (x_axis, -19))
    turn(["lowerleg01.R", "lowerleg02.R"], (x_axis, 46))
    turn(["foot.R"], (x_axis, -14))
    turn(["toe2-1.R"], (x_axis, -21))

    # The hands: every chain curls, and the chains spread apart.  A finger
    # is three bones in every rig, so the curl has to survive the mapping.
    parents = pose.setdefault("bone_parents", {})
    for finger in (1, 2, 3, 4, 5):
        for side in ("L", "R"):
            for segment in (1, 2, 3):
                name = f"finger{finger}-{segment}.{side}"
                parents[name] = (
                    f"finger{finger}-{segment - 1}.{side}"
                    if segment > 1
                    else f"wrist.{side}"
                )
                # The first bone of a chain also spreads the finger away
                # from the middle finger, the deeper ones only curl.
                turn(
                    [name],
                    (x_axis, 12.0 * segment),
                    (z_axis, (finger - 3) * 4.0 if segment == 1 else 0.0),
                )

    return pose


def _reference_rig(pose: dict, positions: dict):
    """The reference source rig, built from the reference rest data."""
    names = [
        name
        for name in (pose.get("bone_world_rotations") or {})
        if name in positions
    ]
    bones = {name: positions[name] for name in names}
    parents = {
        name: (pose.get("bone_parents") or {}).get(name, "")
        for name in names
    }
    return build_rig("SAM3DReference", bones, parents)


def _rigify_rig(positions: dict):
    """A rig that stands in for a generated Rigify rig.

    The bones are named like the Rigify controls and every limb segment is
    covered by a single control, exactly like Rigify does it.  The controls
    rest in the same place as the source bones they stand for, but they
    are rolled differently - the roll of a bone is a convention of its rig.
    """
    bones = {
        "root": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.05)),
        "torso": _chord(positions, ("root", "spine01")),
        "hips": positions["pelvis.L"],
    }
    parents = {
        "root": "",
        "torso": "root",
        "hips": "root",
    }

    for index, source in enumerate(("spine05", "spine04", "spine03", "spine02", "spine01")):
        name = "spine" if index == 0 else f"spine.{index:03d}"
        bones[name] = positions[source]
        parents[name] = "torso" if index == 0 else f"spine.{index - 1:03d}"

    bones["neck"] = _chord(positions, ("neck01", "neck03"))
    parents["neck"] = "spine.004"
    bones["head"] = positions["head"]
    parents["head"] = "neck"

    segments = (
        ("shoulder", ("clavicle", "shoulder01"), "torso"),
        ("upper_arm_fk", ("upperarm01", "upperarm02"), "shoulder"),
        ("forearm_fk", ("lowerarm01", "lowerarm02"), "upper_arm_fk"),
        ("hand_fk", ("wrist", "wrist"), "forearm_fk"),
        ("thigh_fk", ("upperleg01", "upperleg02"), "hips"),
        ("shin_fk", ("lowerleg01", "lowerleg02"), "thigh_fk"),
        ("foot_fk", ("foot", "foot"), "shin_fk"),
        ("toe_fk", ("toe2-1", "toe2-1"), "foot_fk"),
    )
    for side in ("L", "R"):
        for control, (first, last), parent in segments:
            name = f"{control}.{side}"
            bones[name] = _chord(
                positions, (f"{first}.{side}", f"{last}.{side}")
            )
            parents[name] = (
                f"{parent}.{side}" if parent in {"shoulder", "upper_arm_fk",
                                                "forearm_fk", "thigh_fk",
                                                "shin_fk", "foot_fk"}
                else parent
            )

        # The fingers hang off the hand control.
        parent = f"hand_fk.{side}"
        for finger in (1, 2, 3, 4, 5):
            for segment, control in enumerate(_RIGIFY_FINGER_BONES[finger], start=1):
                name = f"{control}.{side}"
                bones[name] = positions[f"finger{finger}-{segment}.{side}"]
                parents[name] = parent
                parent = name

    return build_rig("SAM3DRigify", bones, parents, roll=0.6)


def _chain_vector(armature, names) -> Vector:
    """The summed vector of the bones of a chain, in world space."""
    total = Vector((0.0, 0.0, 0.0))
    for name in names:
        pose_bone = armature.pose.bones.get(name)
        if pose_bone is None:
            return Vector((0.0, 0.0, 0.0))
        total += pose_bone.tail - pose_bone.head
    return total


def _angle_degrees(first: Vector, second: Vector) -> float:
    return math.degrees(first.normalized().angle(second.normalized()))


# The control that drives each generated Rigify DEF bone.  Rigify names the
# deform bones after the segment and the controls after the mode, so the limb
# stems have to be translated.  The neck deform chain has no one-to-one
# control, and is compared as a chain below.
_DEF_CONTROLS = {
    "shoulder": "shoulder",
    "upper_arm": "upper_arm_fk",
    "forearm": "forearm_fk",
    "hand": "hand_fk",
    "thigh": "thigh_fk",
    "shin": "shin_fk",
    "foot": "foot_fk",
    "toe": "toe_fk",
    "spine": "spine_fk",
}

_RIGIFY_NECK_DEF = ("DEF-spine.004", "DEF-spine.005")


def _def_control(def_name: str) -> str:
    """The control whose direction a generated Rigify DEF bone follows."""
    stem = def_name[len("DEF-"):]
    if stem == "spine.006":
        return "head"

    side = ""
    if stem.endswith((".L", ".R")):
        stem, side = stem[:-2], stem[-1]
    parts = stem.split(".")
    name = ".".join([_DEF_CONTROLS.get(parts[0], parts[0]), *parts[1:]])
    return f"{name}.{side}" if side else name


def _reverse_mapping(mapping: dict, names) -> dict:
    """The source bones that drive every target control, in source order."""
    reverse: dict = {}
    for source, targets in mapping.items():
        if source not in names:
            continue
        for target in (targets,) if isinstance(targets, str) else targets:
            reverse.setdefault(target, []).append(source)
    return reverse


def _realistic_pose(base: dict) -> dict:
    """The real body pose with a curl on every finger.

    The fixture is a real inference result for the body, so it already
    carries non-zero rotations for the spine, the neck, the head, the arms
    and the legs.  It has no fingers, so the test adds a moderate curl and
    spread to every finger segment and leaves the body rotations untouched.
    """
    pose = copy.deepcopy(base)
    rotations = pose["bone_world_rotations"]
    parents = pose.setdefault("bone_parents", {})
    x_axis = (1.0, 0.0, 0.0)
    z_axis = (0.0, 0.0, 1.0)

    for finger in (1, 2, 3, 4, 5):
        for side in ("L", "R"):
            for segment in (1, 2, 3):
                name = f"finger{finger}-{segment}.{side}"
                parents[name] = (
                    f"finger{finger}-{segment - 1}.{side}"
                    if segment > 1
                    else f"wrist.{side}"
                )
                rotation = Quaternion(
                    x_axis, math.radians(14.0 + 9.0 * segment)
                )
                if segment == 1:
                    rotation = rotation @ Quaternion(
                        z_axis, math.radians((finger - 3) * 3.0)
                    )
                rotations[name] = [rotation.w, rotation.x, rotation.y, rotation.z]

    return pose


def _generated_rigify_rig():
    """Spawns a human metarig and returns the generated Rigify control rig."""
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.object.armature_human_metarig_add()
    metarig = bpy.context.object
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    metarig.select_set(True)
    bpy.context.view_layer.objects.active = metarig
    result = bpy.ops.pose.rigify_generate()
    return metarig, bpy.context.object, result


def test_cross_rig_equivalence(pose_path: str) -> None:
    """The reference rig and Rigify must put the body in the same pose.

    A Rigify rig drives a whole limb segment with one control, while the
    reference source rig splits that segment over two bones.  The comparison
    therefore uses the *chain* of the bones of a segment: the direction a
    segment points at has to be the same in both rigs, or the same photograph
    would produce two different poses.

    The neck collapses three source bones onto one Rigify control.  The
    predicted posed chord makes that control follow the whole three-bone
    chain, so every one of the 44 segments has to agree exactly.
    """
    with open(pose_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    base = (data.get("people") or [data])[0]
    pose = _extreme_pose(base)
    positions = _reference_positions()

    reference = _reference_rig(pose, positions)
    rigify = _rigify_rig(positions)

    try:
        reference_names = [bone.name for bone in reference.pose.bones]
        rigify_names = [bone.name for bone in rigify.pose.bones]

        reference_mapping = _identity_mapping(reference_names)
        rigify_mapping = rigs.resolve("rigify", rigs.SOURCE_BONES, rigify_names, "")

        check(
            len(rigify_mapping) >= 30,
            f"the Rigify preset only mapped {len(rigify_mapping)} bones",
        )

        # The fingers have to be mapped on every rig, or the comparison
        # below would compare bones that never moved.
        for finger in (1, 2, 3, 4, 5):
            for side in ("L", "R"):
                for segment in (1, 2, 3):
                    source = f"finger{finger}-{segment}.{side}"
                    check(
                        source in reference_mapping,
                        f"the reference rig did not map {source}",
                    )
                    check(
                        source in rigify_mapping,
                        f"the Rigify preset did not map {source}",
                    )

        pose_applier.apply_pose(
            reference,
            pose,
            reference_mapping,
            apply_root_height=True,
            source_rig=_default_source_rig(),
        )
        pose_applier.apply_pose(
            rigify,
            pose,
            rigify_mapping,
            apply_root_height=True,
            source_rig=rigs.source_rig_data(),
        )
        bpy.context.view_layer.update()

        worst = 0.0
        segments = CROSS_RIG_SEGMENTS + _finger_segments()
        for label, sources, rigify_targets in segments:
            reference_vector = _chain_vector(reference, sources)
            check(
                reference_vector.length > 1.0e-6,
                f"{label}: the reference chain is degenerate",
            )
            if reference_vector.length <= 1.0e-6:
                continue

            for target, armature in (("rigify", rigify),):
                names = rigify_targets
                target_vector = _chain_vector(armature, names)
                check(
                    target_vector.length > 1.0e-6,
                    f"{label}: the {target} chain is degenerate",
                )
                if target_vector.length <= 1.0e-6:
                    continue
                error = _angle_degrees(reference_vector, target_vector)
                worst = max(worst, error)
                check(
                    error < CROSS_RIG_EXACT_TOLERANCE,
                    f"{label}: the {target} chain ({', '.join(names)}) is "
                    f"{error:.3f} degrees away from the reference",
                )

                # Every bone of the segment has to point along the segment
                # itself.  A rig that splits a segment over two bones would
                # otherwise bend the joint in the middle of it and the mesh
                # would tear there - and the bone would no longer follow the
                # single control of Rigify.
                if label not in CROSS_RIG_ALIGNED:
                    continue
                for source in sources:
                    bone_vector = _chain_vector(reference, (source,))
                    check(
                        bone_vector.length > 1.0e-6,
                        f"{label}: the {source} bone is degenerate",
                    )
                    if bone_vector.length <= 1.0e-6:
                        continue
                    error = _angle_degrees(bone_vector, target_vector)
                    worst = max(worst, error)
                    check(
                        error < CROSS_RIG_EXACT_TOLERANCE,
                        f"{label}: the {source} bone is {error:.3f} degrees "
                        f"away from the {target} chain",
                    )

        # The pelvis has to end up at the same height in both rigs.
        heights = {
            "reference": reference.pose.bones["root"].head.z,
            "rigify": rigify.pose.bones["torso"].head.z,
        }
        expected = (pose.get("bone_translations") or {}).get("root")
        if expected is not None:
            for name, height in heights.items():
                check(
                    abs(height - float(expected[2])) < 0.02,
                    f"{name}: the pelvis sits at {height:.4f} m, expected "
                    f"{float(expected[2]):.4f} m",
                )
        spread = max(heights.values()) - min(heights.values())
        check(
            spread < 0.02,
            f"the pelvis height differs by {spread:.4f} m between the rigs",
        )

        check(
            worst < CROSS_RIG_EXACT_TOLERANCE,
            f"the maximum direction error is {worst:.2f} degrees, expected 0.00",
        )
        print(
            f"cross rig: {len(segments)} segments, "
            f"maximum direction error {worst:.2f} degrees, "
            f"pelvis spread {spread * 1000:.1f} mm"
        )
    finally:
        for armature in (reference, rigify):
            bpy.data.objects.remove(armature, do_unlink=True)


def test_generated_rigify_rig(pose_path: str) -> None:
    """A genuinely generated Rigify rig has to accept the same pose.

    The cross rig test uses a stand-in rig with the Rigify control names.
    This test enables the built-in Rigify add-on, spawns a human metarig,
    generates the real control rig and applies the pose to it.  The forward
    kinematics controls and the resulting deform bones have to point along
    the same anatomical segments as the reference rig.  The generated
    widgets and armatures are removed again so the rest of the suite is
    isolated from this test.
    """
    import addon_utils

    with open(pose_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    base = (data.get("people") or [data])[0]
    pose = _realistic_pose(base)
    rotations = pose.get("bone_world_rotations") or {}
    positions = _reference_positions()

    # Every anatomical group has to carry a real rotation, or the checks
    # below would pass on a rig that never moved.
    for name, minimum in (
        ("spine05", 5.0),
        ("spine01", 5.0),
        ("neck01", 5.0),
        ("head", 5.0),
        ("upperarm01.L", 5.0),
        ("upperleg01.R", 5.0),
        ("finger2-1.L", 5.0),
    ):
        quat = rotations.get(name)
        angle = 0.0
        if quat is not None:
            angle = math.degrees(
                2.0 * math.acos(min(1.0, max(-1.0, abs(float(quat[0])))))
            )
        check(angle > minimum, f"{name} carries only {angle:.2f} degrees")

    was_enabled = addon_utils.check("rigify")[0]
    addon_utils.enable("rigify", default_set=True, persistent=False)
    if not addon_utils.check("rigify")[0]:
        check(False, "the built-in Rigify add-on is not available")
        if not was_enabled:
            try:
                addon_utils.disable("rigify", default_set=True)
            except Exception:  # noqa: BLE001
                pass
        return

    # The add-on is enabled before the snapshot, so only the rig this test
    # generates is removed again.
    before_objects = set(bpy.data.objects)
    before_armatures = set(bpy.data.armatures)
    before_meshes = set(bpy.data.meshes)
    before_materials = set(bpy.data.materials)
    before_collections = set(bpy.data.collections)

    reference = None
    metarig = None
    rig = None
    try:
        reference = _reference_rig(pose, positions)
        try:
            metarig, rig, result = _generated_rigify_rig()
        except Exception as exc:  # noqa: BLE001
            check(False, f"the Rigify generation failed: {exc}")
            return
        check(
            "FINISHED" in result,
            f"the metarig did not generate a Rigify rig: {result}",
        )
        check(
            rig is not None and rig.type == "ARMATURE",
            "the metarig did not produce a control rig",
        )
        if rig is None or rig.type != "ARMATURE":
            return

        mapping = rigs.resolve(
            "rigify", rigs.SOURCE_BONES, [bone.name for bone in rig.pose.bones], ""
        )
        check(
            len(mapping) >= 60,
            f"the generated rig only mapped {len(mapping)} source bones",
        )

        # A source bone the pose carries has to be mapped, and every mapped
        # control has to exist on the generated rig.
        unmapped = sorted(
            name for name in rotations
            if name in rigs.SOURCE_BONES and name not in mapping
        )
        check(not unmapped, f"the generated rig did not map {unmapped}")

        missing_targets = []
        for source, targets in mapping.items():
            for target in (targets,) if isinstance(targets, str) else targets:
                if rig.pose.bones.get(target) is None:
                    missing_targets.append((source, target))
        check(
            not missing_targets,
            f"the mapping points at missing bones: {missing_targets}",
        )

        reference_mapping = _identity_mapping(
            [bone.name for bone in reference.pose.bones]
        )
        pose_applier.apply_pose(
            reference,
            pose,
            reference_mapping,
            apply_root_height=True,
            source_rig=_default_source_rig(),
        )
        rigs.enable_fk(rig)

        applied = 0
        try:
            applied = pose_applier.apply_pose(
                rig,
                pose,
                mapping,
                apply_root_height=True,
                source_rig=rigs.source_rig_data(),
            )
        except Exception as exc:  # noqa: BLE001
            check(False, f"the pose application failed: {exc}")
        bpy.context.view_layer.update()

        reverse = _reverse_mapping(mapping, rotations)
        check(
            applied == len(reverse),
            f"the pose application drove {applied} of {len(reverse)} controls",
        )

        global_sources = {"root", "pelvis.L", "pelvis.R"}
        deltas = pose_applier._world_rotations(pose)
        primary = pose_applier._pick_primary_sources(mapping, pose)

        control_worst = 0.0
        control_count = 0
        global_count = 0
        for target, sources in reverse.items():
            pose_bone = rig.pose.bones.get(target)
            if pose_bone is None:
                continue

            if set(sources) & global_sources:
                # The torso and hips follow a world rotation, not an
                # anatomical direction, so their full orientation is the
                # expected result.
                source = primary.get(target)
                check(source is not None, f"{target} has no driving source")
                if source is None or source not in deltas:
                    continue
                expected = deltas[source] @ pose_bone.bone.matrix_local.to_3x3()
                error = _world_error(pose_bone.matrix.to_3x3(), expected)
                check(
                    error < 1.0e-5,
                    f"the {target} control turned by {error:.6f} instead of "
                    f"the {source} world rotation",
                )
                global_count += 1
                continue

            expected_names = tuple(
                name for name in sources
                if reference.pose.bones.get(name) is not None
            )
            if not expected_names:
                check(False, f"the {target} control has no reference source")
                continue
            expected = _chain_vector(reference, expected_names)
            got = _chain_vector(rig, (target,))
            check(
                expected.length > 1.0e-6 and got.length > 1.0e-6,
                f"the {target} control or its reference chain is degenerate",
            )
            if expected.length <= 1.0e-6 or got.length <= 1.0e-6:
                continue
            error = _angle_degrees(got, expected)
            control_worst = max(control_worst, error)
            control_count += 1
            check(
                error < CROSS_RIG_EXACT_TOLERANCE,
                f"the generated {target} control is {error:.3f} degrees away "
                f"from {', '.join(expected_names)}",
            )

        check(
            control_count >= 50,
            f"only {control_count} generated controls were compared",
        )
        check(
            global_count >= 2,
            f"only {global_count} global controls were compared",
        )
        check(
            control_worst < CROSS_RIG_EXACT_TOLERANCE,
            f"the maximum generated control error is {control_worst:.2f} degrees",
        )

        # The deform bones follow their controls.  The spine and the limbs
        # use the control of the same name, the neck is split over two
        # deform bones and is compared as one chain.
        def_worst = 0.0
        def_count = 0
        for pose_bone in rig.pose.bones:
            if not pose_bone.name.startswith("DEF-"):
                continue
            if pose_bone.name in _RIGIFY_NECK_DEF:
                continue
            control = _def_control(pose_bone.name)
            if control not in reverse:
                continue
            expected_names = tuple(
                name for name in reverse[control]
                if reference.pose.bones.get(name) is not None
            )
            if not expected_names:
                continue
            expected = _chain_vector(reference, expected_names)
            got = pose_bone.tail - pose_bone.head
            check(
                expected.length > 1.0e-6 and got.length > 1.0e-6,
                f"the {pose_bone.name} deform bone or its chain is degenerate",
            )
            if expected.length <= 1.0e-6 or got.length <= 1.0e-6:
                continue
            error = _angle_degrees(got, expected)
            def_worst = max(def_worst, error)
            def_count += 1
            check(
                error < CROSS_RIG_EXACT_TOLERANCE,
                f"the {pose_bone.name} deform bone is {error:.3f} degrees away "
                f"from {', '.join(expected_names)}",
            )

        neck_vector = _chain_vector(rig, _RIGIFY_NECK_DEF)
        neck_reference = _chain_vector(
            reference, ("neck01", "neck02", "neck03")
        )
        check(
            neck_vector.length > 1.0e-6 and neck_reference.length > 1.0e-6,
            "the generated neck deform chain is degenerate",
        )
        neck_error = 0.0
        if neck_vector.length > 1.0e-6 and neck_reference.length > 1.0e-6:
            neck_error = _angle_degrees(neck_vector, neck_reference)
            def_worst = max(def_worst, neck_error)
            check(
                neck_error < CROSS_RIG_EXACT_TOLERANCE,
                f"the generated neck deform chain is {neck_error:.3f} degrees "
                "away from the reference neck",
            )

        check(
            def_count >= 50,
            f"only {def_count} deform bones were compared",
        )
        check(
            def_worst < CROSS_RIG_EXACT_TOLERANCE,
            f"the maximum deform bone error is {def_worst:.2f} degrees",
        )

        # A broken constraint would silently leave a deform bone behind.
        broken = []
        for pose_bone in rig.pose.bones:
            if not pose_bone.name.startswith("DEF-"):
                continue
            for constraint in pose_bone.constraints:
                target = getattr(constraint, "target", None)
                subtarget = getattr(constraint, "subtarget", "")
                if target is None or not subtarget:
                    continue
                if rig.pose.bones.get(subtarget) is None:
                    broken.append(
                        (pose_bone.name, constraint.name, subtarget)
                    )
        check(not broken, f"the generated rig has broken constraints: {broken}")

        print(
            f"generated rigify rig: {control_count} controls, "
            f"{global_count} global controls, {def_count} DEF bones, "
            f"maximum control error {control_worst:.2f} degrees, "
            f"maximum DEF error {def_worst:.2f} degrees, "
            f"neck chain {neck_error:.2f} degrees"
        )
    finally:
        # Remove the whole generated rig, its metarig and the widget meshes,
        # so the rest of the suite sees the same Blender state as before.
        try:
            if bpy.context.object is not None:
                bpy.ops.object.mode_set(mode="OBJECT")
        except RuntimeError:
            pass
        bpy.ops.object.select_all(action="DESELECT")

        for obj in list(bpy.data.objects):
            if obj not in before_objects:
                bpy.data.objects.remove(obj, do_unlink=True)
        for collection in list(bpy.data.collections):
            if collection not in before_collections:
                bpy.data.collections.remove(collection)
        for mesh in list(bpy.data.meshes):
            if mesh not in before_meshes:
                bpy.data.meshes.remove(mesh)
        for material in list(bpy.data.materials):
            if material not in before_materials:
                bpy.data.materials.remove(material)
        for armature in list(bpy.data.armatures):
            if armature not in before_armatures:
                bpy.data.armatures.remove(armature)

        bpy.context.view_layer.objects.active = None
        if not was_enabled:
            try:
                addon_utils.disable("rigify", default_set=True)
            except Exception:  # noqa: BLE001
                pass


_MIXAMO_PREFIX = "mixamorig:"
_MIXAMO_FINGERS = {
    1: "Thumb",
    2: "Index",
    3: "Middle",
    4: "Ring",
    5: "Pinky",
}


def _mixamo_skeleton():
    """A standard Mixamo-style skeleton in a horizontal T-pose.

    The bones use the ``mixamorig:`` namespace, the Mixamo spine and limb
    hierarchy, disconnected rest offsets and a different roll on every
    anatomical group.  Mixamo has one bone where the source splits a limb
    segment over two bones, just like Rigify, so the custom map has to fold
    the source chain onto the single target bone.
    """
    bones = {}
    parents = {}
    rolls = {}

    def add(name, head, tail, parent, roll=0.0):
        name = _MIXAMO_PREFIX + name
        parent = _MIXAMO_PREFIX + parent if parent else ""
        bones[name] = (head, tail)
        parents[name] = parent
        rolls[name] = math.radians(roll)

    # The spine has small gaps between its disconnected bones, which is how
    # a Mixamo skeleton rests.
    add("Hips", (0.0, 0.0, 1.02), (0.0, 0.0, 1.08), "")
    add("Spine", (0.0, 0.0, 1.09), (0.0, 0.0, 1.19), "Hips", 3.0)
    add("Spine1", (0.0, 0.0, 1.20), (0.0, 0.0, 1.30), "Spine", 6.0)
    add("Spine2", (0.0, 0.0, 1.31), (0.0, 0.0, 1.41), "Spine1", 9.0)
    add("Neck", (0.0, 0.0, 1.42), (0.0, 0.0, 1.50), "Spine2", 12.0)
    add("Head", (0.0, 0.0, 1.51), (0.0, 0.0, 1.70), "Neck", 15.0)

    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        # The shoulder and the arm rest horizontally, like a Mixamo T-pose.
        add(f"{side}Shoulder", (0.02 * sign, 0.0, 1.38),
            (0.17 * sign, 0.0, 1.38), "Spine2", 18.0 * sign)
        add(f"{side}Arm", (0.18 * sign, 0.0, 1.38),
            (0.45 * sign, 0.0, 1.38), f"{side}Shoulder", -72.0 * sign)
        add(f"{side}ForeArm", (0.46 * sign, 0.0, 1.38),
            (0.72 * sign, 0.0, 1.38), f"{side}Arm", -54.0 * sign)
        add(f"{side}Hand", (0.73 * sign, 0.0, 1.38),
            (0.82 * sign, 0.0, 1.38), f"{side}ForeArm", -36.0 * sign)

        # The feet point forward and the toes continue the sole.
        add(f"{side}UpLeg", (0.09 * sign, 0.0, 1.00),
            (0.09 * sign, 0.0, 0.55), "Hips", 21.0 * sign)
        add(f"{side}Leg", (0.09 * sign, 0.0, 0.54),
            (0.09 * sign, 0.0, 0.08), f"{side}UpLeg", 7.0 * sign)
        add(f"{side}Foot", (0.09 * sign, 0.0, 0.07),
            (0.09 * sign, -0.13, 0.01), f"{side}Leg", -11.0 * sign)
        add(f"{side}ToeBase", (0.09 * sign, -0.14, 0.01),
            (0.09 * sign, -0.24, 0.01), f"{side}Foot", -3.0 * sign)

        # Every finger is a chain of three bones with a small rest gap.
        for finger, name in _MIXAMO_FINGERS.items():
            spread = (finger - 3) * 0.015
            start = 0.80 if finger != 1 else 0.78
            z = 1.38 if finger != 1 else 1.365
            parent = f"{side}Hand"
            for segment in (1, 2, 3):
                head = (start * sign, spread, z)
                length = 0.035 if finger != 5 else 0.028
                tail = ((start + length) * sign, spread, z)
                bone = f"{side}Hand{name}{segment}"
                add(bone, head, tail, parent, (finger * 4 + segment * 3) * sign)
                parent = bone
                start += length + 0.002

    return bones, parents, rolls


def _mixamo_rig(bones, parents, rolls):
    """Builds the Mixamo-style armature from explicit rest data."""
    armature_data = bpy.data.armatures.new("SAM3DMixamoRig")
    obj = bpy.data.objects.new("SAM3DMixamoRig", armature_data)
    bpy.context.collection.objects.link(obj)

    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")

    for bone_name, (head, tail) in bones.items():
        bone = armature_data.edit_bones.new(bone_name)
        bone.head = head
        bone.tail = tail
        bone.roll = rolls[bone_name]
        bone.use_connect = False

    for bone_name, parent in parents.items():
        if parent:
            armature_data.edit_bones[bone_name].parent = (
                armature_data.edit_bones[parent]
            )

    bpy.ops.object.mode_set(mode="OBJECT")
    return obj


def _mixamo_custom_map() -> dict:
    """The custom JSON map from source bones onto the Mixamo skeleton."""
    mapping = {
        "root": f"{_MIXAMO_PREFIX}Hips",
        "spine05": f"{_MIXAMO_PREFIX}Spine",
        "spine04": f"{_MIXAMO_PREFIX}Spine",
        "spine03": f"{_MIXAMO_PREFIX}Spine",
        "spine02": f"{_MIXAMO_PREFIX}Spine1",
        "spine01": f"{_MIXAMO_PREFIX}Spine2",
        "neck01": f"{_MIXAMO_PREFIX}Neck",
        "neck02": f"{_MIXAMO_PREFIX}Neck",
        "neck03": f"{_MIXAMO_PREFIX}Head",
        "head": f"{_MIXAMO_PREFIX}Head",
    }

    for side, mixamo_side in (("L", "Left"), ("R", "Right")):
        prefix = f"{_MIXAMO_PREFIX}{mixamo_side}"
        mapping[f"clavicle.{side}"] = f"{prefix}Shoulder"
        mapping[f"shoulder01.{side}"] = f"{prefix}Shoulder"
        mapping[f"upperarm01.{side}"] = f"{prefix}Arm"
        mapping[f"upperarm02.{side}"] = f"{prefix}Arm"
        mapping[f"lowerarm01.{side}"] = f"{prefix}ForeArm"
        mapping[f"lowerarm02.{side}"] = f"{prefix}ForeArm"
        mapping[f"wrist.{side}"] = f"{prefix}Hand"
        mapping[f"upperleg01.{side}"] = f"{prefix}UpLeg"
        mapping[f"upperleg02.{side}"] = f"{prefix}UpLeg"
        mapping[f"lowerleg01.{side}"] = f"{prefix}Leg"
        mapping[f"lowerleg02.{side}"] = f"{prefix}Leg"
        mapping[f"foot.{side}"] = f"{prefix}Foot"
        mapping[f"toe2-1.{side}"] = f"{prefix}ToeBase"

        for finger, name in _MIXAMO_FINGERS.items():
            for segment in (1, 2, 3):
                mapping[f"finger{finger}-{segment}.{side}"] = (
                    f"{prefix}Hand{name}{segment}"
                )

    return mapping


def _mixamo_group(target: str) -> str:
    """The anatomical group a Mixamo target bone belongs to."""
    stem = target[len(_MIXAMO_PREFIX):]
    if stem in ("Spine", "Spine1", "Spine2"):
        return "spine"
    if stem == "Neck":
        return "neck"
    if stem == "Head":
        return "head"
    if "Hand" in stem and stem[-1].isdigit():
        return "fingers"
    if stem == "Hips":
        return "hips"
    return "limbs"


def test_mixamo_custom_rig(pose_path: str) -> None:
    """A custom map has to drive a Mixamo-style T-pose rig exactly.

    The rig is a standard ``mixamorig:`` skeleton with disconnected rest
    offsets and its own bone rolls.  A custom JSON map folds the two source
    bones of each limb segment onto the single Mixamo bone.  The custom map
    pipeline has to put every mapped spine, neck, head, limb and finger
    chain in the same world direction as the reference source rig.  The
    generated armature and its data are removed again.
    """
    with open(pose_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    base = (data.get("people") or [data])[0]
    pose = _realistic_pose(base)
    positions = _reference_positions()

    before_objects = set(bpy.data.objects)
    before_armatures = set(bpy.data.armatures)
    before_meshes = set(bpy.data.meshes)
    before_materials = set(bpy.data.materials)
    before_collections = set(bpy.data.collections)

    reference = None
    target = None
    try:
        reference = _reference_rig(pose, positions)
        bones, parents, rolls = _mixamo_skeleton()
        target = _mixamo_rig(bones, parents, rolls)

        target_names = [bone.name for bone in target.pose.bones]
        check(
            len(target_names) == 52,
            f"the Mixamo-style rig has {len(target_names)} bones, expected 52",
        )

        # The skeleton has to be a real T-pose with disconnected bones and
        # different rolls, not a copy of the reference rest pose.
        left_arm = target.data.bones[f"{_MIXAMO_PREFIX}LeftArm"]
        check(
            abs(left_arm.tail_local.z - left_arm.head_local.z) < 0.01,
            "the Mixamo-style arm is not in the horizontal T-pose",
        )
        hips = target.data.bones[f"{_MIXAMO_PREFIX}Hips"]
        spine = target.data.bones[f"{_MIXAMO_PREFIX}Spine"]
        check(
            (spine.head_local - hips.tail_local).length > 0.001,
            "the Mixamo-style spine is not a disconnected rest offset",
        )
        check(
            len({round(roll, 6) for roll in rolls.values()}) >= 5,
            "the Mixamo-style rig does not carry distinct bone rolls",
        )

        custom_text = json.dumps(_mixamo_custom_map())
        mapping = rigs.resolve(
            "custom", rigs.SOURCE_BONES, target_names, custom_text
        )
        check(
            len(mapping) >= 60,
            f"the custom map only resolved {len(mapping)} source bones",
        )
        mapped_targets = {
            target_name
            for targets in mapping.values()
            for target_name in (
                (targets,) if isinstance(targets, str) else targets
            )
        }
        check(
            len(mapped_targets) == 52,
            f"the custom map drives {len(mapped_targets)} targets, expected 52",
        )
        missing_targets = sorted(mapped_targets - set(target_names))
        check(
            not missing_targets,
            f"the custom map points at missing bones: {missing_targets}",
        )

        pose_applier.apply_pose(
            reference,
            pose,
            _identity_mapping([bone.name for bone in reference.pose.bones]),
            source_rig=_default_source_rig(),
        )
        applied = pose_applier.apply_pose(
            target,
            pose,
            mapping,
            source_rig=rigs.source_rig_data(),
        )
        bpy.context.view_layer.update()
        check(
            applied == 52,
            f"the custom map drove {applied} bones, expected 52",
        )

        source = dict(rigs.source_rig_data())
        source["mapping"] = mapping
        source["depths"] = pose_applier._source_depths(pose)
        chains = pose_applier._source_chains(source)

        group_counts = {"spine": 0, "neck": 0, "head": 0, "limbs": 0,
                        "fingers": 0}
        worst = 0.0
        for target_name, chain in sorted(chains.items()):
            if target_name == f"{_MIXAMO_PREFIX}Hips":
                continue

            expected = _chain_vector(reference, chain)
            got = _chain_vector(target, (target_name,))
            check(
                expected.length > 1.0e-6 and got.length > 1.0e-6,
                f"{target_name}: the mapped chain is degenerate",
            )
            if expected.length <= 1.0e-6 or got.length <= 1.0e-6:
                continue

            error = _angle_degrees(got, expected)
            worst = max(worst, error)
            group_counts[_mixamo_group(target_name)] += 1
            check(
                error < CROSS_RIG_EXACT_TOLERANCE,
                f"{target_name} ({', '.join(chain)}) is {error:.3f} degrees "
                "away from the reference chain",
            )

        check(
            group_counts == {"spine": 3, "neck": 1, "head": 1, "limbs": 16,
                             "fingers": 30},
            f"the custom map covered the wrong chains: {group_counts}",
        )
        check(
            worst < CROSS_RIG_EXACT_TOLERANCE,
            f"the maximum custom map error is {worst:.2f} degrees",
        )

        # The hips are a global control: the root delta is a world rotation
        # about the pelvis, not an anatomical direction.
        hips_bone = target.pose.bones[f"{_MIXAMO_PREFIX}Hips"]
        delta = pose_applier._world_rotations(pose)["root"]
        expected = delta @ hips_bone.bone.matrix_local.to_3x3()
        hips_error = _world_error(hips_bone.matrix.to_3x3(), expected)
        check(
            hips_error < 1.0e-5,
            f"the Mixamo hips turned by {hips_error:.6f} instead of the "
            "root world rotation",
        )

        print(
            f"mixamo custom rig: {group_counts['spine']} spine, "
            f"{group_counts['neck']} neck, {group_counts['head']} head, "
            f"{group_counts['limbs']} limb and {group_counts['fingers']} "
            f"finger chains, maximum error {worst:.2f} degrees, "
            f"hips {hips_error:.1e}"
        )
    finally:
        for obj in (reference, target):
            if obj is not None:
                bpy.data.objects.remove(obj, do_unlink=True)

        for obj in list(bpy.data.objects):
            if obj not in before_objects:
                bpy.data.objects.remove(obj, do_unlink=True)
        for collection in list(bpy.data.collections):
            if collection not in before_collections:
                bpy.data.collections.remove(collection)
        for mesh in list(bpy.data.meshes):
            if mesh not in before_meshes:
                bpy.data.meshes.remove(mesh)
        for material in list(bpy.data.materials):
            if material not in before_materials:
                bpy.data.materials.remove(material)
        for armature in list(bpy.data.armatures):
            if armature not in before_armatures:
                bpy.data.armatures.remove(armature)

        bpy.context.view_layer.objects.active = None


def _relative_angle(armature, name: str):
    """The angle between a bone and its parent, in world space.

    The angle is a property of the rig, not of the world: a bone that was
    not driven keeps it, whatever the pose is.
    """
    pose_bone = armature.pose.bones.get(name)
    if pose_bone is None or pose_bone.parent is None:
        return None
    parent = pose_bone.parent
    return _angle_degrees(pose_bone.tail - pose_bone.head, parent.tail - parent.head)


def _targets_of(mapping: dict, sources) -> list:
    """The target bones a set of source bones drives."""
    targets = []
    for source in sources:
        value = mapping.get(source)
        if value is None:
            continue
        if isinstance(value, str):
            value = (value,)
        for target in value:
            if target not in targets:
                targets.append(target)
    return targets


def test_offscreen_mask(pose_path: str) -> None:
    """The offscreen mask must mean the same thing on every rig.

    The retargeter masks a bone that falls out of the frame by writing the
    rotation of its parent into it: the bone keeps the rest angle it has
    against its parent instead of following a prediction nobody can see.
    The add-on has to reproduce that on every rig.

    A rig that splits a segment over several bones - the reference rig
    splits the shin over two bones while Rigify drives it with one control -
    has to fall back to the bones of the segment that *were* seen.  When the
    whole segment is masked, every rig keeps the rest angle.
    """
    with open(pose_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    base = (data.get("people") or [data])[0]
    pose = copy.deepcopy(base)

    rotations = pose["bone_world_rotations"]
    parents = pose.get("bone_parents") or {}
    visibility = pose.get("bone_visibility") or {}

    def mask(name: str) -> None:
        """Masks a bone the way the retargeter does: the parent's rotation."""
        visibility[name] = False
        parent = parents.get(name)
        if parent and parent in rotations:
            rotations[name] = list(rotations[parent])

    # The whole shin falls out of the frame.
    for side in ("L", "R"):
        mask(f"lowerleg01.{side}")
        mask(f"lowerleg02.{side}")

    # Only the second bone of the left forearm is masked: the segment is
    # still seen through the first bone.
    mask("lowerarm02.L")

    pose["offscreen_masked"] = True
    pose["bone_visibility"] = visibility

    positions = _reference_positions()
    reference = _reference_rig(pose, positions)
    rigify = _rigify_rig(positions)

    try:
        reference_names = [bone.name for bone in reference.pose.bones]
        rigify_names = [bone.name for bone in rigify.pose.bones]

        reference_mapping = _identity_mapping(reference_names)
        rigify_mapping = rigs.resolve("rigify", rigs.SOURCE_BONES, rigify_names, "")

        masked_sources = ("lowerleg01.L", "lowerleg01.R",
                          "lowerleg02.L", "lowerleg02.R")
        visible_source = "lowerarm01.L"

        # The rest angles of the bones that have to keep them.
        rest_angles = {}
        for label, armature, mapping in (
            ("reference", reference, reference_mapping),
            ("rigify", rigify, rigify_mapping),
        ):
            for source in masked_sources:
                for target in _targets_of(mapping, (source,)):
                    rest_angles[(label, target)] = _relative_angle(armature, target)

        for armature, mapping, source_rig in (
            (reference, reference_mapping, _default_source_rig()),
            (rigify, rigify_mapping, rigs.source_rig_data()),
        ):
            pose_applier.apply_pose(
                armature, pose, mapping, False, source_rig=source_rig
            )
        bpy.context.view_layer.update()

        # The masked segment keeps its rest angle against the parent.
        for (label, target), rest in rest_angles.items():
            check(rest is not None, f"{label}: {target} has no parent")
            if rest is None:
                continue
            posed = _relative_angle(
                {"reference": reference, "rigify": rigify}[label],
                target,
            )
            check(
                posed is not None and abs(posed - rest) < 0.5,
                f"{label}: the masked bone {target} moved from {rest:.2f} to "
                f"{posed:.2f} degrees against its parent",
            )

            # A segment whose bones are all masked is not driven at all.
            pose_bone = {
                "reference": reference, "rigify": rigify
            }[label].pose.bones.get(target)
            check(
                pose_bone is not None and _is_identity(pose_bone),
                f"{label}: the masked bone {target} was driven",
            )

        # The segment that was seen through its other bone is still driven,
        # and both rigs agree on its direction.
        reference_vector = _chain_vector(reference, (visible_source,))
        check(
            reference_vector.length > 1.0e-6,
            "the visible forearm bone is degenerate",
        )
        worst = 0.0
        for label, armature, mapping, targets in (
            ("rigify", rigify, rigify_mapping, ("forearm_fk.L",)),
        ):
            vector = _chain_vector(armature, targets)
            check(
                vector.length > 1.0e-6,
                f"{label}: the masked forearm is degenerate",
            )
            if vector.length <= 1.0e-6:
                continue
            error = _angle_degrees(reference_vector, vector)
            worst = max(worst, error)
            check(
                error < CROSS_RIG_TOLERANCE,
                f"{label}: the masked forearm is {error:.3f} degrees away "
                f"from the visible bone",
            )

        # The forearm has to be off its rest direction: the pose is extreme.
        for label, armature, mapping in (
            ("reference", reference, reference_mapping),
            ("rigify", rigify, rigify_mapping),
        ):
            for target in _targets_of(mapping, (visible_source,)):
                rest = armature.data.bones.get(target)
                if rest is None:
                    continue
                posed_bone = armature.pose.bones.get(target)
                if posed_bone is None:
                    continue
                rest_direction = rest.tail_local - rest.head_local
                error = _angle_degrees(posed_bone.tail - posed_bone.head, rest_direction)
                check(
                    error > 5.0,
                    f"{label}: the forearm {target} did not move at all",
                )

        print(
            f"offscreen mask: {len(rest_angles)} masked bones keep their rest "
            f"angle, the visible forearm agrees within {worst:.4f} degrees"
        )
    finally:
        for armature in (reference, rigify):
            bpy.data.objects.remove(armature, do_unlink=True)


def test_root_height(pose_path: str) -> None:
    """The root height has to land on the pelvis of every rig.

    The height is measured from the bone whose head *is* the pelvis and
    written into the global control of the rig.  Two things have to work on
    every rig: the pelvis has to be found even when the rig does not stand
    on the origin of the file - a rig built around its hips has its feet
    well below the origin - and the offset has to be a world space offset
    even when the armature itself is placed somewhere else in the scene.
    """
    with open(pose_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    base = (data.get("people") or [data])[0]
    pose = _extreme_pose(base)
    positions = _reference_positions()

    reference = _reference_rig(pose, positions)
    rigify = _rigify_rig(positions)

    try:
        # The pelvis of every rig.
        check(
            rigs.root_height_reference(reference.data.bones) == "root",
            "the reference source rig does not measure the height from its root",
        )
        check(
            rigs.root_height_reference(rigify.data.bones) == "torso",
            "the Rigify rig does not measure the height from its torso",
        )

        # A rig that stands around its hips instead of on the origin of the
        # file: the pelvis is still the pelvis.
        shifted_positions = {
            name: (
                (head[0], head[1], head[2] - 0.87),
                (tail[0], tail[1], tail[2] - 0.87),
            )
            for name, (head, tail) in positions.items()
        }
        shifted = _reference_rig(pose, shifted_positions)
        check(
            rigs.root_height_reference(shifted.data.bones) == "root",
            "a rig that stands around its hips has no pelvis to measure from",
        )
        bpy.data.objects.remove(shifted, do_unlink=True)

        # The height is a world space height: the armature may be placed
        # anywhere in the scene.
        expected = (pose.get("bone_translations") or {}).get("root")
        if expected is None:
            return
        height = float(expected[2])

        reference.location = (0.0, 0.0, 0.5)
        names = [bone.name for bone in reference.pose.bones]
        mapping = _identity_mapping(names)
        pose_applier.apply_pose(
            reference,
            pose,
            mapping,
            True,
            source_rig=_default_source_rig(),
        )
        bpy.context.view_layer.update()

        root = reference.pose.bones["root"]
        world_head = reference.matrix_world @ root.head
        check(
            abs(world_head.z - height) < 0.02,
            f"the pelvis sits at {world_head.z:.4f} m, expected {height:.4f} m",
        )

        # The character must not sink into the floor.
        lowest = pose_applier._lowest_z(reference)
        check(
            lowest is None or lowest >= -0.001,
            f"the character sinks {lowest:.4f} m below the floor",
        )

        print(
            f"root height: the pelvis sits at {world_head.z:.4f} m, "
            f"the lowest point at {lowest:.4f} m"
        )
    finally:
        for armature in (reference, rigify):
            bpy.data.objects.remove(armature, do_unlink=True)


def test_face_is_independent_of_the_pose(pose_path: str, face_path: str) -> None:
    """Apply Pose drives the body only; Apply Face is the sole face writer.

    The pose cache may still carry face data from an older estimate.  Apply
    Pose must ignore it, while Apply Face must produce the same shape keys
    no matter which rig carries the body pose.
    """
    from sam3d_blender import estimation

    with open(pose_path, "r", encoding="utf-8") as handle:
        pose_doc = json.load(handle)
    with open(face_path, "r", encoding="utf-8") as handle:
        face_doc = json.load(handle)

    faces = face_doc.get("faces") or []
    if not faces:
        check(False, "the face payload contains no faces")
        return

    base = (pose_doc.get("people") or [pose_doc])[0]
    pose = _extreme_pose(base)
    positions = _reference_positions()

    mesh_data = bpy.data.meshes.new("SAM3DFaceAudit")
    mesh = bpy.data.objects.new("SAM3DFaceAudit", mesh_data)
    bpy.context.collection.objects.link(mesh)
    mesh.shape_key_add(name="Basis")
    keys = {}
    for name in ("jawOpen", "mouthSmileLeft", "browInnerUp"):
        key = mesh.shape_key_add(name=name)
        key.value = 0.0
        keys[name] = key

    settings = bpy.context.scene.sam3d_pose
    settings.face_mesh = mesh

    armatures = {
        "reference": (_reference_rig(pose, positions), "custom"),
        "rigify": (_rigify_rig(positions), "rigify"),
    }

    try:
        # The pose cache deliberately holds face data: Apply Pose has to
        # ignore it and leave the mesh alone.
        estimation.store({"output": {"face": faces}, "pose": pose_doc}, "")
        estimation.clear_face()

        scores = face_applier.scores_from_result(faces[0])
        results = {}
        for label, (armature, preset) in armatures.items():
            settings.armature = armature
            settings.custom_bone_map_path = ""
            settings.rig_preset = preset
            if preset == "custom":
                names = [bone.name for bone in armature.pose.bones]
                settings.custom_bone_map = json.dumps(_identity_mapping(names))

            result = bpy.ops.sam3d.apply_pose()
            check("FINISHED" in result, f"apply_pose ({label}) returned {result}")
            for name, key in keys.items():
                check(
                    abs(key.value) < 1e-6,
                    f"{label}: Apply Pose wrote the face shape key {name}",
                )

            # Applying the cached face is a separate step and must not care
            # which rig was posed before it.
            estimation.store_face(face_doc, "")
            result = bpy.ops.sam3d.apply_face()
            check("FINISHED" in result, f"apply_face ({label}) returned {result}")
            results[label] = {name: key.value for name, key in keys.items()}

            result = bpy.ops.sam3d.reset_face()
            check("FINISHED" in result, f"reset_face ({label}) returned {result}")
            estimation.clear_face()

        expected = {
            name: max(0.0, min(1.0, float(scores.get(name, 0.0))))
            for name in keys
        }
        for label, values in results.items():
            for name, value in values.items():
                check(
                    abs(value - expected[name]) < 1e-5,
                    f"{label}: the shape key {name} is {value}, expected "
                    f"{expected[name]}",
                )

        # Both rigs have to produce exactly the same face.
        reference = results["reference"]
        for label, values in results.items():
            check(
                values == reference,
                f"{label}: the face differs from the reference pose: "
                f"{values} != {reference}",
            )

        print(
            f"face: Apply Pose left the face alone; {len(keys)} shape keys "
            f"are the same for {len(results)} rigs"
        )
    finally:
        settings.armature = None
        settings.face_mesh = None
        settings.custom_bone_map = ""
        settings.custom_bone_map_path = ""
        settings.rig_preset = "rigify"
        estimation.clear()
        estimation.clear_face()
        bpy.data.objects.remove(mesh, do_unlink=True)
        for armature, _preset in armatures.values():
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

    # Every ARKit name - including the neutral coefficient - maps one to one
    # onto a shape key of the same name, with no coefficient left unmatched.
    exact_data = bpy.data.meshes.new("SAM3DTestFaceExact")
    exact = bpy.data.objects.new("SAM3DTestFaceExact", exact_data)
    bpy.context.collection.objects.link(exact)
    exact.shape_key_add(name="Basis")
    for name in face_applier.BLENDSHAPE_NAMES:
        if name == "Basis":
            continue
        exact.shape_key_add(name=name).value = 0.0

    report = face_applier.apply_blendshapes(exact, scores)
    check(
        report["matched"] == len(face_applier.BLENDSHAPE_NAMES),
        f"expected {len(face_applier.BLENDSHAPE_NAMES)} matches, "
        f"got {report['matched']}",
    )
    check(not report["unmatched"], f"unmatched blendshapes: {report['unmatched']}")
    worst = 0.0
    for name in face_applier.BLENDSHAPE_NAMES:
        block = exact.data.shape_keys.key_blocks[name]
        expected = max(0.0, min(1.0, float(scores.get(name, 0.0))))
        worst = max(worst, abs(block.value - expected))
    check(worst < 1e-6, f"a blendshape value is off by {worst:.8f}")

    # Face Strength scales every weight, and the scaled weight is clamped to
    # the slider range of its own shape key.
    block = exact.data.shape_keys.key_blocks["jawOpen"]
    face_applier.apply_blendshapes(exact, {"jawOpen": 0.4}, strength=2.0)
    check(
        abs(block.value - 0.8) < 1e-6,
        f"Face Strength did not scale the weight: {block.value} != 0.8",
    )

    block.slider_max = 0.5
    face_applier.apply_blendshapes(exact, {"jawOpen": 0.4}, strength=2.0)
    check(
        abs(block.value - 0.5) < 1e-6,
        f"the weight is not clamped to slider_max: {block.value} != 0.5",
    )

    block.slider_min = 0.25
    face_applier.apply_blendshapes(exact, {"jawOpen": 0.0}, strength=1.0)
    check(
        abs(block.value - 0.25) < 1e-6,
        f"the weight is not clamped to slider_min: {block.value} != 0.25",
    )
    bpy.data.objects.remove(exact, do_unlink=True)


def test_face_two_step_workflow(face_path: str) -> None:
    """The face panel must work like the pose panel: estimate, then apply."""
    from sam3d_blender import estimation

    with open(face_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    faces = data.get("faces") or []
    if not faces:
        check(False, "the face payload contains no faces")
        return

    mesh_data = bpy.data.meshes.new("SAM3DTestFaceTwoStep")
    mesh = bpy.data.objects.new("SAM3DTestFaceTwoStep", mesh_data)
    bpy.context.collection.objects.link(mesh)
    mesh.shape_key_add(name="Basis")
    key = mesh.shape_key_add(name="Jaw Open")
    key.value = 0.0

    settings = bpy.context.scene.sam3d_pose
    settings.face_mesh = mesh

    estimation.clear_face()
    check(
        not bpy.ops.sam3d.apply_face.poll(),
        "Apply Face must be disabled without a cached estimation",
    )

    # Caching a face estimation must not move a single shape key.
    estimation.store_face(data, "")
    check(
        bpy.ops.sam3d.apply_face.poll(),
        "Apply Face must be enabled with a cached estimation",
    )
    check(
        abs(mesh.data.shape_keys.key_blocks["Jaw Open"].value) < 1e-6,
        "the cached estimation must not touch the mesh",
    )

    result = bpy.ops.sam3d.apply_face()
    check("FINISHED" in result, f"apply_face returned {result}")
    scores = face_applier.scores_from_result(faces[0])
    expected = max(0.0, min(1.0, float(scores.get("jawOpen", 0.0))))
    check(
        abs(mesh.data.shape_keys.key_blocks["Jaw Open"].value - expected) < 1e-5,
        f"Apply Face did not set the shape key: "
        f"{mesh.data.shape_keys.key_blocks['Jaw Open'].value} != {expected}",
    )

    # Reset clears the expression but keeps the cached estimation.
    result = bpy.ops.sam3d.reset_face()
    check("FINISHED" in result, f"reset_face returned {result}")
    check(
        abs(mesh.data.shape_keys.key_blocks["Jaw Open"].value) < 1e-6,
        "Reset Face did not clear the shape key",
    )
    check(
        estimation.get_face() is not None,
        "Reset Face must keep the cached estimation",
    )
    check(
        bpy.ops.sam3d.apply_face.poll(),
        "Apply Face must stay enabled after a reset",
    )

    # Reset Face also returns Face Strength to its neutral value.
    settings.face_strength = 1.5
    result = bpy.ops.sam3d.apply_face()
    check("FINISHED" in result, f"apply_face (strength) returned {result}")
    check(
        abs(settings.face_strength - 1.5) < 1e-6,
        "Apply Face must not change Face Strength",
    )
    result = bpy.ops.sam3d.reset_face()
    check("FINISHED" in result, f"reset_face (strength) returned {result}")
    check(
        abs(settings.face_strength - 1.0) < 1e-6,
        f"Reset Face must return Face Strength to 1.0, got "
        f"{settings.face_strength}",
    )

    # Reset Face must resolve the target like Apply Face: with no Face mesh
    # assigned, the selected mesh is the fallback.
    settings.armature = None
    settings.face_mesh = None
    bpy.context.view_layer.objects.active = mesh
    check(
        bpy.ops.sam3d.reset_face.poll(),
        "Reset Face must be enabled for the active mesh without a Face mesh",
    )

    estimation.clear_face()
    bpy.data.objects.remove(mesh, do_unlink=True)


def test_map_templates() -> None:
    """The New Template buttons must fill the maps from the scene."""
    from sam3d_blender import rigs

    armature = build_armature(
        {"upperarm01.L": "spine01", "head": "spine01"},
        ["spine01", "upperarm01.L", "head"],
    )
    armature_name = armature.name
    bpy.context.view_layer.objects.active = armature

    settings = bpy.context.scene.sam3d_pose
    settings.armature = armature
    settings.rig_preset = "rigify"

    check(
        bpy.ops.sam3d.new_bone_map.poll(),
        "New Template must be available for an armature",
    )
    result = bpy.ops.sam3d.new_bone_map()
    check("FINISHED" in result, f"new_bone_map returned {result}")

    text = settings.custom_bone_map
    check(bool(text), "the bone map template is empty")
    try:
        template = json.loads(text)
    except ValueError as exc:
        check(False, f"the bone map template is not valid JSON: {exc}")
        template = {}

    check(isinstance(template, dict), "the bone map template is not an object")
    check(
        template.get("spine01") == "spine01",
        f"the template misses the matching bones: {template.get('spine01')!r}",
    )
    for source in rigs.SOURCE_BONES:
        check(
            source in template,
            f"the template misses the source bone {source!r}",
        )

    block = bpy.data.texts.get("sam3d_bone_map.json")
    check(block is not None, "the bone map template is not a text block")
    if block is not None:
        check(
            block.as_string().strip() == text.strip(),
            "the text block and the bone map field differ",
        )

    # The shape key template works the same way.
    mesh_data = bpy.data.meshes.new("SAM3DTestTemplateFace")
    mesh = bpy.data.objects.new("SAM3DTestTemplateFace", mesh_data)
    mesh_name = mesh.name
    bpy.context.collection.objects.link(mesh)
    mesh.shape_key_add(name="Basis")
    mesh.shape_key_add(name="Jaw Open")
    settings.face_mesh = mesh

    check(
        bpy.ops.sam3d.new_face_map.poll(),
        "New Template must be available for a mesh",
    )
    result = bpy.ops.sam3d.new_face_map()
    check("FINISHED" in result, f"new_face_map returned {result}")
    try:
        template = json.loads(settings.custom_face_map)
    except ValueError as exc:
        check(False, f"the shape key template is not valid JSON: {exc}")
        template = {}

    check(
        template.get("jawOpen") == "Jaw Open",
        f"the shape key template misses the matching keys: {template.get('jawOpen')!r}",
    )
    check(
        len(template) == len(face_applier.BLENDSHAPE_NAMES),
        f"the shape key template has {len(template)} entries, "
        f"expected {len(face_applier.BLENDSHAPE_NAMES)}",
    )

    # The New Template operators write into the addon maps/ folder; remove
    # those test artefacts so a later package run never ships them.
    from sam3d_blender import operators

    maps_dir = pathlib.Path(operators._maps_dir(create=False))
    for filename in (
        operators._safe_map_filename("bone_map", armature_name),
        operators._safe_map_filename("shape_key_map", mesh_name),
    ):
        (maps_dir / filename).unlink(missing_ok=True)

    settings.custom_bone_map = ""
    settings.custom_bone_map_path = ""
    settings.custom_face_map = ""
    settings.custom_face_map_path = ""
    settings.face_mesh = None
    settings.armature = None
    bpy.data.objects.remove(mesh, do_unlink=True)
    bpy.data.objects.remove(armature, do_unlink=True)


def test_map_file_picker() -> None:
    """The Browse button must load a JSON map from disk."""
    import tempfile

    settings = bpy.context.scene.sam3d_pose
    payload = {"spine01": "spine", "upperarm01.L": ["upperarm01.L", "upperarm02.L"]}

    with tempfile.TemporaryDirectory() as work:
        path = os.path.join(work, "map.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)

        result = bpy.ops.sam3d.select_map_file(filepath=path, target="bone")
        check("FINISHED" in result, f"select_map_file returned {result}")
        check(
            settings.custom_bone_map.strip() == json.dumps(payload),
            f"the bone map was not loaded: {settings.custom_bone_map!r}",
        )

        result = bpy.ops.sam3d.select_map_file(filepath=path, target="shape")
        check("FINISHED" in result, f"select_map_file returned {result}")
        check(
            settings.custom_face_map.strip() == json.dumps(payload),
            f"the shape key map was not loaded: {settings.custom_face_map!r}",
        )

    # A file that is not JSON has to be refused.
    settings.custom_bone_map = ""
    settings.custom_face_map = ""
    with tempfile.TemporaryDirectory() as work:
        path = os.path.join(work, "broken.json")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("{not json")
        try:
            result = bpy.ops.sam3d.select_map_file(filepath=path, target="bone")
        except RuntimeError:
            result = {"CANCELLED"}
        check("CANCELLED" in result, f"a broken map was accepted: {result}")
        check(not settings.custom_bone_map, "a broken map was loaded anyway")


def test_preview_overlay() -> None:
    """The preview must carry the projected spine and transparent padding."""
    from sam3d_blender import previews

    image_path = str(REPO / "engine/tests/assets/portrait.jpg")
    if not os.path.isfile(image_path):
        return

    # A synthetic engine output: one joint in the middle of the image and
    # the camera data that projects it there.
    width = 800
    height = 600
    focal = 400.0
    joints = [[0.0] * 3 for _ in range(127)]
    for index in previews.MHR_SPINE_JOINTS:
        joints[index] = [0.0, float(index) * 0.01, 4.0]
    output = {
        "pred_joint_coords": [joints],
        "focal_length": [focal],
        "pred_cam_t": [[0.0, 0.0, 0.0]],
        "pred_keypoints_2d": [[[0.0, 0.0] for _ in range(70)]],
        "keypoint_confidence": [[1.0] * 70],
        "skeleton_pairs": [],
        "detections": [],
    }

    points = previews._project_mhr_joints(output, width, height)
    check(
        len(points) == len(previews.MHR_SPINE_JOINTS),
        f"the spine has {len(points)} points, expected "
        f"{len(previews.MHR_SPINE_JOINTS)}",
    )
    if len(points) == len(previews.MHR_SPINE_JOINTS):
        first = joints[previews.MHR_SPINE_JOINTS[0]]
        expected_x = focal * (first[0] / first[2]) + width * 0.5
        expected_y = focal * (first[1] / first[2]) + height * 0.5
        check(
            abs(points[0][0] - expected_x) < 1e-3
            and abs(points[0][1] - expected_y) < 1e-3,
            f"the spine is projected to {points[0]}, expected "
            f"({expected_x}, {expected_y})",
        )

    from sam3d_blender import estimation

    cache = estimation.store({"output": output, "pose": {}}, image_path)
    previews.set_estimation(cache, True)
    pixels = previews.slot_pixels("estimation", "estimation")
    check(pixels is not None, "the estimation preview has no pixels")
    if pixels is not None:
        preview_height, preview_width = pixels.shape[:2]
        check(
            preview_width == preview_height,
            f"the preview canvas is not square: {preview_width}x{preview_height}",
        )
        check(
            all(abs(float(value)) < 1e-6 for value in pixels[0, 0]),
            f"the padding is not transparent: {pixels[0, 0]}",
        )
        green = (
            (pixels[:, :, 1] > 0.6)
            & (pixels[:, :, 0] < 0.4)
            & (pixels[:, :, 2] < 0.4)
        )
        check(int(green.sum()) > 10, f"the spine was not drawn: {int(green.sum())}")

    estimation.clear()


def test_inference_job_end_to_end() -> None:
    """The inference job must return a complete, cacheable payload.

    This runs the real engine when the optional model bundle is present and
    checks the documents the extension caches: the retargeted pose and the
    skeleton metadata the preview draws.
    """
    from sam3d_blender import cli, operators

    prefs = operators._preferences(bpy.context)
    if prefs is None:
        return

    bundle, manifest, detector, _face_models = cli.model_paths(
        cli.models_dir(prefs)
    )
    if not os.path.isdir(bundle):
        print("skipping the end-to-end estimate: the model bundle is missing")
        return

    runner = cli.Sam3dCli.from_preferences(prefs)
    if not os.path.isfile(runner.executable):
        print("skipping the end-to-end estimate: the binary is missing")
        return

    image = str(REPO / "engine/tests/assets/portrait.jpg")
    settings = bpy.context.scene.sam3d_pose
    job = operators._inference_job(
        worker_settings=cli.worker_settings(prefs, scene_settings=settings),
        runner=runner,
        image=image,
        bbox=None,
        bundle=bundle,
        manifest=manifest,
        detector=detector,
        hands=False,
        mask_offscreen=False,
    )

    state: dict = {}
    operators._run_inference_job(job, state)
    check(not state.get("error"), f"the inference job failed: {state.get('error')}")

    result = state.get("result") or {}
    output = result.get("output") or {}
    check(len(output.get("skeleton_pairs") or []) == 65, "the result has no skeleton links")
    check(len(output.get("keypoint_names") or []) == 70, "the result has no keypoint names")
    confidence = output.get("keypoint_confidence") or []
    check(
        bool(confidence) and len(confidence[0]) == 70,
        "the result has no per-joint confidence",
    )
    check(bool(result.get("pose")), "the result has no pose document")


def _write_test_image(path: pathlib.Path, file_format: str, width: int = 32,
                      height: int = 24) -> None:
    """Writes a small RGB test image in the given format with Blender."""
    image = bpy.data.images.new("SAM3DTestImage", width=width, height=height, alpha=False)
    pixels = [0.0] * (width * height * 4)
    for index in range(width * height):
        pixels[index * 4 + 0] = (index % width) / float(width)
        pixels[index * 4 + 1] = 0.5
        pixels[index * 4 + 2] = 1.0 - (index % height) / float(height)
        pixels[index * 4 + 3] = 1.0
    image.pixels.foreach_set(pixels)
    image.file_format = file_format
    image.filepath_raw = str(path)
    image.save()
    bpy.data.images.remove(image)


def test_image_conversion() -> None:
    """Formats the engine cannot decode must be converted to a PNG."""
    from sam3d_blender import image_conversion

    with tempfile.TemporaryDirectory(prefix="sam3d_convert_test_") as work:
        folder = pathlib.Path(work)

        for extension, file_format in (
            ("webp", "WEBP"),
            ("tif", "TIFF"),
            ("tiff", "TIFF"),
            ("exr", "OPEN_EXR"),
        ):
            source = folder / f"sample.{extension}"
            _write_test_image(source, file_format)
            if not source.is_file():
                check(False, f"Blender did not write the {extension} file")
                continue

            before = len(bpy.data.images)
            converted = image_conversion.convert_if_needed(str(source))
            check(
                converted != str(source),
                f"a .{extension} file must not be handed to the engine unchanged",
            )
            check(converted.endswith(".png"), "the converted file must be a PNG")
            check(os.path.isfile(converted), "the converted PNG is missing")
            check(
                len(bpy.data.images) == before,
                f"the .{extension} conversion leaked an image datablock",
            )

            # The size must not change: the 2D keypoints of the engine stay
            # valid for the original image.
            probe = bpy.data.images.load(converted, check_existing=False)
            try:
                check(
                    tuple(probe.size) == (32, 24),
                    f"the .{extension} conversion changed the image size",
                )
            finally:
                bpy.data.images.remove(probe)
            check(
                len(bpy.data.images) == before,
                f"the .{extension} check leaked an image datablock",
            )

            # A native file is passed through untouched.
            native = folder / "sample.png"
            _write_test_image(native, "PNG")
            check(
                image_conversion.convert_if_needed(str(native)) == str(native),
                "a PNG must not be converted",
            )

            # The temporary file disappears when the engine is done with it.
            image_conversion.release(converted)
            check(
                not os.path.isfile(converted),
                f"the converted .{extension} PNG was not removed",
            )


def test_converted_images_are_cleaned_up() -> None:
    """The converted files must not survive the cache or the extension."""
    from sam3d_blender import estimation, image_conversion

    with tempfile.TemporaryDirectory(prefix="sam3d_convert_test_") as work:
        source = pathlib.Path(work) / "sample.webp"
        _write_test_image(source, "WEBP")

        directory = image_conversion.managed_directory()
        stale = os.path.join(directory, "stale.png")
        with open(stale, "wb") as handle:
            handle.write(b"not a png")

        # Clearing the cache (which happens when a new image is picked) must
        # remove the leftovers.
        estimation.clear()
        check(not os.path.exists(stale), "the converted files must not survive the cache")

        # A file that is still in use survives the cleanup.
        converted = image_conversion.convert_if_needed(str(source))
        image_conversion.cleanup()
        check(
            os.path.isfile(converted),
            "a converted file that is in use must not be removed",
        )
        image_conversion.release(converted)
        check(
            not os.path.isfile(converted),
            "the converted file was not removed after it was released",
        )


def test_estimate_uses_the_converted_image() -> None:
    """The engine must see the converted PNG, the scene keeps the original."""
    from sam3d_blender import cli, estimation, image_conversion, operators

    prefs = operators._preferences(bpy.context)
    if prefs is None:
        return

    bundle, manifest, detector, _face_models = cli.model_paths(
        cli.models_dir(prefs)
    )
    if not os.path.isdir(bundle):
        print("skipping the converted-image estimate: the model bundle is missing")
        return

    runner = cli.Sam3dCli.from_preferences(prefs)
    if not os.path.isfile(runner.executable):
        print("skipping the converted-image estimate: the binary is missing")
        return

    source = REPO / "engine/tests/assets/portrait.jpg"
    if not os.path.isfile(source):
        return

    with tempfile.TemporaryDirectory(prefix="sam3d_convert_test_") as work:
        # The reference image in a format the engine cannot decode.
        webp = pathlib.Path(work) / "portrait.webp"
        _write_test_image(webp, "WEBP", width=64, height=64)

        converted = image_conversion.convert_if_needed(str(webp))
        check(converted.endswith(".png"), "the converted file must be a PNG")

        settings = bpy.context.scene.sam3d_pose
        job = operators._inference_job(
            worker_settings=cli.worker_settings(prefs, scene_settings=settings),
            runner=runner,
            image=converted,
            bbox=None,
            bundle=bundle,
            manifest=manifest,
            detector=detector,
            hands=False,
            mask_offscreen=False,
        )

        state: dict = {}
        operators._run_inference_job(job, state)
        check(not state.get("error"), f"the inference job failed: {state.get('error')}")
        check(
            not os.path.isfile(converted),
            "the converted PNG must be gone after the inference",
        )

        # The engine really read the converted PNG.
        result = state.get("result") or {}
        output = result.get("output") or {}
        check(
            len(output.get("keypoint_names") or []) == 70,
            "the engine did not decode the converted PNG",
        )

        # The scene keeps the original file; the cache remembers it too.
        estimation.clear()
        settings.image_path = str(webp)
        check(
            settings.image_path == str(webp),
            "the scene must keep the original reference image",
        )
        settings.image_path = ""


def _valid_icons() -> set:
    parameter = bpy.types.UILayout.bl_rna.functions["operator"].parameters["icon"]
    return {item.identifier for item in parameter.enum_items}


def _is_identity(pose_bone) -> bool:
    """True when the bone still carries its rest rotation."""
    return _world_error(pose_bone.rotation_quaternion.to_matrix(), Matrix.Identity(3)) < 1e-6


def test_two_step_workflow(pose_path: str) -> None:
    """Estimate caches the pose, Apply puts it on the rig, Reset clears it."""
    from sam3d_blender import estimation

    with open(pose_path, "r", encoding="utf-8") as handle:
        pose = json.load(handle)

    person = (pose.get("people") or [pose])[0]
    parents = person.get("bone_parents") or {}
    world_raw = person.get("bone_world_rotations") or {}
    names = [name for name in world_raw if name in rigs.SOURCE_BONES]
    armature = build_armature(parents, names)

    settings = bpy.context.scene.sam3d_pose
    settings.armature = armature

    # Without an estimation the apply button stays disabled.
    estimation.clear()
    check(
        not bpy.ops.sam3d.apply_pose.poll(),
        "Apply Pose must be disabled without a cached estimation",
    )

    # Caching an estimation must not move a single bone.
    estimation.store({"output": {}, "pose": pose}, "")
    check(
        bpy.ops.sam3d.apply_pose.poll(),
        "Apply Pose must be enabled with a cached estimation",
    )
    check(
        all(_is_identity(bone) for bone in armature.pose.bones),
        "the cached estimation must not touch the armature",
    )

    result = bpy.ops.sam3d.apply_pose()
    check("FINISHED" in result, f"apply_pose returned {result}")
    bpy.context.view_layer.update()
    moved = [bone for bone in armature.pose.bones if not _is_identity(bone)]
    check(len(moved) > 0, "Apply Pose did not move any bone")

    # Reset clears the rig but keeps the estimation.
    result = bpy.ops.sam3d.reset_pose()
    check("FINISHED" in result, f"reset_pose returned {result}")
    check(
        all(_is_identity(bone) for bone in armature.pose.bones),
        "Reset Pose did not clear the bones",
    )
    check(estimation.get() is not None, "Reset Pose must keep the cached estimation")
    check(
        bpy.ops.sam3d.apply_pose.poll(),
        "Apply Pose must stay enabled after a reset",
    )

    estimation.clear()
    bpy.data.objects.remove(armature, do_unlink=True)


def test_estimate_never_touches_the_rig() -> None:
    """The estimate operator only fills the cache."""
    from sam3d_blender import estimation

    estimation.clear()
    settings = bpy.context.scene.sam3d_pose
    settings.image_path = ""

    # Without a reference image there is nothing to estimate.
    try:
        result = bpy.ops.sam3d.estimate_pose()
    except RuntimeError:
        # Blender raises when the poll of an operator fails.
        result = {"CANCELLED"}
    check("CANCELLED" in result, f"estimate_pose returned {result}")
    check(estimation.get() is None, "a failed estimate must not cache anything")

    # With an image the operator is offered to the artist.
    image_path = str(REPO / "engine/tests/assets/portrait.jpg")
    if os.path.isfile(image_path):
        settings.image_path = image_path
        check(
            bpy.ops.sam3d.estimate_pose.poll(),
            "Estimate Pose must be available for an existing image",
        )
        settings.image_path = ""

    estimation.clear()


def test_previews_leave_nothing_behind() -> None:
    """The previews must not leak image datablocks into the .blend file."""
    from sam3d_blender import estimation, previews

    image_path = str(REPO / "engine/tests/assets/portrait.jpg")
    if not os.path.isfile(image_path):
        return

    before = len(bpy.data.images)
    settings = bpy.context.scene.sam3d_pose
    settings.image_path = image_path
    check(
        len(bpy.data.images) == before,
        "the reference preview leaked an image datablock",
    )

    cache = estimation.store({"output": {}, "pose": {}}, image_path)
    previews.set_estimation(cache, True)
    check(
        len(bpy.data.images) == before,
        "the estimation preview leaked an image datablock",
    )

    estimation.clear()
    settings.image_path = ""


class _MockLayout:
    """A stand-in for bpy.types.UILayout that validates every call.

    Blender only rejects bad keyword arguments when a panel is drawn, so the
    panel is drawn against this mock to catch them in a headless run.
    """

    def __init__(self, icons: set):
        self.icons = icons
        self.operators = []
        self.properties = []
        self.templates = []
        self.sections = []

    def _icon(self, icon):
        if icon is not None:
            check(icon in self.icons, f"unknown UI icon {icon!r}")

    def label(self, text="", icon="NONE", **kwargs):
        self._icon(icon)
        if text:
            self.sections.append(text)

    def prop(self, data, prop, **kwargs):
        self._icon(kwargs.get("icon"))
        self.properties.append(prop)
        text = kwargs.get("text", "")
        if text:
            self.sections.append(text)

    def operator(self, idname, **kwargs):
        self._icon(kwargs.get("icon"))
        self.operators.append(idname)
        check(
            hasattr(bpy.ops, idname.split(".")[0]),
            f"the panel calls the unknown operator {idname!r}",
        )
        return type("_MockOperatorProps", (), {})()

    def row(self, **kwargs):
        return self

    def column(self, **kwargs):
        return self

    def column_flow(self, **kwargs):
        return self

    def box(self, **kwargs):
        return self

    def split(self, **kwargs):
        return self

    def separator(self, **kwargs):
        pass

    def menu(self, **kwargs):
        return self

    def use_property_split(self, *args, **kwargs):
        pass

    def template_list(self, *args, **kwargs):
        pass

    def template_icon_view(self, *args, **kwargs):
        self.templates.append("template_icon_view")


def test_panel_draw() -> None:
    """Every sidebar panel must draw without an invalid argument."""
    icons = _valid_icons()

    scene = bpy.context.scene
    settings = scene.sam3d_pose
    settings.image_path = ""
    settings.last_result = "ok"
    settings.last_face_result = "ok"
    # A mesh target draws the Shape Key Map section regardless of any object
    # left over from another test in the same Blender session.
    settings.armature = None
    settings.face_mesh = None

    # Background Blender has no UI, so its ui_scale and region are zero.
    # The panels need the values a real sidebar has; everything else comes
    # from the real context.
    class _System:
        ui_scale = 1.0

    class _Preferences:
        def __init__(self, real):
            self._real = real
            self.system = _System()

        def __getattr__(self, name):
            return getattr(self._real, name)

    class _Region:
        width = 300
        height = 300

    class _Context:
        def __init__(self, real):
            self._real = real
            self.preferences = _Preferences(real.preferences)
            self.region = _Region()

        def __getattr__(self, name):
            return getattr(self._real, name)

    panel_context = _Context(bpy.context)

    # The sidebar groups the workflow into four top-level panels, in order:
    # Reference, SAM 3D Body, SAM 3D Face and Engine.  The body and face
    # workflows are carried by sub-panels under their parent.
    top_level = (
        sam3d_blender.panels.SAM3D_PT_source,
        sam3d_blender.panels.SAM3D_PT_body,
        sam3d_blender.panels.SAM3D_PT_face,
        sam3d_blender.panels.SAM3D_PT_engine,
    )
    check(
        [panel.bl_label for panel in top_level]
        == ["Reference", "SAM 3D Body", "SAM 3D Face", "Engine"],
        f"the top-level panels are not in order: "
        f"{[panel.bl_label for panel in top_level]}",
    )
    check(
        [panel.bl_order for panel in top_level] == [0, 1, 2, 3],
        f"the top-level panels are out of order: "
        f"{[panel.bl_order for panel in top_level]}",
    )

    sub_panels = (
        (sam3d_blender.panels.SAM3D_PT_pose, "SAM3D_PT_body", 0, "Pose Estimation"),
        (sam3d_blender.panels.SAM3D_PT_rig, "SAM3D_PT_body", 1, "Target Rig"),
        (sam3d_blender.panels.SAM3D_PT_face_estimation, "SAM3D_PT_face", 0, "Face Estimation"),
        (sam3d_blender.panels.SAM3D_PT_face_target, "SAM3D_PT_face", 1, "Face Target"),
    )
    for panel, parent, order, label in sub_panels:
        check(
            getattr(panel, "bl_parent_id", "") == parent,
            f"{panel.__name__} is not a child of {parent}",
        )
        check(panel.bl_order == order, f"{panel.__name__} has the wrong bl_order")
        check(panel.bl_label == label, f"{panel.__name__} has the wrong label")

    # The sidebar is split into one panel per workflow step; draw them in
    # their registered order against the mock so an invalid UI call fails
    # here instead of only inside Blender.
    panels = (
        sam3d_blender.panels.SAM3D_PT_source,
        sam3d_blender.panels.SAM3D_PT_body,
        sam3d_blender.panels.SAM3D_PT_pose,
        sam3d_blender.panels.SAM3D_PT_rig,
        sam3d_blender.panels.SAM3D_PT_face,
        sam3d_blender.panels.SAM3D_PT_face_estimation,
        sam3d_blender.panels.SAM3D_PT_face_target,
        sam3d_blender.panels.SAM3D_PT_engine,
    )
    layout = _MockLayout(icons)
    for panel_class in panels:
        # Blender panel types cannot be instantiated; draw() only needs the
        # layout it would have received from Blender.
        panel = type("_MockPanel", (), {"layout": layout})()
        panel_class.draw(panel, panel_context)

    check(bool(layout.operators), "the panels draw no operator")
    for operator in layout.operators:
        check(
            operator.startswith("sam3d."),
            f"a panel calls the foreign operator {operator!r}",
        )

    # The pose panels must offer the whole workflow in the documented order.
    expected_order = (
        "sam3d.select_image",
        "sam3d.estimate_pose",
        "sam3d.apply_pose",
        "sam3d.reset_pose",
        "sam3d.estimate_face",
        "sam3d.apply_face",
        "sam3d.reset_face",
    )
    positions = [layout.operators.index(name) for name in expected_order
                 if name in layout.operators]
    check(len(positions) == len(expected_order),
          f"the panels miss an operator: {layout.operators}")
    check(positions == sorted(positions),
          f"the panels draw the operators out of order: {layout.operators}")

    expected_sections = (
        "Reference Preview",
        "Options",
        "Estimation Preview",
        "Rig Settings",
        "Face Preview",
        "Face Target",
        "Shape Key Map",
        "Last Face Result",
    )
    section_positions = []
    for name in expected_sections:
        if name not in layout.sections:
            check(False, f"the panels miss the section {name!r}: {layout.sections}")
            continue
        section_positions.append(layout.sections.index(name))
    check(
        section_positions == sorted(section_positions),
        f"the panels draw the sections out of order: {layout.sections}",
    )

    def draw_panel(panel_class):
        """Draw one panel against a fresh mock and return its layout."""
        panel_layout = _MockLayout(icons)
        panel = type("_MockPanel", (), {"layout": panel_layout})()
        panel_class.draw(panel, panel_context)
        return panel_layout

    # The face workflow is split in two: the estimation panel owns the estimate
    # controls (the Options box with the keyframe toggle, Estimate Face and the
    # preview), the target panel owns the apply controls (mesh picker, Shape
    # Key Map, Apply/Reset Face).  The Options box starts collapsed, like Pose
    # Estimation.
    settings.face_options_open = True
    estimation = draw_panel(sam3d_blender.panels.SAM3D_PT_face_estimation)
    check(
        "sam3d.estimate_face" in estimation.operators,
        f"Face Estimation misses Estimate Face: {estimation.operators}",
    )
    check(
        "sam3d.apply_face" not in estimation.operators
        and "sam3d.reset_face" not in estimation.operators,
        f"Face Estimation draws the apply controls: {estimation.operators}",
    )
    check(
        "face_options_open" in estimation.properties,
        f"Face Estimation misses the Options section: {estimation.properties}",
    )
    check(
        "face_strength" in estimation.properties,
        f"Face Estimation misses Face Strength: {estimation.properties}",
    )
    check(
        "insert_keyframe" in estimation.properties,
        f"Face Estimation misses the keyframe toggle: {estimation.properties}",
    )
    check(
        "face_estimation_preview_open" in estimation.properties,
        f"Face Estimation misses the Face Preview: {estimation.properties}",
    )

    target = draw_panel(sam3d_blender.panels.SAM3D_PT_face_target)
    check(
        "sam3d.apply_face" in target.operators
        and "sam3d.reset_face" in target.operators,
        f"Face Target misses the apply controls: {target.operators}",
    )
    check(
        "sam3d.estimate_face" not in target.operators,
        f"Face Target draws the estimate control: {target.operators}",
    )
    check(
        "face_mesh" in target.properties,
        f"Face Target misses the mesh picker: {target.properties}",
    )
    check(
        "face_mapping_open" in target.properties,
        f"Face Target misses the Shape Key Map: {target.properties}",
    )
    settings.face_options_open = False

    # The preferences page must draw as well.
    class _FakePreferences:
        repo_root = ""
        executable = "cuda"
        custom_executable = ""
        provider = "cuda"
        verify_hashes = True
        timeout = 180
        extra_args = ""
        models_root = ""
        models_status = ""
        worker_idle_minutes = 0
        show_advanced = False

    preferences = sam3d_blender.preferences.SAM3D_AP_preferences
    layout = _MockLayout(icons)
    preferences.draw_into(_FakePreferences(), layout, bpy.context)
    check(len(layout.properties) > 0, "the preferences page draws no property")

    # The advanced section is hidden until it is opened.
    check(
        "repo_root" not in layout.properties,
        "the developer checkout is drawn without the advanced section open",
    )
    check(
        "verify_hashes" not in layout.properties,
        "the model hash check is drawn without the advanced section open",
    )

    class _OpenPreferences(_FakePreferences):
        show_advanced = True

    layout = _MockLayout(icons)
    preferences.draw_into(_OpenPreferences(), layout, bpy.context)
    for name in ("repo_root", "executable", "verify_hashes", "timeout",
                 "worker_idle_minutes", "extra_args"):
        check(
            name in layout.properties,
            f"the advanced section misses {name!r}: {layout.properties}",
        )


def test_icons() -> None:
    """Every icon used by the panels must exist in this Blender version."""
    function = bpy.types.UILayout.bl_rna.functions["operator"]
    parameter = function.parameters["icon"]
    valid = {item.identifier for item in parameter.enum_items}
    check("FACE" not in valid, "the icon FACE unexpectedly exists; FACE_MAPS is the safe choice")

    package = REPO / "addon" / "sam3d_blender"
    pattern = re.compile(r'icon\s*=\s*"([^"]+)"')
    for path in sorted(package.glob("*.py")):
        for icon in pattern.findall(path.read_text(encoding="utf-8")):
            check(icon in valid, f"{path.name} uses the unknown icon {icon!r}")


def test_operators_registered() -> None:
    """Every operator the panels call must exist."""
    for name in (
        "estimate_pose",
        "estimate_face",
        "cancel_face_estimate",
        "apply_face",
        "reset_face",
        "reset_pose",
        "detect_repo",
        "detect_models",
        "open_models_folder",
        "download_models",
        "open_preferences",
        "worker_stop",
        "select_image",
        "select_map_file",
        "new_bone_map",
        "new_face_map",
        "cancel_estimate",
        "apply_pose",
    ):
        check(
            hasattr(bpy.types, f"SAM3D_OT_{name}"),
            f"the operator {name} is missing",
        )


def test_preferences_reachable() -> None:
    """Blender must hand the operators the extension preferences.

    This is the regression test for the ``bl_idname = __name__`` bug: with the
    wrong id Blender never binds the AddonPreferences to the add-on entry, so
    ``entry.preferences`` stays None and every operator refuses to run.
    """
    from sam3d_blender import operators

    entry = bpy.context.preferences.addons.get("sam3d_blender")
    check(entry is not None, "the add-on entry was not created")
    if entry is None:
        return

    check(
        entry.preferences is not None,
        "the add-on entry has no preferences; bl_idname does not match the package",
    )
    check(
        sam3d_blender.preferences.SAM3D_AP_preferences.bl_idname
        == sam3d_blender.__package__,
        "bl_idname must be the package name",
    )

    prefs = operators._preferences(bpy.context)
    check(prefs is not None, "_preferences() cannot find the extension preferences")
    if prefs is None:
        return

    # The preferences must carry a usable setup description.
    status = sam3d_blender.cli.describe_setup(prefs)
    check(bool(status["root"]), "the setup status has no repository root")
    check(
        isinstance(sam3d_blender.cli.setup_problems(prefs), list),
        "setup_problems() does not return a list",
    )


def test_detect_repo_operator() -> None:
    """The auto-detect operator must find this checkout."""
    from sam3d_blender import operators

    prefs = operators._preferences(bpy.context)
    if prefs is None:
        check(False, "no preferences to run the auto-detect operator with")
        return

    before = prefs.repo_root
    result = bpy.ops.sam3d.detect_repo()
    check("FINISHED" in result, f"detect_repo returned {result}")
    check(
        sam3d_blender.cli.looks_like_repo(prefs.repo_root),
        f"detect_repo set an invalid repository root: {prefs.repo_root!r}",
    )
    prefs.repo_root = before


# ---------------------------------------------------------------------------
# Pre-refactor A/B regression matrix
#
# ``aec128c`` ("eliminate per-bone depsgraph updates in apply_pose") rewrote the
# way the pose applier batches its evaluations.  This suite loads the modules
# exactly as they were one commit earlier, straight out of git, and drives
# every option combination on both a MakeHuman/MPFB-style full rig (connected
# bones, roll, metacarpals + three-joint finger chains) and a Rigify-style rig.
# Every pose matrix, rotation, location, mesh minimum and keyframe of the two
# versions has to agree, and the face applier is audited the same way.  It is
# the guard that the optimisation is transparent.
# ---------------------------------------------------------------------------

OLD_COMMIT = "aec128c~1"
# The applier math is float32 in Blender, so the two operation orders agree
# only to float32 precision.  These tolerances are the user's thresholds
# (1e-5 m, ~0.001 deg) - the measured worst case is far below them.
_AB_POS_TOL = 1.0e-5       # metres
_AB_ROT_TOL = 1.0e-5       # quaternion component (~0.001 deg)
_AB_VALUE_TOL = 1.0e-6
_OLD_MODULES: dict = {}


def _old_module(name: str):
    """Loads an add-on module as it was before the pose refactor.

    The module is executed with ``__package__ = "sam3d_blender"`` so its
    relative imports (``from . import rigs``) resolve to the current support
    modules; ``rigs`` and ``image_formats`` did not change in the refactor.
    """
    import subprocess
    import types

    if name in _OLD_MODULES:
        return _OLD_MODULES[name]

    source = subprocess.run(
        ["git", "show", f"{OLD_COMMIT}:addon/sam3d_blender/{name}.py"],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    module = types.ModuleType(f"old_{name}")
    module.__package__ = "sam3d_blender"
    module.__file__ = f"<{OLD_COMMIT}:{name}.py>"
    exec(compile(source, f"old_{name}.py", "exec"), module.__dict__)

    if name == "operators":
        # The old operator code must drive the old appliers, not the current
        # ones it happened to import.
        module.pose_applier = _old_module("pose_applier")
        module.face_applier = _old_module("face_applier")

    _OLD_MODULES[name] = module
    return module


def _old_pose():
    return _old_module("pose_applier")


def _quat_delta(first, second) -> float:
    """The largest component difference between two quaternions.

    The components are what the applier actually writes, and they are float32
    in Blender.  Comparing them directly avoids the ``acos`` amplification
    near ``dot == 1``, where a rounding difference of 1e-7 reads as a tenth of
    a degree.
    """
    if sum(a * b for a, b in zip(first, second)) < 0.0:
        second = tuple(-value for value in second)
    return max(abs(a - b) for a, b in zip(first, second))


# -- pose inputs ------------------------------------------------------------


def _full_pose(base: dict) -> dict:
    """The extreme pose extended with the metacarpals.

    ``_extreme_pose`` already adds the thirty finger bones; the eight
    metacarpals are what a MakeHuman/MPFB hand adds on top, and the retargeter
    gives each of them the wrist rotation.
    """
    pose = _extreme_pose(base)
    rotations = pose["bone_world_rotations"]
    parents = pose.setdefault("bone_parents", {})
    for side in ("L", "R"):
        wrist = rotations.get(f"wrist.{side}", [1.0, 0.0, 0.0, 0.0])
        for index in (1, 2, 3, 4):
            name = f"metacarpal{index}.{side}"
            parents[name] = f"wrist.{side}"
            rotations[name] = list(wrist)
    return pose


# Hand and leg joints a low-confidence/offscreen estimate would mask.
_AB_MASKED_BONES = (
    "lowerleg01.L", "lowerleg02.L",
    "lowerleg01.R", "lowerleg02.R",
    "lowerarm02.L",
    "metacarpal1.L",
    "finger5-1.R", "finger5-2.R",
)


def _mask_pose(pose: dict) -> dict:
    """Masks the hand and leg joints the way the retargeter does."""
    pose = copy.deepcopy(pose)
    rotations = pose["bone_world_rotations"]
    parents = pose.get("bone_parents") or {}
    visibility = pose.setdefault("bone_visibility", {})
    for name in _AB_MASKED_BONES:
        if name not in rotations:
            continue
        visibility[name] = False
        parent = parents.get(name)
        if parent and parent in rotations:
            rotations[name] = list(rotations[parent])
    pose["offscreen_masked"] = True
    return pose


def _hands_pose(pose: dict) -> dict:
    """The pose a ``Hands & Fingers`` run without hand capture would emit."""
    pose = copy.deepcopy(pose)
    rotations = pose["bone_world_rotations"]
    for name in list(rotations):
        if name.startswith("finger") or name.startswith("metacarpal"):
            rotations.pop(name, None)
    return pose


# -- rigs -------------------------------------------------------------------


def _build_connected_rig(name: str, bones: dict, parents: dict, roll: float):
    """A full rig with connected bones and a shared roll convention."""
    armature_data = bpy.data.armatures.new(name)
    obj = bpy.data.objects.new(name, armature_data)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")

    for bone_name, (head, tail) in bones.items():
        bone = armature_data.edit_bones.new(bone_name)
        bone.head = head
        bone.tail = tail
        bone.roll = roll

    for bone_name, parent in parents.items():
        if bone_name not in armature_data.edit_bones:
            continue
        child = armature_data.edit_bones[bone_name]
        if parent and parent in armature_data.edit_bones:
            mother = armature_data.edit_bones[parent]
            child.parent = mother
            child.use_connect = (
                Vector(child.head) - Vector(mother.tail)
            ).length < 1.0e-6

    bpy.ops.object.mode_set(mode="OBJECT")
    return obj


def _probe_mesh(armature, name: str, bone: str):
    """A small mesh skinned to one bone, so ``_lowest_z`` has geometry."""
    mesh_data = bpy.data.meshes.new(name)
    verts = [
        (-0.04, -0.04, 0.0), (0.04, -0.04, 0.0),
        (0.04, 0.04, 0.0), (-0.04, 0.04, 0.0),
        (-0.04, -0.04, -0.22), (0.04, -0.04, -0.22),
        (0.04, 0.04, -0.22), (-0.04, 0.04, -0.22),
    ]
    mesh_data.from_pydata(verts, [], [])
    obj = bpy.data.objects.new(name, mesh_data)
    bpy.context.collection.objects.link(obj)
    group = obj.vertex_groups.new(name=bone)
    group.add(list(range(len(verts))), 1.0, "REPLACE")
    modifier = obj.modifiers.new(name="Armature", type="ARMATURE")
    modifier.object = armature
    return obj


# -- snapshots --------------------------------------------------------------


def _clear_animation(armature) -> None:
    armature.animation_data_clear()


def _insert_pose_keyframes(armature, mapping: dict, frame: int) -> None:
    driven: set = set()
    for targets in mapping.values():
        if isinstance(targets, str):
            driven.add(targets)
        else:
            driven.update(targets)
    for pose_bone in armature.pose.bones:
        if pose_bone.name in driven:
            pose_bone.keyframe_insert("rotation_quaternion", frame=frame)


def _snapshot_bones(armature) -> dict:
    snapshot = {}
    for pose_bone in armature.pose.bones:
        snapshot[pose_bone.name] = (
            tuple(pose_bone.matrix.translation),
            tuple(pose_bone.matrix.to_quaternion()),
            tuple(pose_bone.rotation_quaternion),
            tuple(pose_bone.location),
        )
    return snapshot


def _action_fcurves(action):
    if action is None:
        return []
    curves = list(getattr(action, "fcurves", []) or [])
    if curves:
        return curves
    for layer in getattr(action, "layers", []) or []:
        for strip in getattr(layer, "strips", []) or []:
            for bag in getattr(strip, "channelbags", []) or []:
                curves.extend(getattr(bag, "fcurves", []) or [])
    return curves


def _fcurve_map(action) -> dict:
    result = {}
    for fcurve in _action_fcurves(action):
        result[(fcurve.data_path, fcurve.array_index)] = {
            round(point.co[0], 6): round(point.co[1], 9)
            for point in fcurve.keyframe_points
        }
    return result


def _run_ab_pose(module, armature, pose, mapping, source_rig, options, frame):
    _clear_animation(armature)
    applied = module.apply_pose(
        armature,
        pose,
        mapping,
        options["root_height"],
        source_rig=source_rig,
        flatten_hands_to_floor=options["flatten_hands"],
        flatten_feet_to_floor=options["flatten_feet"],
    )
    if options["keyframe"]:
        _insert_pose_keyframes(armature, mapping, frame)
    bpy.context.view_layer.update()
    action = getattr(getattr(armature, "animation_data", None), "action", None)
    return applied, _snapshot_bones(armature), module._lowest_z(armature), _fcurve_map(action)


def _ab_pose_options():
    """Every combination of the six pose options."""
    for hands in (True, False):
        for mask in (False, True):
            for root_height in (False, True):
                for flatten_hands in (False, True):
                    for flatten_feet in (False, True):
                        for keyframe in (False, True):
                            yield {
                                "hands": hands,
                                "mask": mask,
                                "root_height": root_height,
                                "flatten_hands": flatten_hands,
                                "flatten_feet": flatten_feet,
                                "keyframe": keyframe,
                            }


def test_ab_pose_matrix(pose_path: str) -> None:
    """Compares HEAD against the pre-refactor applier over every option."""
    old_pose = _old_pose()

    with open(pose_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    base = (data.get("people") or [data])[0]
    positions = _reference_positions()

    full = _full_pose(base)
    full["source_joint_coords"] = _finger_joint_coords()

    mpfb_names = [name for name in full["bone_world_rotations"] if name in positions]
    mpfb_bones = {name: positions[name] for name in mpfb_names}
    mpfb_parents = {
        name: (full.get("bone_parents") or {}).get(name, "") for name in mpfb_names
    }

    built = []
    try:
        mpfb_old = _build_connected_rig("AB_MPFB_old", mpfb_bones, mpfb_parents, 0.35)
        mpfb_new = _build_connected_rig("AB_MPFB_new", mpfb_bones, mpfb_parents, 0.35)
        rigify_old = _rigify_rig(positions)
        rigify_new = _rigify_rig(positions)
        built = [mpfb_old, mpfb_new, rigify_old, rigify_new]

        probes = [
            _probe_mesh(mpfb_old, "AB_probe_mpfb_old", "root"),
            _probe_mesh(mpfb_new, "AB_probe_mpfb_new", "root"),
            _probe_mesh(rigify_old, "AB_probe_rigify_old", "torso"),
            _probe_mesh(rigify_new, "AB_probe_rigify_new", "torso"),
        ]
        built += probes

        mpfb_mapping = _identity_mapping([bone.name for bone in mpfb_new.pose.bones])
        rigify_names = [bone.name for bone in rigify_new.pose.bones]
        rigify_mapping = rigs.resolve("rigify", rigs.SOURCE_BONES, rigify_names, "")

        cases = (
            ("mpfb", mpfb_old, mpfb_new, mpfb_mapping, _default_source_rig()),
            ("rigify", rigify_old, rigify_new, rigify_mapping, rigs.source_rig_data()),
        )

        frame = 9
        cases_run = 0
        worst_position = 0.0
        worst_angle = 0.0
        worst_lowest = 0.0

        for options in _ab_pose_options():
            pose = full
            if not options["hands"]:
                pose = _hands_pose(pose)
            if options["mask"]:
                pose = _mask_pose(pose)

            for label, old_rig, new_rig, mapping, source_rig in cases:
                tag = f"pose {label} {options}"
                try:
                    old_applied, old_snap, old_low, old_curves = _run_ab_pose(
                        old_pose, old_rig, pose, mapping, source_rig, options, frame
                    )
                    new_applied, new_snap, new_low, new_curves = _run_ab_pose(
                        pose_applier, new_rig, pose, mapping, source_rig, options, frame
                    )
                except Exception as exc:  # noqa: BLE001 - reported as a failure
                    check(False, f"{tag}: raised {exc!r}")
                    continue

                cases_run += 1
                check(old_applied == new_applied,
                      f"{tag}: applied {old_applied} vs {new_applied}")

                for name in set(old_snap) | set(new_snap):
                    before = old_snap.get(name)
                    after = new_snap.get(name)
                    if before is None or after is None:
                        check(False, f"{tag}: bone {name} missing on one side")
                        continue
                    position_delta = max(
                        abs(a - b) for a, b in zip(before[0], after[0])
                    )
                    location_delta = max(
                        abs(a - b) for a, b in zip(before[3], after[3])
                    )
                    matrix_delta = _quat_delta(before[1], after[1])
                    rotation_delta = _quat_delta(before[2], after[2])
                    worst_position = max(worst_position, position_delta, location_delta)
                    worst_angle = max(worst_angle, matrix_delta, rotation_delta)
                    if (
                        position_delta > _AB_POS_TOL
                        or location_delta > _AB_POS_TOL
                        or matrix_delta > _AB_ROT_TOL
                        or rotation_delta > _AB_ROT_TOL
                    ):
                        check(
                            False,
                            f"{tag}: {name} differs by "
                            f"{position_delta:.3e} m / "
                            f"{max(matrix_delta, rotation_delta):.3e} q",
                        )

                if old_low is not None and new_low is not None:
                    delta = abs(old_low - new_low)
                    worst_lowest = max(worst_lowest, delta)
                    if delta > _AB_POS_TOL:
                        check(False, f"{tag}: lowest Z differs by {delta:.3e} m")

                if set(old_curves) != set(new_curves):
                    check(
                        False,
                        f"{tag}: keyframe channels differ "
                        f"({len(old_curves)} vs {len(new_curves)})",
                    )
                else:
                    for channel, old_points in old_curves.items():
                        new_points = new_curves[channel]
                        if set(old_points) != set(new_points):
                            check(False, f"{tag}: keyframe frames differ on {channel}")
                            continue
                        for key, value in old_points.items():
                            if abs(value - new_points[key]) > _AB_VALUE_TOL:
                                check(
                                    False,
                                    f"{tag}: keyframe {channel}@{key} "
                                    f"{value} vs {new_points[key]}",
                                )

        print(
            f"A/B pose matrix: {cases_run} cases, worst "
            f"{worst_position:.3e} m / {worst_angle:.3e} q, "
            f"lowest-Z {worst_lowest:.3e} m"
        )
    finally:
        for obj in built:
            bpy.data.objects.remove(obj, do_unlink=True)


# -- face -------------------------------------------------------------------


_AB_ALIAS_KEYS = {
    "jawOpen": "Jaw Open",
    "mouthSmileLeft": "Smile.L",
    "mouthSmileRight": "Smile.R",
    "eyeBlinkLeft": "Blink_L",
    "eyeBlinkRight": "Blink_R",
    "mouthPucker": "Pucker",
    "browDownLeft": "BrowDown_L",
    "browInnerUp": "Brow Raise Inner",
    "cheekPuff": "CheekPuff",
    "noseSneerLeft": "SnearLeft",
}

_AB_CUSTOM_MAP = (
    '{"jawOpen": "k0", "mouthSmileLeft": ["k1", "k2"], '
    '"eyeBlinkLeft": "k3", "browInnerUp": "k4"}'
)


def _ab_shape_key_mesh(name: str, mode: str):
    mesh_data = bpy.data.meshes.new(name)
    mesh = bpy.data.objects.new(name, mesh_data)
    bpy.context.collection.objects.link(mesh)
    mesh.shape_key_add(name="Basis")

    if mode == "exact":
        keys = [n for n in face_applier.BLENDSHAPE_NAMES if n != "Basis"]
    elif mode == "alias":
        keys = list(_AB_ALIAS_KEYS.values()) + ["BrowDownRight", "jawForward"]
    else:  # custom
        keys = ["k0", "k1", "k2", "k3", "k4", "unused"]
    for key_name in keys:
        mesh.shape_key_add(name=key_name).value = 0.0
    return mesh


def _ab_custom_mapping(mode: str) -> str:
    return _AB_CUSTOM_MAP if mode == "custom" else ""


def _fake_context(mesh, armature=None):
    import types

    settings = types.SimpleNamespace(
        face_mesh=mesh,
        armature=armature,
        custom_face_map_path="",
        custom_face_map="",
    )
    scene = types.SimpleNamespace(sam3d_pose=settings)
    return types.SimpleNamespace(scene=scene, active_object=mesh), settings


def _shape_key_values(mesh) -> dict:
    shape_keys = getattr(getattr(mesh, "data", None), "shape_keys", None)
    if shape_keys is None:
        return {}
    return {block.name: float(block.value) for block in shape_keys.key_blocks}


def _shape_key_curves(mesh) -> dict:
    animation = getattr(getattr(mesh, "data", None).shape_keys, "animation_data", None)
    action = getattr(animation, "action", None)
    return _fcurve_map(action)


def test_ab_face_matrix(face_path: str) -> None:
    """Compares HEAD against the pre-refactor face applier."""
    old_face = _old_module("face_applier")

    with open(face_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    faces = data.get("faces") or []
    if not faces:
        check(False, "the face payload contains no faces")
        return
    scores = face_applier.scores_from_result(faces[0])

    cases_run = 0
    worst_value = 0.0
    for mode in ("exact", "alias", "custom"):
        for strength in (0.0, 0.5, 1.0, 1.5):
            for keyframe in (False, True):
                tag = f"face {mode} strength={strength} keyframe={keyframe}"
                old_mesh = _ab_shape_key_mesh(f"AB_face_old_{mode}", mode)
                new_mesh = _ab_shape_key_mesh(f"AB_face_new_{mode}", mode)
                mapping = _ab_custom_mapping(mode)
                try:
                    old_report = old_face.apply_blendshapes(
                        old_mesh, scores, mapping,
                        keyframe=keyframe, frame=5, strength=strength,
                    )
                    new_report = face_applier.apply_blendshapes(
                        new_mesh, scores, mapping,
                        keyframe=keyframe, frame=5, strength=strength,
                    )
                    bpy.context.view_layer.update()
                    cases_run += 1

                    check(
                        old_report["matched"] == new_report["matched"],
                        f"{tag}: matched {old_report['matched']} vs "
                        f"{new_report['matched']}",
                    )
                    check(
                        old_report["unmatched"] == new_report["unmatched"],
                        f"{tag}: unmatched blendshapes differ",
                    )

                    old_values = _shape_key_values(old_mesh)
                    new_values = _shape_key_values(new_mesh)
                    if set(old_values) != set(new_values):
                        check(False, f"{tag}: shape key sets differ")
                    for key, value in old_values.items():
                        if key not in new_values:
                            continue
                        delta = abs(value - new_values[key])
                        worst_value = max(worst_value, delta)
                        if delta > _AB_VALUE_TOL:
                            check(
                                False,
                                f"{tag}: shape key {key} {value} vs "
                                f"{new_values[key]}",
                            )

                    old_curves = _shape_key_curves(old_mesh)
                    new_curves = _shape_key_curves(new_mesh)
                    if set(old_curves) != set(new_curves):
                        check(False, f"{tag}: keyframe channels differ")
                    else:
                        for channel, old_points in old_curves.items():
                            new_points = new_curves[channel]
                            if set(old_points) != set(new_points):
                                check(False, f"{tag}: keyframe frames differ")
                                continue
                            for key, value in old_points.items():
                                if abs(value - new_points[key]) > _AB_VALUE_TOL:
                                    check(
                                        False,
                                        f"{tag}: keyframe {channel}@{key} differs",
                                    )
                finally:
                    bpy.data.objects.remove(old_mesh, do_unlink=True)
                    bpy.data.objects.remove(new_mesh, do_unlink=True)

    # The panel warning has to be identical too.
    _test_ab_face_warning()

    print(
        f"A/B face matrix: {cases_run} cases, worst shape-key delta "
        f"{worst_value:.3e}"
    )


def _test_ab_face_warning() -> None:
    from sam3d_blender import operators as new_operators

    old_operators = _old_module("operators")

    for mode in ("exact", "alias", "custom"):
        mesh = _ab_shape_key_mesh(f"AB_warning_{mode}", mode)
        try:
            context, settings = _fake_context(mesh)
            settings.custom_face_map = _ab_custom_mapping(mode)
            old_message = old_operators.face_mode_warning(context, settings)
            new_message = new_operators.face_mode_warning(context, settings)
            check(
                old_message == new_message,
                f"face_mode_warning {mode}: {old_message!r} vs {new_message!r}",
            )
        finally:
            bpy.data.objects.remove(mesh, do_unlink=True)

    # A mesh with no ARKit shape keys warns, and an unreadable custom map warns
    # about the map - both have to read the same on the two versions.
    empty_data = bpy.data.meshes.new("AB_warning_empty")
    empty = bpy.data.objects.new("AB_warning_empty", empty_data)
    bpy.context.collection.objects.link(empty)
    empty.shape_key_add(name="Basis")
    empty.shape_key_add(name="unrelated").value = 0.0
    try:
        context, settings = _fake_context(empty)
        settings.custom_face_map = "this is not json"
        old_message = old_operators.face_mode_warning(context, settings)
        new_message = new_operators.face_mode_warning(context, settings)
        check(
            old_message == new_message,
            f"face_mode_warning unreadable map: {old_message!r} vs {new_message!r}",
        )
    finally:
        bpy.data.objects.remove(empty, do_unlink=True)


def main() -> int:
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    assets = pathlib.Path(__file__).resolve().parent / "assets"
    if len(args) < 2:
        # Fall back to the captured fixtures so the test runs without the
        # SAM 3D Body model bundle.
        args = [str(assets / "pose_fixture.json"), str(assets / "face_fixture.json")]

    # The extension must import and register cleanly inside Blender.
    check(hasattr(sam3d_blender, "register"), "the extension does not expose register()")

    registered = False
    try:
        # Enable it the way Blender does, so that the add-on entry and the
        # preferences object are created exactly like in a real install.
        import addon_utils

        addon_utils.enable("sam3d_blender", default_set=True, persistent=False)
        registered = True
    except Exception as exc:  # noqa: BLE001
        check(False, f"enabling the extension failed: {exc}")

    if not registered:
        try:
            sam3d_blender.register()
            registered = True
        except Exception as exc:  # noqa: BLE001
            check(False, f"register() failed: {exc}")

    test_icons()
    if registered:
        test_operators_registered()
        test_preferences_reachable()
        test_detect_repo_operator()
        test_panel_draw()
        test_two_step_workflow(args[0])
        test_estimate_never_touches_the_rig()
        test_previews_leave_nothing_behind()
        test_image_conversion()
        test_converted_images_are_cleaned_up()
        test_inference_job_end_to_end()
        test_estimate_uses_the_converted_image()
    test_pose_application(args[0])
    test_pose_application_with_rest_orientations(args[0])
    test_pose_application_with_source_rig(args[0])
    test_distal_directions(args[0])
    test_finger_directions(args[0])
    test_flatten_to_floor(args[0])
    test_cross_rig_equivalence(args[0])
    test_generated_rigify_rig(args[0])
    test_mixamo_custom_rig(args[0])
    test_offscreen_mask(args[0])
    test_root_height(args[0])
    test_ab_pose_matrix(args[0])
    test_ab_face_matrix(args[1])
    test_face_application(args[1])
    if registered:
        test_face_is_independent_of_the_pose(args[0], args[1])
        test_face_two_step_workflow(args[1])
        test_map_templates()
        test_map_file_picker()
        test_preview_overlay()

    # The directory of the converted images must be known before the
    # extension is disabled, so the cleanup can be checked.
    conversion_directory = sam3d_blender.image_conversion._TEMP_DIR

    if FAILURES:
        for message in FAILURES:
            print("FAIL:", message)
        print(f"{len(FAILURES)} check(s) failed")
        return 1

    if registered:
        try:
            import addon_utils

            addon_utils.disable("sam3d_blender", default_set=True)
        except Exception:  # noqa: BLE001
            sam3d_blender.unregister()

        # The previews must be gone when the extension is disabled.
        check(
            not sam3d_blender.previews._COLLECTIONS,
            "the preview collections were not released",
        )
        check(
            not hasattr(bpy.types.WindowManager, "sam3d_reference_preview"),
            "the preview properties were not removed",
        )
        check(
            sam3d_blender._on_load_post not in bpy.app.handlers.load_post,
            "the load handler was not removed",
        )
        check(
            conversion_directory is None
            or not os.path.isdir(conversion_directory),
            "the directory of the converted images was not removed",
        )

    if FAILURES:
        for message in FAILURES:
            print("FAIL:", message)
        print(f"{len(FAILURES)} check(s) failed")
        return 1

    print("Blender integration test passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
