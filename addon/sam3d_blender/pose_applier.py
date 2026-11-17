"""Applies a SAM 3D pose to a Blender armature.

The ``sam3d-cli`` retargeter works in the MakeHuman frame and emits, for
every bone, a *world frame delta*: the rotation that takes the neutral
orientation of the joint to the predicted one,

    delta = basis * predicted * neutral^T * basis^T

A delta is not an absolute orientation, so it cannot be written into
``pose_bone.rotation_quaternion`` directly.  It has to be applied to the
rest orientation of the bone,

    world_pose = delta * rest

When the target rig is not the MakeHuman rig, the direction of the bone
still comes from the *source* rig because that is the rig the delta is
relative to.  A target bone that stands for a chain of source bones follows
the chain's chord, even when the two rigs rest in different poses - a Rigify
human in the T-pose and a MakeHuman in the A-pose, for example.

The source rig only supplies that direction.  The roll around it remains the
roll of the target bone, because the roll of a bone is a convention of its
rig and the mesh is bound to the target rig.  Mixing the two conventions
twists the mesh around the joint it belongs to.

Blender composes the pose of a bone as

    world_pose = parent_pose * parent_rest^-1 * bone_rest * basis

so the basis that produces the wanted world orientation is

    basis = bone_rest^-1 * parent_rest * parent_pose^-1 * desired_world

The parent rest matrix matters: without it every bone whose rest orientation
differs from its parent's is rotated by the difference, which twists the
whole body.  The bone names are translated through a rig preset (see
:mod:`rigs`), so the same code drives a MakeHuman armature, a Rigify armature
or a custom one.
"""

from __future__ import annotations

import bpy
from mathutils import Matrix, Quaternion, Vector


def _world_rotations(pose_data: dict) -> dict:
    """Returns {bone_name: Matrix} of the world frame deltas."""
    raw = pose_data.get("bone_world_rotations") or {}
    rotations = {}
    for name, values in raw.items():
        if len(values) == 4:
            w, x, y, z = values
            rotations[name] = Quaternion((w, x, y, z)).to_matrix()
    return rotations


def _source_depths(pose_data: dict) -> dict:
    """Depth of every source bone in the MakeHuman hierarchy."""
    parents = pose_data.get("bone_parents") or {}
    rotations = pose_data.get("bone_world_rotations") or {}

    depths: dict[str, int] = {}

    def depth(name: str, guard: int = 0) -> int:
        if name in depths:
            return depths[name]
        if guard > 256 or name not in parents:
            depths[name] = 0
            return 0
        parent = parents.get(name) or ""
        value = 0 if not parent else depth(parent, guard + 1) + 1
        depths[name] = value
        return value

    for name in rotations:
        depth(name)
    return depths


def _pick_primary_sources(mapping: dict, pose_data: dict) -> dict:
    """For every target bone, the deepest source bone that maps onto it.

    A source bone may be mapped onto more than one target; the value of the
    mapping is then a list of target names.
    """
    depths = _source_depths(pose_data)
    primary: dict[str, str] = {}
    best: dict[str, int] = {}

    for source, targets in mapping.items():
        if isinstance(targets, str):
            targets = (targets,)
        depth = depths.get(source, 0)
        for target in targets:
            if target not in best or depth > best[target]:
                best[target] = depth
                primary[target] = source

    return primary


def _hierarchy_order(armature):
    """Pose bones with every parent before its children."""
    ordered = []
    visited = set()

    def visit(pb):
        if pb.name in visited:
            return
        if pb.parent is not None:
            visit(pb.parent)
        visited.add(pb.name)
        ordered.append(pb)

    for pb in armature.pose.bones:
        visit(pb)

    return ordered


def reset_pose(armature) -> None:
    """Clears every pose bone back to the identity rotation."""
    for pb in armature.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        pb.location = Vector((0.0, 0.0, 0.0))


def _parent_world(armature, pb) -> Matrix:
    """The world orientation of the parent of `pb`, constraints included."""
    parent = pb.parent
    if parent is None:
        return Matrix.Identity(3)
    return parent.matrix.to_3x3()


def _refresh() -> None:
    """Evaluates the pose so the next bone sees the new parent orientation.

    A Rigify rig drives its deform bones through constraints, so the parent
    of a control is not at its rest orientation any more once the controls
    above it have been moved.
    """
    try:
        bpy.context.view_layer.update()
    except AttributeError:  # pragma: no cover - no view layer in this context
        pass


# How often the pose is re-derived.  A bone's rotation is computed from the
# world orientation of its parent, and in a Rigify rig that parent is moved
# by a constraint whose target is driven later in the hierarchy.  Re-deriving
# the rotations until they stop changing settles those dependencies.
_MAX_PASSES = 6


def _same_rotation(a: Quaternion, b: Quaternion) -> bool:
    """True when two quaternions describe the same rotation."""
    return abs(a.dot(b)) > 1.0 - 1.0e-9


def _source_rest_matrices(source_rig: dict | None, target_rest: dict) -> dict:
    """The rest orientation to use for every target bone.

    A target bone that stands for a chain of source bones is swung to the
    direction of the chain's *chord*: the direction from the head of the
    first bone of the chain to the tail of the last one.  A Rigify FK
    control spans a whole limb segment while MakeHuman splits that segment
    over two bones, so the control follows the chord and not the direction
    of the lower bone, which is bent in the rest pose.

    The roll around that direction stays the roll of the target bone.  The
    roll of a bone is a convention of its rig and not an anatomical
    direction: the mesh is bound to the target rig and follows its bones,
    so the roll of the source rig must not be mixed in.  The two rigs roll
    their bones very differently - the shoulder of the Rigify rig is rolled
    89 degrees against the shoulder of MakeHuman - and taking the roll of
    the source would wind the mesh around the shoulder joint, which pinches
    it as soon as the arm is raised.
    """
    if not source_rig:
        return {}

    positions = source_rig.get("positions") or {}
    if not positions:
        return {}

    matrices: dict[str, Matrix] = {}
    for name, chain in _source_chains(source_rig).items():
        head = positions.get(chain[0])
        tail = positions.get(chain[-1])
        rest = target_rest.get(name)
        if head is None or tail is None or rest is None:
            continue

        direction = Vector(tail[1]) - Vector(head[0])
        if direction.length < 1.0e-6:
            continue
        direction.normalize()

        # The bone is swung to the direction of the chord; the swing keeps
        # the roll of the target bone, so the bone is not twisted around
        # its own axis.
        axis = rest @ Vector((0.0, 1.0, 0.0))
        align = axis.rotation_difference(direction)
        matrices[name] = align.to_matrix() @ rest

    return matrices


def _source_chains(source_rig: dict) -> dict:
    """The source bones behind every target bone, shallowest first.

    `source_rig` carries the bone mapping and the hierarchy of the source
    rig; the chains are what the target bone stands for.
    """
    mapping = source_rig.get("mapping") or {}
    depths = source_rig.get("depths") or {}

    chains: dict[str, list] = {}
    for source, targets in mapping.items():
        if isinstance(targets, str):
            targets = (targets,)
        depth = depths.get(source, 0)
        for target in targets:
            chains.setdefault(target, []).append((depth, source))

    return {
        target: [source for _depth, source in sorted(entries)]
        for target, entries in chains.items()
    }


def apply_pose(
    armature,
    pose_data: dict,
    mapping: dict,
    apply_root_height: bool = False,
    source_rig: dict | None = None,
) -> int:
    """Applies `pose_data` to `armature` using the bone name `mapping`.

    `mapping` maps the source bone names of the pose onto the rig's bone
    names.  `source_rig` describes the rig the deltas are relative to; it
    holds the bone positions of that rig, so target bones follow the source
    chains' directions while preserving their own roll convention.  Returns
    the number of bones that were driven.
    """
    if not mapping:
        raise ValueError("The bone map is empty; check the rig preset")

    deltas = _world_rotations(pose_data)
    primary = _pick_primary_sources(mapping, pose_data)

    if source_rig:
        source_rig = dict(source_rig)
        source_rig["mapping"] = mapping
        source_rig["depths"] = _source_depths(pose_data)

    target_rest = {
        pb.name: pb.bone.matrix_local.to_3x3() for pb in armature.pose.bones
    }
    rest_matrices = _source_rest_matrices(source_rig, target_rest)

    target_pose: dict[str, tuple] = {}
    for target, source in primary.items():
        delta = deltas.get(source)
        if delta is not None:
            target_pose[target] = (delta, source)

    if not target_pose:
        raise ValueError("The pose does not contain any usable bone rotations")

    root_translation = (pose_data.get("bone_translations") or {}).get("root")

    reset_pose(armature)

    identity = Matrix.Identity(3)
    applied = 0
    previous: dict[str, Quaternion] = {}

    for _pass in range(_MAX_PASSES):
        changed = False

        for pb in _hierarchy_order(armature):
            parent = pb.parent
            rest = pb.bone.matrix_local.to_3x3()
            parent_rest = parent.bone.matrix_local.to_3x3() if parent is not None else identity

            entry = target_pose.get(pb.name)
            if entry is None:
                continue
            delta, _source = entry

            # The delta is a world frame rotation, so it goes on the left of
            # the rest orientation.  The source rig supplies the direction
            # the delta is relative to; the target rig keeps its own roll.
            base = rest_matrices.get(pb.name, rest)
            desired = delta @ base

            if parent is not None and pb.bone.use_inherit_rotation:
                parent_world = _parent_world(armature, pb)
                basis = rest.inverted() @ parent_rest @ parent_world.inverted() @ desired
            else:
                basis = rest.inverted() @ desired

            rotation = basis.to_quaternion()
            old = previous.get(pb.name)
            if old is None or not _same_rotation(old, rotation):
                changed = True
            previous[pb.name] = rotation
            pb.rotation_quaternion = rotation

            if _pass == 0:
                applied += 1
                if apply_root_height and pb.name == "root" and root_translation is not None:
                    rest_z = pb.bone.head_local.z
                    arm_delta = Vector((0.0, 0.0, float(root_translation[2]) - rest_z))
                    pb.location = rest.inverted() @ arm_delta

            # The children need the new orientation of this bone.
            _refresh()

        if not changed:
            break

    return applied


def unmapped_bones(mapping: dict, pose_data: dict) -> list:
    """The pose bones that the rig preset could not resolve."""
    return sorted(name for name in (pose_data.get("bone_world_rotations") or {}) if name not in mapping)
