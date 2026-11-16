"""Applies a SAM 3D pose to a Blender armature.

The ``sam3d-cli`` retargeter emits world quaternions in the MakeHuman frame.
Blender expects a rotation that is relative to the bone's own rest frame, so
the world rotation is converted to a local rotation and then conjugated with
the bone's rest matrix:

    r_pb = rest_matrix^-1 * r_local * rest_matrix

The bone names are translated through a rig preset (see :mod:`rigs`), so the
same code drives a MakeHuman armature, a Rigify armature or a custom one.
"""

from __future__ import annotations

from mathutils import Matrix, Quaternion, Vector


def _world_rotations(pose_data: dict) -> dict:
    """Returns {bone_name: Matrix} of the world rotations."""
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
    """For every target bone, the deepest source bone that maps onto it."""
    depths = _source_depths(pose_data)
    primary: dict[str, str] = {}
    best: dict[str, int] = {}

    for source, target in mapping.items():
        depth = depths.get(source, 0)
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


def apply_pose(armature, pose_data: dict, mapping: dict, apply_root_height: bool = False) -> int:
    """Applies `pose_data` to `armature` using the bone name `mapping`.

    `mapping` maps the source bone names of the pose onto the rig's bone
    names.  Returns the number of bones that were driven.
    """
    if not mapping:
        raise ValueError("The bone map is empty; check the rig preset")

    world = _world_rotations(pose_data)
    primary = _pick_primary_sources(mapping, pose_data)

    target_world: dict[str, Matrix] = {}
    for target, source in primary.items():
        rotation = world.get(source)
        if rotation is not None:
            target_world[target] = rotation

    if not target_world:
        raise ValueError("The pose does not contain any usable bone rotations")

    root_translation = (pose_data.get("bone_translations") or {}).get("root")

    reset_pose(armature)

    driven = set(target_world)
    applied = 0

    for pb in _hierarchy_order(armature):
        if pb.name not in driven:
            continue

        r_world = target_world[pb.name]

        # The local rotation is relative to the nearest ancestor that is
        # driven as well.
        parent = pb.parent
        while parent is not None and parent.name not in driven:
            parent = parent.parent

        if parent is not None and pb.bone.use_inherit_rotation:
            r_local = target_world[parent.name].inverted() @ r_world
        else:
            r_local = r_world

        rest_matrix = pb.bone.matrix_local.to_3x3()
        r_pb = rest_matrix.inverted() @ r_local @ rest_matrix
        pb.rotation_quaternion = r_pb.to_quaternion()
        applied += 1

        if apply_root_height and pb.name == "root" and root_translation is not None:
            rest_z = pb.bone.head_local.z
            arm_delta = Vector((0.0, 0.0, float(root_translation[2]) - rest_z))
            pb.location = rest_matrix.inverted() @ arm_delta

    return applied


def unmapped_bones(mapping: dict, pose_data: dict) -> list:
    """The pose bones that the rig preset could not resolve."""
    return sorted(name for name in (pose_data.get("bone_world_rotations") or {}) if name not in mapping)
