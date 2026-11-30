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

import math

import bpy
from mathutils import Matrix, Quaternion, Vector

from . import rigs


def _world_rotations(pose_data: dict) -> dict:
    """Returns {bone_name: Matrix} of the world frame deltas."""
    raw = pose_data.get("bone_world_rotations") or {}
    rotations = {}
    for name, values in raw.items():
        if len(values) == 4:
            w, x, y, z = values
            rotations[name] = Quaternion((w, x, y, z)).to_matrix()
    return rotations


def _masked_sources(pose_data: dict) -> set:
    """The source bones the retargeter replaced by their parent's rotation.

    With ``Mask offscreen bones`` on, a bone that falls outside the frame
    keeps the rest angle it has against its parent: the retargeter writes the
    parent's world rotation into it.  Feeding that rotation to the target
    bone would still swing it, because the target's own rest direction
    differs from the source's - Mixamo's foot does not point where the
    MakeHuman foot points.  Such a bone is therefore left out of the pose
    altogether and the target keeps its rest angle, which is what "masked"
    has to mean for every rig.

    A bone is recognised by the pair the retargeter emits for it: it reports
    itself invisible and carries exactly its parent's world rotation.
    Payloads without visibility information mask nothing.
    """
    if not pose_data.get("offscreen_masked"):
        return set()

    rotations = pose_data.get("bone_world_rotations") or {}
    parents = pose_data.get("bone_parents") or {}
    visibility = pose_data.get("bone_visibility") or {}

    masked = set()
    for name, values in rotations.items():
        if visibility.get(name) is not False:
            continue
        parent = parents.get(name)
        inherited = rotations.get(parent) if parent else None
        if inherited is not None and list(values) == list(inherited):
            masked.add(name)
    return masked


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


def _pick_primary_sources(
    mapping: dict,
    pose_data: dict,
    chains: dict | None = None,
) -> dict:
    """For every target bone, the deepest source bone that maps onto it.

    A source bone may be mapped onto more than one target; the value of the
    mapping is then a list of target names.  `chains` overrides the mapping
    when the source rig declares the segments of the skeleton: every bone of
    a segment follows the rotation of the segment's deepest source bone.
    Sources that are not part of `mapping` - the masked ones - are skipped,
    so a target whose deepest source is offscreen still falls back to a
    source that was seen.
    """
    depths = _source_depths(pose_data)

    if chains is None:
        chains = {}
        for source, targets in mapping.items():
            if isinstance(targets, str):
                targets = (targets,)
            for target in targets:
                chains.setdefault(target, []).append(source)

    primary: dict[str, str] = {}
    best: dict[str, int] = {}

    for target, chain in chains.items():
        for source in chain:
            if source not in mapping:
                continue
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


def _chain_predicted_direction(chain: list, positions: dict, deltas: dict) -> Vector | None:
    """The world direction the source chain points at once it is posed.

    Every bone of the chain contributes its own delta, so a chain that
    bends *inside* one target bone still reports that bend: the target
    follows the chord of the posed chain rather than the rotation of its
    deepest source bone alone.  A source bone without a delta stays at
    rest, which is what the reference rig of the integration test does.
    """
    total = Vector((0.0, 0.0, 0.0))
    for name in chain:
        entry = positions.get(name)
        if entry is None:
            return None
        head, tail = entry
        segment = Vector(tail) - Vector(head)
        delta = deltas.get(name)
        total += delta @ segment if delta is not None else segment
    if total.length < 1.0e-6:
        return None
    total.normalize()
    return total


def _swing_between(source: Vector, target: Vector, fallback_axis: Vector) -> Matrix | None:
    """The rotation that takes `source` onto `target`, or None if it is none.

    ``rotation_difference`` picks an arbitrary axis when the two directions
    are opposite, which would flip the bone around at random; the near-180
    case therefore rotates about a perpendicular of its own instead.
    """
    dot = max(-1.0, min(1.0, source.dot(target)))
    if dot > 1.0 - 1.0e-9:
        return None
    if dot < -1.0 + 1.0e-9:
        axis = fallback_axis.cross(source)
        if axis.length < 1.0e-6:
            axis = source.cross(Vector((1.0, 0.0, 0.0)))
            if axis.length < 1.0e-6:
                axis = source.cross(Vector((0.0, 0.0, 1.0)))
        axis.normalize()
        return Quaternion(axis, math.pi).to_matrix()
    return source.rotation_difference(target).to_matrix()


def _predict_chord(base: Matrix, chain: list, positions: dict, deltas: dict) -> Matrix:
    """Rewrites the rest matrix so ``deepest_delta @ base`` aims the bone
    along the posed chord of its chain.

    The caller forms ``desired = delta @ base`` with the world delta of the
    chain's deepest source bone.  Substituting ``base = D^-1 S D base`` makes
    that ``S D base``, and ``S`` is the swing from ``D @ rest_chord`` to the
    chain's posed chord, so the result points exactly along the chord while
    keeping the target's own roll.  For a chain of one bone - and for a
    chain whose delta is the whole story anyway - ``S`` is the identity and
    the matrix comes back unchanged, which is what keeps the Rigify and
    MakeHuman behaviour byte for byte the same.
    """
    delta = deltas.get(chain[-1])
    if delta is None:
        return base

    direction = base @ Vector((0.0, 1.0, 0.0))
    predicted = _chain_predicted_direction(chain, positions, deltas)
    if predicted is None:
        return base

    swing = _swing_between(delta @ direction, predicted, direction)
    if swing is None:
        return base
    return delta.inverted() @ swing @ delta @ base


def _source_rest_matrices(
    source_rig: dict | None,
    target_rest: dict,
    deltas: dict | None = None,
) -> dict:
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
    predicted_chord = bool(source_rig.get("predicted_chord"))
    deltas = deltas or {}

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
        base = align.to_matrix() @ rest

        if predicted_chord:
            base = _predict_chord(base, chain, positions, deltas)

        matrices[name] = base

    return matrices


def _source_chains(source_rig: dict) -> dict:
    """The source bones behind every target bone, shallowest first.

    `source_rig` carries the bone mapping and the hierarchy of the source
    rig; the chains are what the target bone stands for.

    A segment of the source skeleton may be represented by several target
    bones: the MakeHuman rig keeps every bone of a segment while Rigify and
    Mixamo drive the whole segment with a single control.  The chain of a
    segment is then the same for all of its target bones, so that every bone
    of the segment follows the direction of the segment's chord and the
    presets end up with the same world space directions.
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

    result = {
        target: [source for _depth, source in sorted(entries)]
        for target, entries in chains.items()
    }

    # The explicit segment table wins over the mapping: the source bones of
    # a segment always belong together, no matter how the target rig names
    # the bones that stand for them.
    for sources in (source_rig.get("segments") or {}).values():
        if not sources:
            continue
        targets: list = []
        for source in sources:
            mapped = mapping.get(source)
            if mapped is None:
                continue
            if isinstance(mapped, str):
                mapped = (mapped,)
            for target in mapped:
                if target not in targets:
                    targets.append(target)
        if not targets:
            continue
        ordered = sorted(sources, key=lambda name: depths.get(name, 0))
        for target in targets:
            result[target] = ordered

    return result


def _lowest_z(armature) -> float | None:
    """Lowest world point of the geometry this armature deforms.

    The ground is a plane at ``z = 0``, so a character only stands on it
    when its lowest vertex reaches that plane.  The mesh is what the viewer
    sees and it hangs further down than any bone - the heel sits below the
    toe bone - so it is preferred; a rig with no mesh attached falls back to
    the skeleton.

    Everything is measured in world space: the armature does not have to
    stand on the origin of the file.
    """
    meshes = [
        obj
        for obj in bpy.data.objects
        if obj.type == "MESH"
        and any(
            modifier.type == "ARMATURE" and modifier.object is armature
            for modifier in obj.modifiers
        )
    ]
    depsgraph = None
    lowest = None
    for obj in meshes:
        if depsgraph is None:
            depsgraph = bpy.context.evaluated_depsgraph_get()
        evaluated = obj.evaluated_get(depsgraph)
        matrix = evaluated.matrix_world
        vertices = evaluated.data.vertices
        if not vertices:
            continue
        if matrix == Matrix.Identity(4):
            value = min(vertex.co.z for vertex in vertices)
        else:
            value = min((matrix @ vertex.co).z for vertex in vertices)
        if lowest is None or value < lowest:
            lowest = value
    if lowest is not None:
        return lowest

    matrix = armature.matrix_world
    points = [
        value
        for pb in armature.pose.bones
        for value in ((matrix @ pb.head).z, (matrix @ pb.tail).z)
    ]
    return min(points) if points else None


def _apply_root_height(armature, height: float) -> str | None:
    """Lifts the rig so that the pelvis sits at `height` metres.

    The retargeter reports the height of the pelvis joint, so the offset is
    measured from the bone whose rest head is the pelvis - see
    :func:`rigs.root_height_reference` - and written into a parentless global
    control, which is what :func:`rigs.root_height_carrier` looks for.  The
    offset is a world space vector and the bone's location lives in its own
    rest frame, so it is rotated back into that frame first - and back out
    of the frame of the armature, which does not have to stand on the
    origin either.

    Landing the pelvis on its predicted height is not enough to keep the
    character on the ground, though.  The hip sockets hang off the pelvis,
    so they swing down by several centimetres as soon as it rotates, and a
    leg that straightens out further than the rest pose did reaches below
    the floor plane.  Whatever still pokes through the ground after the
    height has been set is therefore lifted back onto it.

    Returns the bone that was moved, or None when the rig has no usable pair.
    """
    bones = armature.data.bones
    reference = rigs.root_height_reference(bones)
    carrier = rigs.root_height_carrier(bones)
    if reference is None or carrier is None:
        return None
    pb = armature.pose.bones.get(carrier)
    reference_bone = armature.pose.bones.get(reference)
    if pb is None or reference_bone is None:
        return None

    world = armature.matrix_world
    rest = pb.bone.matrix_local.to_3x3()

    # The pelvis in world space: the predicted height is a height above the
    # floor and the rig does not have to stand on the origin of the file.
    pelvis = world @ reference_bone.head
    offset = Vector((0.0, 0.0, float(height) - pelvis.z))
    if offset.length >= 1.0e-9:
        local = world.to_3x3().inverted() @ offset
        pb.location = rest.inverted() @ local
        _refresh()

    # The rig has to end up standing on the floor, not sunk into it.
    lowest = _lowest_z(armature)
    if lowest is not None and lowest < 0.0:
        correction = world.to_3x3().inverted() @ Vector((0.0, 0.0, -lowest))
        pb.location = pb.location + rest.inverted() @ correction
        _refresh()

    return carrier


def apply_pose(
    armature,
    pose_data: dict,
    mapping: dict,
    apply_root_height: bool = False,
    source_rig: dict | None = None,
    rest_matrices: dict | None = None,
) -> int:
    """Applies `pose_data` to `armature` using the bone name `mapping`.

    `mapping` maps the source bone names of the pose onto the rig's bone
    names; a source that drives several controls - the forefoot toes, or
    both layers of a Rigify spine - carries a list of them, and every one of
    them is driven by that source's rotation.  `source_rig` describes the
    rig the deltas are relative to; it holds the bone positions of that rig,
    so target bones follow the source chains' directions while preserving
    their own roll convention.  Returns the number of bones that were
    driven.
    """
    if not mapping:
        raise ValueError("The bone map is empty; check the rig preset")

    deltas = _world_rotations(pose_data)
    masked = _masked_sources(pose_data)
    if masked and set(mapping) - masked:
        # Masked sources are dropped from the search for the bone that drives
        # a target, so a target whose deepest source is offscreen still falls
        # back to a source that was seen.  The full map stays in place for
        # the chains, whose rest positions are valid either way.
        driving = {source: targets for source, targets in mapping.items()
                   if source not in masked}
    else:
        driving = mapping

    if source_rig:
        source_rig = dict(source_rig)
        source_rig["mapping"] = mapping
        source_rig["depths"] = _source_depths(pose_data)

    chains = _source_chains(source_rig) if source_rig else {}
    primary = _pick_primary_sources(driving, pose_data, chains or None)

    target_rest = {
        pb.name: pb.bone.matrix_local.to_3x3() for pb in armature.pose.bones
    }
    computed = _source_rest_matrices(source_rig, target_rest, deltas)
    if rest_matrices:
        computed.update(rest_matrices)
    rest_matrices = computed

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

            # The children need the new orientation of this bone.
            _refresh()

        if not changed:
            break

    _apply_mpfb_refinements(armature)

    if apply_root_height and root_translation is not None:
        _apply_root_height(armature, float(root_translation[2]))

    return applied


def unmapped_bones(mapping: dict, pose_data: dict) -> list:
    """The pose bones that the rig preset could not resolve."""
    return sorted(name for name in (pose_data.get("bone_world_rotations") or {}) if name not in mapping)

def _swing_twist_y(q: Quaternion) -> tuple[Quaternion, Quaternion]:
    """Decomposes quaternion `q` into (swing, twist) around the local Y axis."""
    twist = Quaternion((q.w, 0.0, q.y, 0.0))
    if twist.magnitude < 1.0e-6:
        twist = Quaternion((1.0, 0.0, 0.0, 0.0))
    else:
        twist.normalize()
    swing = q @ twist.inverted()
    swing.normalize()
    return swing, twist


def _apply_mpfb_refinements(armature) -> None:
    """Distributes twist across MPFB split-limb bones, lifts clavicles, and syncs IK helpers."""
    pbones = armature.pose.bones
    ident = Quaternion((1.0, 0.0, 0.0, 0.0))

    for side in ("L", "R"):
        clav = pbones.get(f"clavicle.{side}")
        shld = pbones.get(f"shoulder01.{side}")
        u1 = pbones.get(f"upperarm01.{side}")
        if clav is not None and u1 is not None:
            u_swing, _ = _swing_twist_y(u1.rotation_quaternion)
            clav_lift = ident.slerp(u_swing, 0.25)
            clav.rotation_quaternion = clav.rotation_quaternion @ clav_lift
            if shld is not None:
                shld.rotation_quaternion = shld.rotation_quaternion @ ident.slerp(u_swing, 0.10)
            u1.rotation_quaternion = clav_lift.inverted() @ u1.rotation_quaternion

        for seg in ("upperarm", "lowerarm", "upperleg"):
            b1 = pbones.get(f"{seg}01.{side}")
            b2 = pbones.get(f"{seg}02.{side}")
            if b1 is None or b2 is None:
                continue
            if any(c.type in ("COPY_ROTATION", "IK") and not c.mute for c in b2.constraints):
                continue
            swing1, twist1 = _swing_twist_y(b1.rotation_quaternion)
            t_prox = ident.slerp(twist1, 0.35)
            t_dist = ident.slerp(twist1, 0.65)
            b1.rotation_quaternion = swing1 @ t_prox
            b2.rotation_quaternion = t_dist @ b2.rotation_quaternion

    _refresh()

    ik_pairs = [
        ("hand_ik.L", "wrist.L"),
        ("hand_ik.R", "wrist.R"),
        ("elbow_ik.L", "lowerarm01.L"),
        ("elbow_ik.R", "lowerarm01.R"),
        ("foot_ik.L", "foot.L"),
        ("foot_ik.R", "foot.R"),
        ("knee_ik.L", "lowerleg01.L"),
        ("knee_ik.R", "lowerleg01.R"),
    ]
    moved_ik = False
    for ik_name, target_name in ik_pairs:
        ik_pb = pbones.get(ik_name)
        tgt_pb = pbones.get(target_name)
        if ik_pb is None or tgt_pb is None:
            continue
        rest_mat = ik_pb.bone.matrix_local
        if ik_pb.parent is not None:
            parent_mat = ik_pb.parent.matrix @ ik_pb.parent.bone.matrix_local.inverted() @ rest_mat
        else:
            parent_mat = rest_mat
        ik_pb.location = parent_mat.inverted() @ tgt_pb.head
        if "hand_ik" in ik_name or "foot_ik" in ik_name:
            desired_world = tgt_pb.matrix.to_3x3()
            ik_pb.rotation_quaternion = (parent_mat.to_3x3().inverted() @ desired_world).to_quaternion()
        moved_ik = True


    if moved_ik:
        _refresh()
