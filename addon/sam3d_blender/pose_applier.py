"""Applies a SAM 3D pose to a Blender armature.

The ``sam3d-cli`` retargeter works in the source frame and emits, for
every bone, a *world frame delta*: the rotation that takes the neutral
orientation of the joint to the predicted one,

    delta = basis * predicted * neutral^T * basis^T

A delta is not an absolute orientation, so it cannot be written into
``pose_bone.rotation_quaternion`` directly.  It has to be applied to the
rest orientation of the bone,

    world_pose = delta * rest

When the target rig is not the source rig, the direction of the bone
still comes from the *source* rig because that is the rig the delta is
relative to.  A target bone that stands for a chain of source bones follows
the chain's chord, even when the two rigs rest in different poses - a Rigify
human in the T-pose and a source rig in the A-pose, for example.

The source rig only supplies that direction.  The roll around it remains the
roll of the target bone, because the roll of a bone is a convention of its
rig and the mesh is bound to the target rig.  Mixing the two conventions
twists the mesh around the joint it belongs to.

A delta alone cannot describe every source segment.  The foot is a chain of
several MHR joints, and the source rest chord of a bone is not the neutral
direction of the MHR joint it stands for either.  An estimation therefore
carries the predicted joint coordinates as well (see
:func:`rigs.source_directions`), and the distal bones are aimed at the exact
posed segment while keeping the roll the delta produced.

Blender composes the pose of a bone as

    world_pose = parent_pose * parent_rest^-1 * bone_rest * basis

so the basis that produces the wanted world orientation is

    basis = bone_rest^-1 * parent_rest * parent_pose^-1 * desired_world

The parent rest matrix matters: without it every bone whose rest orientation
differs from its parent's is rotated by the difference, which twists the
whole body.  The bone names are translated through a rig preset (see
:mod:`rigs`), so the same code drives a source armature, a Rigify armature
or a custom one.
"""

from __future__ import annotations

import math

import bpy
import numpy as np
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
    differs from the source's - a Rigify foot does not point where the
    source foot points.  Such a bone is therefore left out of the pose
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
    """Depth of every source bone in the source hierarchy."""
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
    """Evaluates the pose once after a batch of bone writes.

    Blender defers pose evaluation until the depsgraph is asked for it, so a
    whole pass can be written into ``rotation_quaternion`` before this costs
    anything.  Calling it per bone made a Rigify apply take seconds; once per
    pass is enough for the constraints to settle.
    """
    try:
        bpy.context.view_layer.update()
    except AttributeError:  # pragma: no cover - no view layer in this context
        pass


def _constrained_bones(armature) -> set:
    """The pose bones whose evaluated matrix can differ from the FK basis."""
    return {pb.name for pb in armature.pose.bones if pb.constraints}


def _compose_world(parent_world, parent, rest, basis):
    """The pose matrix of a bone in armature space, from its parent world.

    This is Blender's own pose composition without the depsgraph::

        world = parent_world * parent_rest^-1 * rest * basis

    For an unconstrained chain it is exact, so a parent and all of its
    children can be resolved top-down in a single in-memory pass.  A bone
    that a constraint changes is read from the evaluated pose between passes
    instead.
    """
    if parent is None:
        return rest @ basis
    return parent_world @ parent.bone.matrix_local.inverted() @ rest @ basis


def _snapshot_worlds(armature) -> dict:
    """The evaluated pose matrices of every bone, indexed by name."""
    return {pb.name: pb.matrix.copy() for pb in armature.pose.bones}


def _invalidate_world(world: dict, pb) -> None:
    """Drops a bone and its descendants from an in-memory pose cache."""
    stack = [pb]
    while stack:
        current = stack.pop()
        world.pop(current.name, None)
        stack.extend(current.children)


def _world_matrix(pb, world: dict):
    """The pose matrix of `pb`, composed from its cached ancestors if needed.

    The floor pass reads a bone's head and tail after its parent has been
    leveled.  Keeping the matrices in memory lets the children see the new
    parent orientation without a depsgraph update per bone.
    """
    cached = world.get(pb.name)
    if cached is not None:
        return cached
    parent = pb.parent
    rest = pb.bone.matrix_local
    basis = pb.matrix_basis
    if parent is None:
        matrix = rest @ basis
    else:
        matrix = _world_matrix(parent, world) @ parent.bone.matrix_local.inverted() @ rest @ basis
    world[pb.name] = matrix
    return matrix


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
    source behaviour byte for byte the same.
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


def _aim_along(base: Matrix, delta: Matrix | None, direction: Vector) -> Matrix:
    """Swings ``delta @ base`` until the bone's Y axis points at `direction`.

    `direction` is the exact posed direction of the source segment.  The
    swing is conjugated by the delta, exactly like :func:`_predict_chord`, so
    it changes only the direction of the bone: the roll that ``delta @ base``
    already has stays untouched.  A missing delta - a target that is not
    driven - needs no correction and comes back unchanged.
    """
    if delta is None:
        return base

    current = delta @ (base @ Vector((0.0, 1.0, 0.0)))
    if current.length < 1.0e-9:
        return base
    current.normalize()

    target = Vector(direction)
    if target.length < 1.0e-9:
        return base
    target.normalize()

    swing = _swing_between(current, target, current)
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
    control spans a whole limb segment while the source splits that segment
    over two bones, so the control follows the chord and not the direction
    of the lower bone, which is bent in the rest pose.

    The roll around that direction stays the roll of the target bone.  The
    roll of a bone is a convention of its rig and not an anatomical
    direction: the mesh is bound to the target rig and follows its bones,
    so the roll of the source rig must not be mixed in.  The two rigs roll
    their bones very differently - the shoulder of the Rigify rig is rolled
    89 degrees against the shoulder of the source rig - and taking the roll of
    the source would wind the mesh around the shoulder joint, which pinches
    it as soon as the arm is raised.

    When ``source_rig["directions"]`` carries the exact posed direction of a
    segment, that direction wins over both chords.  It is the only way to
    follow a source segment that spans several joints - the foot - or a bone
    whose rest chord is not the neutral direction of its MHR joint.
    """
    if not source_rig:
        return {}

    positions = source_rig.get("positions") or {}
    if not positions:
        return {}

    matrices: dict[str, Matrix] = {}
    predicted_chord = bool(source_rig.get("predicted_chord"))
    directions = source_rig.get("directions") or {}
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

        # The exact pose of the source segment beats both the rest chord and
        # the predicted chord: the source chord is not the neutral
        # direction of the MHR joint, and the foot is a chain of joints that
        # one delta cannot bend.  A segment that carries no exact direction -
        # the torso, the neck and the head - keeps the behaviour above.
        exact = None
        for member in reversed(chain):
            if member in directions:
                exact = (directions[member], deltas.get(member))
                break
        if exact is not None:
            base = _aim_along(base, exact[1], exact[0])

        matrices[name] = base

    return matrices


def _source_chains(source_rig: dict) -> dict:
    """The source bones behind every target bone, shallowest first.

    `source_rig` carries the bone mapping, the hierarchy of the source rig,
    and optional anatomical segment chains (`segments`) so split bones on a
    source target aim along the same segment chord as single-control rigs.
    """
    mapping = source_rig.get("mapping") or {}
    depths = source_rig.get("depths") or {}
    segments = source_rig.get("segments") or {}

    by_member: dict[str, tuple[str, ...]] = {}
    for members in segments.values():
        group = tuple(members)
        for member in group:
            by_member[member] = group

    chains: dict[str, dict[str, int]] = {}
    for source, targets in mapping.items():
        if isinstance(targets, str):
            targets = (targets,)
        expanded = by_member.get(source, (source,))
        for target in targets:
            bucket = chains.setdefault(target, {})
            for member in expanded:
                bucket[member] = depths.get(member, 0)

    return {
        target: [
            member
            for member, _depth in sorted(entries.items(), key=lambda item: (item[1], item[0]))
        ]
        for target, entries in chains.items()
    }


# The source bones whose targets are leveled when they rest on the floor, and
# the height above the pose floor at which they still count as grounded.  The
# foot bone runs ankle->toe and the hand bone runs wrist->knuckles.
_FLATTEN_SOURCES = {
    **{
        source: rigs.FOOT_FLOOR_THRESHOLD
        for source in rigs.FLATTEN_FOOT_SOURCES
    },
    **{
        source: rigs.HAND_FLOOR_THRESHOLD
        for source in rigs.FLATTEN_HAND_SOURCES
    },
}

# A grounded foot levels the toes that hang off it and a grounded hand levels
# its fingers, so the forefoot and the palm rest flat instead of pitching down
# over the edge.  The feet keep the pitch of their rest pose - a Rigify foot
# control points down at the ball while its sole is flat on the floor - while
# the hands and fingers are laid horizontal, which is the palm-down contact of
# a planted hand.
_TOE_SOURCE_PREFIX = "toe"
_FINGER_SOURCE_PREFIX = "finger"


def _source_side(source: str) -> str:
    """The ``L``/``R`` side of a source bone name, or ``""``."""
    if source.endswith(".L"):
        return "L"
    if source.endswith(".R"):
        return "R"
    return ""


def _first_target(targets_of: dict, source: str):
    """The first target a source drives, or None."""
    group = targets_of.get(source)
    return group[0] if group else None


def _level_bone(armature, pb, floor, threshold, use_rest_pitch, force=False,
                palm_world=None, world=None) -> bool:
    """Levels one pose bone against the pose floor.

    `use_rest_pitch` keeps the pitch the bone has in the rest pose; without it
    the forward axis is laid horizontal.  `palm_world` is the world direction
    the palm of a hand faces in the rest pose: when it is given the bone's
    palm normal is turned to point straight down instead of its lateral axis
    being laid flat.  `force` skips the height test: the toes/fingers of a
    grounded limb hang off it and rest on the same floor even when the parent's
    new pitch carries them below the contact that was judged.  `world` is the
    in-memory pose cache, so a leveled parent is visible to its children
    without a depsgraph update.
    """
    if world is not None:
        matrix = _world_matrix(pb, world)
        head = matrix.translation
        tail = matrix @ Vector((0.0, pb.bone.length, 0.0))
    else:
        head = pb.head
        tail = pb.tail

    rest_vector = None
    if use_rest_pitch:
        rest_vector = pb.bone.tail_local - pb.bone.head_local
    if force:
        direction = rigs.level_direction(tail - head, rest_vector)
    else:
        direction = rigs.floor_level_direction(
            tail - head, head.z, floor, threshold, rest_vector
        )
    if direction is None:
        return False
    palm_local = None
    if palm_world is not None:
        palm_local = pb.bone.matrix_local.to_3x3().inverted() @ palm_world
    return _flatten_bone(
        armature, pb, direction, palm_local=palm_local, world=world
    )


def _palm_normal_direction(armature, hand_name, index_name, pinky_name, thumb_name):
    """The world direction the palm faces in the rest pose, or None.

    The palm plane is spanned by the hand's forward axis and the line across
    the knuckles (pinky base minus index base); its normal is the cross
    product.  The thumb sticks out of the palm, so its rest direction picks
    the side that is the palm and not the back of the hand.  Returns None when
    the rig has no finger controls to read that plane from.
    """
    bones = armature.data.bones
    hand = bones.get(hand_name)
    index = bones.get(index_name) if index_name else None
    pinky = bones.get(pinky_name) if pinky_name else None
    thumb = bones.get(thumb_name) if thumb_name else None
    if hand is None or index is None or pinky is None:
        return None
    thumb_direction = None
    if thumb is not None:
        thumb_direction = tuple(thumb.tail_local - thumb.head_local)
    normal = rigs.palm_normal(
        tuple(hand.tail_local - hand.head_local),
        tuple(index.head_local),
        tuple(pinky.head_local),
        thumb_direction,
    )
    return Vector(normal) if normal is not None else None


def _palm_frame(target: Vector, palm_local: Vector):
    """The world frame of a leveled bone: forward `target`, palm straight down.

    `palm_local` is the palm normal expressed in the bone's own local frame.
    The frame is built so that the image of ``palm_local`` is ``(0, 0, -1)``
    and the image of the local Y axis is `target`, which lays the palm - and
    every finger that follows it - flat on the floor instead of on its edge.
    """
    local_y = Vector((0.0, 1.0, 0.0))
    palm = Vector(palm_local)
    palm = palm - palm.dot(local_y) * local_y
    if palm.length < 1.0e-6:
        return None
    palm.normalize()
    local = Matrix((palm, local_y, palm.cross(local_y))).transposed()

    down = Vector((0.0, 0.0, -1.0))
    world = Matrix((down, target, down.cross(target))).transposed()
    return world @ local.transposed()


def _rest_side_lead(pb) -> float:
    """Which way the bone's lateral axis sits relative to its forward axis.

    Returns ``+1`` when the local X axis is a +90 degree turn from the local Y
    axis (seen from above) and ``-1`` when it is a -90 degree turn.  The sign
    is a convention of the rig, so it is read from the rest pose and kept.
    """
    rest = pb.bone.matrix_local.to_3x3()
    forward = rest @ Vector((0.0, 1.0, 0.0))
    side = rest @ Vector((1.0, 0.0, 0.0))
    if math.hypot(forward.x, forward.y) < 1.0e-6:
        return 1.0
    if math.hypot(side.x, side.y) < 1.0e-6:
        return 1.0
    return 1.0 if (forward.x * side.y - forward.y * side.x) >= 0.0 else -1.0


def _level_frame(pb, target: Vector):
    """The world frame of a leveled bone: forward `target`, lateral flat.

    The bone's local X axis - the sole's big-toe-to-pinky axis, the palm's
    thumb-to-pinky axis - is laid in the world XY plane, so the sole or palm
    cannot bank sideways.  The sign of that axis comes from the rest pose, so
    the left and right limbs keep their own handedness.
    """
    heading = Vector((target.x, target.y, 0.0))
    if heading.length < 1.0e-6:
        return None
    heading.normalize()

    if _rest_side_lead(pb) >= 0.0:
        side = Vector((-heading.y, heading.x, 0.0))
    else:
        side = Vector((heading.y, -heading.x, 0.0))
    up = side.cross(target)
    if up.length < 1.0e-6:
        return None
    up.normalize()
    return Matrix((side, target, up)).transposed()


def _flatten_bone(armature, pb, direction, level_bank=True, palm_local=None,
                  world=None) -> bool:
    """Swings one pose bone's forward axis onto `direction`.

    With `palm_local` the bone's palm normal is turned straight down so the
    palm and fingers lie flat; otherwise, with `level_bank`, the bone's
    lateral axis is laid flat so the sole cannot roll sideways.  Only the bone
    itself is rotated.  Its parents - the shin of a foot, the forearm and
    shoulder of a hand - keep the pose the retargeter gave them.  `world` is
    the in-memory pose cache; it is invalidated for the bone and its children
    so the next read sees the new orientation without evaluating the
    depsgraph.
    """
    if world is not None:
        matrix = _world_matrix(pb, world)
        current = matrix @ Vector((0.0, pb.bone.length, 0.0)) - matrix.translation
    else:
        current = pb.tail - pb.head
    if current.length < 1.0e-6:
        return False
    current.normalize()

    target = Vector(direction)
    if target.length < 1.0e-6:
        return False
    target.normalize()

    desired = _palm_frame(target, palm_local) if palm_local is not None else None
    if desired is None and level_bank:
        desired = _level_frame(pb, target)
    if desired is None:
        swing = _swing_between(current, target, current)
        if swing is None:
            return False
        source_matrix = (
            _world_matrix(pb, world) if world is not None else pb.matrix
        )
        desired = swing @ source_matrix.to_3x3()

    rest = pb.bone.matrix_local.to_3x3()
    parent = pb.parent
    if parent is not None and pb.bone.use_inherit_rotation:
        parent_rest = parent.bone.matrix_local.to_3x3()
        if world is not None:
            parent_world = _world_matrix(parent, world).to_3x3()
        else:
            parent_world = _parent_world(armature, pb)
        basis = rest.inverted() @ parent_rest @ parent_world.inverted() @ desired
    else:
        basis = rest.inverted() @ desired

    pb.rotation_quaternion = basis.to_quaternion()
    if world is not None:
        _invalidate_world(world, pb)
    return True


def _flatten_to_floor(
    armature,
    primary: dict,
    flatten_hands: bool = True,
    flatten_feet: bool = True,
) -> int:
    """Levels the hands and feet that rest on the pose floor.

    `primary` maps every driven target bone onto the source bone that drives
    it.  The floor is not the rest floor of the rig: a wheel pose or a side
    plank rests on the mat while the pelvis stays near its standing height,
    so the floor of a pose is its own lowest hand or foot contact.  A limb no
    further than its threshold above that contact is grounded, and its
    forward axis is swung to the pitch it has in the rest pose (feet and toes)
    or to horizontal, palm down (hands and fingers), while keeping its
    heading.  The toes of a grounded foot and the fingers of a grounded hand
    are leveled as well.

    `flatten_hands` and `flatten_feet` select which of the two kinds of limb
    are leveled; the floor is still found from every hand and foot contact, so
    the same pose always rests on the same plane.  An airborne limb, or one
    whose toggle is off, keeps the pose the retargeter produced.  Returns the
    number of bones that were leveled.
    """
    targets_of: dict = {}
    for target, source in primary.items():
        targets_of.setdefault(source, []).append(target)

    # One evaluated snapshot is enough; every bone that is leveled below is
    # resolved from it in memory, so the children of a contact see the new
    # parent orientation without a view_layer.update() per bone.
    world = _snapshot_worlds(armature)

    # Every candidate contact: the driven foot/hand and the height of its head.
    # Both kinds are kept here even when one toggle is off: the floor of the
    # pose is where the body actually rests, not where the selected limbs are.
    contacts: dict = {}
    for source, threshold in _FLATTEN_SOURCES.items():
        for target in targets_of.get(source, ()):
            pb = armature.pose.bones.get(target)
            if pb is not None:
                head_z = float(_world_matrix(pb, world).translation.z)
                contacts[target] = (source, head_z, threshold)

    pose_floor, grounded = rigs.grounded_contacts(
        {target: data[1] for target, data in contacts.items()},
        {target: data[2] for target, data in contacts.items()},
    )
    if pose_floor is None:
        return 0

    flattened = 0
    for target, (source, _height, threshold) in contacts.items():
        if target not in grounded:
            continue
        if not rigs.flatten_contact(source, flatten_hands, flatten_feet):
            continue
        pb = armature.pose.bones.get(target)
        if pb is None:
            continue

        foot = source in rigs.FLATTEN_FOOT_SOURCES
        side = _source_side(source)
        palm_world = None
        if foot:
            # The sole keeps the flat pitch of the rest pose.
            if _level_bone(armature, pb, pose_floor, threshold, True,
                           world=world):
                flattened += 1
        else:
            # A planted palm lies face down, not on its pinky edge.
            palm_world = _palm_normal_direction(
                armature,
                target,
                _first_target(targets_of, f"finger2-1.{side}"),
                _first_target(targets_of, f"finger5-1.{side}"),
                _first_target(targets_of, f"finger1-1.{side}"),
            )
            if _level_bone(armature, pb, pose_floor, threshold, False,
                           palm_world=palm_world, world=world):
                flattened += 1

        # The toes/fingers of this limb are the sources with the same prefix
        # and side.  A Rigify finger control is not a child of the hand bone
        # and the hand may not even be in the pose document, so the source
        # hierarchy cannot be used here.  The contact was leveled first, so
        # read the child heights after it moved.
        prefix = _TOE_SOURCE_PREFIX if foot else _FINGER_SOURCE_PREFIX
        child_threshold = (
            rigs.FOOT_FLOOR_THRESHOLD if foot else rigs.HAND_FLOOR_THRESHOLD
        )
        children = sorted(
            (
                (child_target, child_source)
                for child_target, child_source in primary.items()
                if child_source
                and child_source.startswith(prefix)
                and _source_side(child_source) == side
            ),
            key=lambda item: item[1],
        )
        for child_target, _child_source in children:
            child = armature.pose.bones.get(child_target)
            if child is None:
                continue
            if _level_bone(
                armature, child, pose_floor, child_threshold, foot, force=True,
                palm_world=palm_world, world=world,
            ):
                flattened += 1
    return flattened


def _lowest_z(armature) -> float | None:
    """Lowest world point of the geometry this armature deforms.

    The ground is a plane at ``z = 0``, so a character only stands on it
    when its lowest vertex reaches that plane.  The mesh is what the viewer
    sees and it hangs further down than any bone - the heel sits below the
    toe bone - so it is preferred; a rig with no mesh attached falls back to
    the skeleton.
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
        vertices = evaluated.data.vertices
        count = len(vertices)
        if not count:
            continue
        # foreach_get hands the whole vertex buffer over in one call; the
        # Python loop this replaces dominated the root-height pass.
        coords = np.empty(count * 3, dtype=np.float32)
        vertices.foreach_get("co", coords)
        points = coords.reshape(count, 3)
        matrix = np.array(evaluated.matrix_world, dtype=np.float64)
        value = float((points @ matrix[2, :3] + matrix[2, 3]).min())
        if lowest is None or value < lowest:
            lowest = value
    if lowest is not None:
        return lowest

    world = armature.matrix_world
    points = [
        (world @ point).z
        for pb in armature.pose.bones
        for point in (pb.head, pb.tail)
    ]
    return min(points) if points else None


def _apply_root_height(armature, height: float) -> str | None:
    """Lifts the rig so that the pelvis sits at `height` metres.

    The retargeter reports the height of the pelvis joint, so the offset is
    measured from the bone whose rest head is the pelvis - see
    :func:`rigs.root_height_reference` - and written into a parentless global
    control, which is what :func:`rigs.root_height_carrier` looks for.  The
    offset is a world space vector and the bone's location lives in its own
    rest frame, so it is rotated back into that frame first.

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
    if pb is None:
        return None

    armature_rot_scale = armature.matrix_world.to_3x3()
    if abs(armature_rot_scale.determinant()) < 1.0e-12:
        return None
    inv_armature = armature_rot_scale.inverted()
    inv_rest = pb.bone.matrix_local.to_3x3().inverted()

    ref_world_z = (armature.matrix_world @ bones[reference].head_local).z
    offset = Vector((0.0, 0.0, float(height) - ref_world_z))
    if offset.length >= 1.0e-9:
        pb.location = inv_rest @ (inv_armature @ offset)
        _refresh()

    # The rig has to end up standing on the floor, not sunk into it.
    lowest = _lowest_z(armature)
    if lowest is not None and lowest < 0.0:
        correction = inv_rest @ (inv_armature @ Vector((0.0, 0.0, -lowest)))
        pb.location = pb.location + correction
        _refresh()

    return carrier


def apply_pose(
    armature,
    pose_data: dict,
    mapping: dict,
    apply_root_height: bool = False,
    source_rig: dict | None = None,
    flatten_hands_to_floor: bool = False,
    flatten_feet_to_floor: bool = False,
) -> int:
    """Applies `pose_data` to `armature` using the bone name `mapping`.

    `mapping` maps the source bone names of the pose onto the rig's bone
    names; a source that drives several controls - the forefoot toes, or
    both layers of a Rigify spine - carries a list of them, and every one of
    them is driven by that source's rotation.  `source_rig` describes the
    rig the deltas are relative to; it holds the bone positions of that rig,
    so target bones follow the source chains' directions while preserving
    their own roll convention.  When `flatten_hands_to_floor` is on, the
    hands and fingers that are planted on the pose floor are leveled palm
    down; when `flatten_feet_to_floor` is on, the feet and toes are leveled
    to their rest sole pitch.  The two toggles are independent, and an
    airborne limb keeps the predicted pitch.  Returns the number of bones
    that were driven.
    """
    if not mapping:
        raise ValueError("The bone map is empty. Check the rig preset")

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
    primary = _pick_primary_sources(driving, pose_data)

    if source_rig:
        source_rig = dict(source_rig)
        source_rig["mapping"] = mapping
        source_rig["depths"] = _source_depths(pose_data)

        # The pose document may carry the exact joint coordinates of the
        # person, either directly (an add-on estimation) or already converted
        # to unit directions.  They pin the distal segments - the foot chain
        # and the wrist in particular - to the pose the overlay shows instead
        # of to the neutral direction of a single MHR joint.
        directions = pose_data.get("source_directions") or {}
        if not directions:
            joints = pose_data.get("source_joint_coords")
            if joints:
                directions = rigs.source_directions(joints)
        source_rig["directions"] = directions

    target_rest = {
        pb.name: pb.bone.matrix_local.to_3x3() for pb in armature.pose.bones
    }
    rest_matrices = _source_rest_matrices(source_rig, target_rest, deltas)

    target_pose: dict[str, tuple] = {}
    for target, source in primary.items():
        delta = deltas.get(source)
        if delta is not None:
            target_pose[target] = (delta, source)

    if not target_pose:
        raise ValueError("The pose does not contain any usable bone rotations")

    root_translation = (pose_data.get("bone_translations") or {}).get("root")

    reset_pose(armature)

    applied = 0
    previous: dict[str, Quaternion] = {}
    constrained = _constrained_bones(armature)
    order = _hierarchy_order(armature)

    for pass_index in range(_MAX_PASSES):
        changed = False
        rotations: dict[str, Quaternion] = {}
        worlds: dict[str, Matrix] = {}

        for pb in order:
            parent = pb.parent
            rest = pb.bone.matrix_local

            if parent is None:
                parent_world = None
            elif parent.name in constrained:
                # A constrained parent can move without its FK basis, so use
                # the matrix the last evaluation produced.
                parent_world = parent.matrix.copy()
            else:
                parent_world = worlds.get(parent.name)
                if parent_world is None:
                    parent_world = parent.matrix.copy()

            entry = target_pose.get(pb.name)
            if entry is None:
                basis = pb.matrix_basis.copy()
            else:
                delta, _source = entry

                # The delta is a world frame rotation, so it goes on the left
                # of the rest orientation.  The source rig supplies the
                # direction the delta is relative to; the target rig keeps
                # its own roll.
                rest3 = rest.to_3x3()
                base = rest_matrices.get(pb.name, rest3)
                desired = delta @ base

                if parent is not None and pb.bone.use_inherit_rotation:
                    parent_rest = parent.bone.matrix_local.to_3x3()
                    parent_world3 = parent_world.to_3x3()
                    basis3 = (
                        rest3.inverted()
                        @ parent_rest
                        @ parent_world3.inverted()
                        @ desired
                    )
                else:
                    basis3 = rest3.inverted() @ desired

                rotation = basis3.to_quaternion()
                old = previous.get(pb.name)
                if old is None or not _same_rotation(old, rotation):
                    changed = True
                previous[pb.name] = rotation
                rotations[pb.name] = rotation
                basis = Matrix.LocRotScale(
                    pb.location, rotation, pb.scale
                )

            worlds[pb.name] = _compose_world(parent_world, parent, rest, basis)

        for name, rotation in rotations.items():
            armature.pose.bones[name].rotation_quaternion = rotation

        if pass_index == 0:
            applied = len(rotations)

        # One evaluation per pass, after every bone of the pass was written.
        _refresh()

        if not changed:
            break
        # An unconstrained chain is exact after the first top-down pass.
        if pass_index == 0 and not constrained:
            break

    if apply_root_height and root_translation is not None:
        _apply_root_height(armature, float(root_translation[2]))

    # Level the grounded limbs after the height is set, so the root height
    # cannot move a grounded limb out from under the contact it was judged on.
    if flatten_hands_to_floor or flatten_feet_to_floor:
        flattened = _flatten_to_floor(
            armature,
            primary,
            flatten_hands_to_floor,
            flatten_feet_to_floor,
        )
        # All leveling writes happened in memory; evaluate them once.
        if flattened:
            _refresh()

    return applied


def unmapped_bones(mapping: dict, pose_data: dict) -> list:
    """The pose bones that the rig preset could not resolve."""
    return sorted(name for name in (pose_data.get("bone_world_rotations") or {}) if name not in mapping)
