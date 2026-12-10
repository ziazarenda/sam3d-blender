"""Bone name presets and resolution for the pose applier.

``sam3d-cli`` retargets the SAM 3D Body estimate onto the default rig
and emits bone names such as ``upperarm01.L`` or ``spine04``.  A
different rig needs a translation table, which this module provides:

``rigify``
    The control bones of a Rigify human rig.  The deform bones of a Rigify
    rig are driven by constraints, so they cannot be posed directly; the
    controls in front of them have to be moved instead.
``custom``
    A JSON mapping supplied by the user, ``{"source": "target", ...}``.

Name based matching - ignoring case and the ``.``/``-``/``_`` separators,
plus a small alias table for the common naming styles - is still used to
pre-fill a custom map, but it is not a preset of its own.
"""

from __future__ import annotations

import json
import math
import pathlib
import re
from typing import Iterable, Mapping

# The bones emitted by the default-rig retargeter.
SOURCE_BONES = (
    "root",
    "spine01", "spine02", "spine03", "spine04", "spine05",
    "neck01", "neck02", "neck03", "head",
    "clavicle.L", "clavicle.R",
    "shoulder01.L", "shoulder01.R",
    "upperarm01.L", "upperarm02.L", "lowerarm01.L", "lowerarm02.L", "wrist.L",
    "upperarm01.R", "upperarm02.R", "lowerarm01.R", "lowerarm02.R", "wrist.R",
    "upperleg01.L", "upperleg02.L", "lowerleg01.L", "lowerleg02.L",
    "foot.L", "toe2-1.L",
    "upperleg01.R", "upperleg02.R", "lowerleg01.R", "lowerleg02.R",
    "foot.R", "toe2-1.R",
    "pelvis.L", "pelvis.R",
    "metacarpal1.L", "metacarpal2.L", "metacarpal3.L", "metacarpal4.L",
    "metacarpal1.R", "metacarpal2.R", "metacarpal3.R", "metacarpal4.R",
    "finger1-1.L", "finger1-2.L", "finger1-3.L",
    "finger2-1.L", "finger2-2.L", "finger2-3.L",
    "finger3-1.L", "finger3-2.L", "finger3-3.L",
    "finger4-1.L", "finger4-2.L", "finger4-3.L",
    "finger5-1.L", "finger5-2.L", "finger5-3.L",
    "finger1-1.R", "finger1-2.R", "finger1-3.R",
    "finger2-1.R", "finger2-2.R", "finger2-3.R",
    "finger3-1.R", "finger3-2.R", "finger3-3.R",
    "finger4-1.R", "finger4-2.R", "finger4-3.R",
    "finger5-1.R", "finger5-2.R", "finger5-3.R",
)

# Rigify prefixes the bones it generates.  Blender 5.x uses "DEF-" for the
# deforming bones, "ORG-" for the original metarig bones and "MCH-" for the
# mechanism bones; Blender 4.x Rigify rigs use plain names.
_RIGIFY_PREFIXES = ("DEF-", "ORG-", "MCH-")

# The source torso from the pelvis up: the root, the five spine bones
# (spine05 is the lowest one), the three neck bones and the head.
TORSO_CHAIN = (
    "root",
    "spine05", "spine04", "spine03", "spine02", "spine01",
    "neck01", "neck02", "neck03",
    "head",
)

# The spine bones of the source, from the pelvis up.
SOURCE_SPINE = ("spine05", "spine04", "spine03", "spine02", "spine01")

# The Rigify controls that drive the deform bones.
#
# A generated Rigify rig puts its deforming bones ("DEF-...") behind a stack
# of constraints (COPY_TRANSFORMS, DAMPED_TRACK, STRETCH_TO), so a deform
# bone cannot be posed directly: the rotation would be overridden.  The
# controls in front of them have to be moved instead.
#
# The controls of a limb are the FK controls.  One FK control spans a whole
# anatomical segment - ``upper_arm_fk`` reaches from the shoulder to the
# wrist - while the source splits the same segment over two bones
# (``upperarm01`` + ``upperarm02``).  The retargeter emits the same world
# rotation for both bones of a segment, so both of them are mapped onto the
# single control of that segment.
#
# The table lists the source bones of a segment and the candidate names of
# the control that drives it; the first candidate that exists in the rig wins.
_RIGIFY_SEGMENTS = {
    "clavicle": (("clavicle", "shoulder01"), ("shoulder", "clavicle")),
    "upperarm": (("upperarm01", "upperarm02"), ("upper_arm_fk",)),
    "lowerarm": (("lowerarm01", "lowerarm02"), ("forearm_fk",)),
    "wrist": (("wrist",), ("hand_fk",)),
    "upperleg": (("upperleg01", "upperleg02"), ("thigh_fk",)),
    "lowerleg": (("lowerleg01", "lowerleg02"), ("shin_fk",)),
    "foot": (("foot",), ("foot_fk",)),
    "toe2-1": (("toe2-1",), ("toe_fk",)),
}

# The fingers are driven by their own controls, which are not part of the
# aim mechanism and can therefore be moved directly.
_RIGIFY_FINGERS = {
    "finger1-1": ("thumb.01", "thumb_01"),
    "finger1-2": ("thumb.02", "thumb_02"),
    "finger1-3": ("thumb.03", "thumb_03"),
    "finger2-1": ("f_index.01", "index_01"),
    "finger2-2": ("f_index.02", "index_02"),
    "finger2-3": ("f_index.03", "index_03"),
    "finger3-1": ("f_middle.01", "middle_01"),
    "finger3-2": ("f_middle.02", "middle_02"),
    "finger3-3": ("f_middle.03", "middle_03"),
    "finger4-1": ("f_ring.01", "ring_01"),
    "finger4-2": ("f_ring.02", "ring_02"),
    "finger4-3": ("f_ring.03", "ring_03"),
    "finger5-1": ("f_pinky.01", "pinky_01"),
    "finger5-2": ("f_pinky.02", "pinky_02"),
    "finger5-3": ("f_pinky.03", "pinky_03"),
}

# The eight ``metacarpal1..4.L/R`` sources are the only ones with no Rigify
# target.  A generated Rigify hand has one rigid palm in front of the whole
# metacarpal chain and no per-metacarpal control, and the retargeter gives
# every metacarpal the wrist rotation anyway (they all carry ``r_lwrist``), so
# the ``hand_fk`` control already moves the palm with them.  Mapping them onto
# ``hand_fk`` instead would widen the hand's chord with four different finger
# directions and tilt its roll by up to ~1.3 degrees, so they are left out.

# The controls of the spine, the neck and the head.
#
# The source ``root`` bone is the pelvis frame: its head sits at the pelvis,
# so its delta swings the body about the pelvis.  The Rigify ``root`` control
# sits on the floor with its head at z=0, and a rotation written there swings
# the whole character about the floor - a lean of forty degrees throws the
# pelvis a quarter of a metre down and buries the feet.  The Rigify ``torso``
# control has its head exactly where the source root has its own, so the
# source root drives ``torso`` and ``root`` is left alone; a rig without a
# torso control falls back to ``root``.
_RIGIFY_TORSO = {
    "root": ("torso", "root"),
    "neck01": ("neck",),
    "neck02": ("neck",),
    "neck03": ("neck",),
    "head": ("head", "ORG-face"),
}

# The chains the spine controls can be built from, best first.
_RIGIFY_SPINE_CHAINS = ("tweak_spine", "spine_fk", "spine")

# The rest orientations and bone positions of the reference source rig,
# written by tools/export_source_rest.py.  The deltas of the retargeter
# are relative to these orientations, so a rig that rests in a different pose
# than the source rig - a Rigify human in the T-pose for example - uses the source
# bone positions to follow the source directions while keeping its own roll.
_REST_DATA = pathlib.Path(__file__).with_name("data") / "source_rest.json"

# The reference rig above has no toe bones, but the retargeter emits two.
# Their rest positions live in this overlay and are merged into the shared
# source data, so the Rigify ``toe_fk`` control aims along the same forefoot
# direction as the source toes.
_TOE_REST_DATA = (
    pathlib.Path(__file__).with_name("data") / "source_toes.json"
)

# The anatomical segments of the source skeleton.
#
# A segment is the group of source bones that describe one anatomical segment
# of the body: the clavicle and the shoulder bone, the two bones of an upper
# arm, the two bones of a thigh and so on.  The retargeter emits the *same*
# world rotation for every bone of a segment, because the MHR skeleton has
# one joint where the source rig has two bones.
#
# A target rig represents a segment either with a single bone - the Rigify
# ``upper_arm_fk`` control spans a whole segment - or with every bone of it,
# which is what the source rig does.  The table below lists the
# source bones of every segment; the target bones are the ones those sources
# are mapped onto, so the same table serves every target rig and every rig can
# represent a segment the way it likes.
#
# The chain of a segment is what the bone of a target rig follows: the chord
# from the head of the first bone of the segment to the tail of the last one.
# A source bone therefore aims at the chord of its segment exactly like the
# single control of a Rigify rig, so every target ends up with the same world
# space directions.
SEGMENT_CHAINS = {
    "clavicle.L": ("clavicle.L", "shoulder01.L"),
    "clavicle.R": ("clavicle.R", "shoulder01.R"),
    "upperarm.L": ("upperarm01.L", "upperarm02.L"),
    "upperarm.R": ("upperarm01.R", "upperarm02.R"),
    "lowerarm.L": ("lowerarm01.L", "lowerarm02.L"),
    "lowerarm.R": ("lowerarm01.R", "lowerarm02.R"),
    "upperleg.L": ("upperleg01.L", "upperleg02.L"),
    "upperleg.R": ("upperleg01.R", "upperleg02.R"),
    "lowerleg.L": ("lowerleg01.L", "lowerleg02.L"),
    "lowerleg.R": ("lowerleg01.R", "lowerleg02.R"),
}

# The MHR joints that carry the direction of every source bone.
#
# A world delta is relative to the neutral orientation of one MHR joint, so
# it only describes a direction exactly when the bone points at that joint's
# own child.  Two things break that: the source rest chord of a bone is
# not the neutral direction of the MHR joint it stands for, and the foot is a
# chain of four MHR joints whose bend a single joint rotation cannot hold.
# The predicted joint coordinates are the exact pose, so the direction of
# every source bone is read from these joint pairs instead.
#
# Values are the head and tail joint of the anatomical segment, in the MHR
# numbering of ``default_rig_retargeter.cpp``.  Both bones of a two-bone
# source segment name the same pair.  Torso, neck and head are left out:
# their source bones are interpolated between MHR joints, so a single joint
# pair does not describe them.
#
# The toe is left out on purpose.  MHR has no toe-tip joint, so the only
# ankle->ball pair describes the foot, not the toe; aiming the toe along it
# hooks the toe down below the ball.  The retargeter emits the ball joint's
# rotation for ``toe2-1``, which the applier then turns with the source toe
# rest chord - the same delta path as every bone that has no exact joint pair.
_DIRECTION_JOINTS = {
    "clavicle.L": (74, 75),
    "shoulder01.L": (74, 75),
    "upperarm01.L": (75, 76),
    "upperarm02.L": (75, 76),
    "lowerarm01.L": (76, 78),
    "lowerarm02.L": (76, 78),
    "wrist.L": (78, 88),
    "clavicle.R": (38, 39),
    "shoulder01.R": (38, 39),
    "upperarm01.R": (39, 40),
    "upperarm02.R": (39, 40),
    "lowerarm01.R": (40, 42),
    "lowerarm02.R": (40, 42),
    "wrist.R": (42, 52),
    "upperleg01.L": (2, 3),
    "upperleg02.L": (2, 3),
    "lowerleg01.L": (3, 4),
    "lowerleg02.L": (3, 4),
    "foot.L": (4, 8),
    "upperleg01.R": (18, 19),
    "upperleg02.R": (18, 19),
    "lowerleg01.R": (19, 20),
    "lowerleg02.R": (19, 20),
    "foot.R": (20, 24),
    # The phalanges.  MHR numbers the three joints of a finger from the
    # metacarpophalangeal joint outwards, and every source finger bone
    # spans one of those joints to the next: the joint of ``finger*-1`` to
    # the joint of ``finger*-2``, and so on.  The last bone ends at the
    # fingertip joint, which has no source bone of its own.  The thumb is
    # modelled with three bones like the other fingers, so it uses the same
    # pattern.  The joint numbering is the one of ``default_rig_retargeter``
    # and ``body_model.lbs``; the green keypoint overlay maps
    # ``*_third_joint`` to joint 1, ``*_second_joint`` to joint 2,
    # ``*_first_joint`` to joint 3 and the tip to joint 4.
    "finger1-1.L": (97, 98),
    "finger1-2.L": (98, 99),
    "finger1-3.L": (99, 100),
    "finger2-1.L": (92, 93),
    "finger2-2.L": (93, 94),
    "finger2-3.L": (94, 95),
    "finger3-1.L": (88, 89),
    "finger3-2.L": (89, 90),
    "finger3-3.L": (90, 91),
    "finger4-1.L": (84, 85),
    "finger4-2.L": (85, 86),
    "finger4-3.L": (86, 87),
    "finger5-1.L": (80, 81),
    "finger5-2.L": (81, 82),
    "finger5-3.L": (82, 83),
    "finger1-1.R": (61, 62),
    "finger1-2.R": (62, 63),
    "finger1-3.R": (63, 64),
    "finger2-1.R": (56, 57),
    "finger2-2.R": (57, 58),
    "finger2-3.R": (58, 59),
    "finger3-1.R": (52, 53),
    "finger3-2.R": (53, 54),
    "finger3-3.R": (54, 55),
    "finger4-1.R": (48, 49),
    "finger4-2.R": (49, 50),
    "finger4-3.R": (50, 51),
    "finger5-1.R": (44, 45),
    "finger5-2.R": (45, 46),
    "finger5-3.R": (46, 47),
}


def source_directions(joints) -> dict:
    """The exact direction of every source bone, in the source frame.

    `joints` is the flat ``x, y, z`` sequence of the engine's
    ``pred_joint_coords`` for one person.  The engine predicts those joints in
    a mirrored frame, so the axis conversion is ``(x, y, z) -> (x, z, -y)``;
    that is the same basis the retargeter applies to its deltas.  Bones whose
    joints are missing or degenerate are left out, and the caller keeps the
    direction it would use without this data.
    """
    if not joints:
        return {}

    # The engine writes ``pred_joint_coords`` as one ``[[x, y, z], ...]``
    # list per person; accept that shape as well as the flat sequence so the
    # caller can pass either the raw document entry or a copy of it.
    if isinstance(joints[0], (list, tuple)):
        flat = []
        for entry in joints:
            if not isinstance(entry, (list, tuple)) or len(entry) < 3:
                return {}
            flat.extend(entry[:3])
        joints = flat

    count = len(joints) // 3

    def point(index: int):
        if index < 0 or index >= count:
            return None
        offset = index * 3
        try:
            return (
                float(joints[offset]),
                float(joints[offset + 2]),
                -float(joints[offset + 1]),
            )
        except (IndexError, TypeError, ValueError):
            return None

    directions = {}
    for name, (head_index, tail_index) in _DIRECTION_JOINTS.items():
        head = point(head_index)
        tail = point(tail_index)
        if head is None or tail is None:
            continue
        vector = (
            tail[0] - head[0],
            tail[1] - head[1],
            tail[2] - head[2],
        )
        length = math.sqrt(sum(value * value for value in vector))
        if length < 1.0e-9:
            continue
        directions[name] = tuple(value / length for value in vector)
    return directions


# The bones whose rest orientation is a convention of the rig instead of an
# anatomical direction.  The root bone of the source rig lies flat at the
# pelvis and points forward while the Rigify root stands upright, and the
# source pelvis points sideways while the Rigify hips point backwards:
# the direction of those bones says nothing about the body.  Their deltas are
# global rotations, so they are applied to the rest orientation of the
# target rig.
_GLOBAL_SOURCE_BONES = ("root", "pelvis.L", "pelvis.R")

# The bone that carries the predicted pelvis height.  It is a global control
# with no parent, so a world space offset can be written into its location
# without the parent's orientation getting in the way.
ROOT_HEIGHT_CARRIERS = ("root",)

# The bone whose head *is* the pelvis.  The retargeter reports the height of
# the pelvis joint, so the offset is measured from this bone: the Rigify
# ``root`` control sits on the floor (and has no length at all) while the
# Rigify ``torso`` control sits exactly where the pelvis is.
ROOT_HEIGHT_REFERENCES = ("root", "torso")

# How far above the floor of the rig a pelvis has to be.  A bone at this
# height is standing on the floor rather than in the body, so its own
# height is not where the body is and measuring from it would throw the
# character into the air.
_ROOT_HEIGHT_MIN = 0.1


def rest_floor(bones) -> float:
    """The lowest point of the rig in its rest pose.

    The floor of a rig is not the origin of the file: Blender's Rigify
    human stands on z=0 while a rig built around its hips can have its feet
    a good 80 cm below the origin.  Everything that has to know where the
    ground is uses this, not the origin.
    """
    lowest = None
    for bone in bones or ():
        for value in (bone.head_local.z, bone.tail_local.z):
            if lowest is None or value < lowest:
                lowest = value
    return 0.0 if lowest is None else lowest


# How close a joint has to be to the floor of the pose before the flattening
# pass treats the limb as planted.  An ankle sits higher above the sole than a
# wrist sits above the palm, so the two thresholds differ.
FOOT_FLOOR_THRESHOLD = 0.18
HAND_FLOOR_THRESHOLD = 0.12

# A joint this far below the floor is already penetrating it.  Leveling such
# a bone could push its far end further down instead of fixing it.
_FLOOR_EPSILON = 1.0e-4

# The source bones that stand for a palm and a sole in a pose.  Hands and feet
# are leveled by independent toggles, so the pass has to tell them apart.
FLATTEN_FOOT_SOURCES = ("foot.L", "foot.R")
FLATTEN_HAND_SOURCES = ("wrist.L", "wrist.R")


def flatten_contact(source: str, flatten_hands: bool, flatten_feet: bool) -> bool:
    """Whether the floor pass levels the limb that `source` drives.

    The hands and feet toggles are independent: a foot contact is leveled only
    by `flatten_feet` and a wrist contact only by `flatten_hands`.  Toes and
    fingers are not contacts of their own; they follow the grounded foot or
    hand they hang off.
    """
    if source in FLATTEN_FOOT_SOURCES:
        return flatten_feet
    if source in FLATTEN_HAND_SOURCES:
        return flatten_hands
    return False


def grounded_contacts(
    heights: Mapping[str, float],
    thresholds: Mapping[str, float],
) -> tuple:
    """The floor a pose rests on and the limbs that touch it.

    `heights` maps every candidate - a foot, a hand or a toe - onto the
    height of its head, and `thresholds` onto how far above the floor it
    still counts as grounded.  The floor is *not* the rest floor of the rig:
    a wheel pose or a side plank rests on a mat while the pelvis stays near
    its standing height, so the floor of a pose is its own lowest contact.  A
    limb no further than its threshold above that contact is grounded.
    Returns ``(pose_floor, {grounded names})``; an empty input is
    ``(None, set())``.
    """
    if not heights:
        return None, set()
    pose_floor = min(float(value) for value in heights.values())
    grounded = {
        name
        for name, height in heights.items()
        if float(height) <= pose_floor + float(thresholds.get(name, 0.0))
    }
    return pose_floor, grounded


def level_direction(vector, rest_vector=None):
    """The leveled forward axis of a bone, ignoring its height.

    The heading (the x/y direction) is kept.  The pitch is the pitch of
    `rest_vector` when one is given - the bone's rest alignment, which is the
    orientation a foot has when the character stands flat on the floor - and
    horizontal when it is not.  Returns a unit ``(x, y, z)`` tuple, or None
    for a bone without a horizontal heading.
    """
    try:
        x, y = float(vector[0]), float(vector[1])
    except (IndexError, TypeError, ValueError):
        return None
    length = math.hypot(x, y)
    if length < 1.0e-9:
        return None

    pitch = 0.0
    if rest_vector is not None:
        try:
            rx, ry, rz = (
                float(rest_vector[0]),
                float(rest_vector[1]),
                float(rest_vector[2]),
            )
        except (IndexError, TypeError, ValueError):
            rx = ry = rz = None
        if rx is not None:
            rest_length = math.sqrt(rx * rx + ry * ry + rz * rz)
            if rest_length > 1.0e-9:
                pitch = math.atan2(rz, math.hypot(rx, ry))

    cosine = math.cos(pitch)
    return (x / length * cosine, y / length * cosine, math.sin(pitch))


def floor_level_direction(
    vector,
    height: float,
    floor: float,
    threshold: float,
    rest_vector=None,
):
    """The forward axis of a planted limb, or None.

    `vector` is the bone's current forward axis in the rig's frame and
    `height` the height of its head in that same frame.  A planted limb is
    leveled by :func:`level_direction`.  An airborne limb, or one whose head
    already sits below the floor, returns None and is left alone.
    """
    if height > floor + threshold:
        return None
    if height < floor - _FLOOR_EPSILON:
        return None
    return level_direction(vector, rest_vector)


def palm_normal(forward, index, pinky, thumb=None):
    """The unit normal of a palm plane, or None.

    `forward` is the hand's forward axis, `index` and `pinky` are the base
    points of those fingers and `thumb` the thumb's forward axis.  The palm
    plane is spanned by the hand's forward axis and the line across the
    knuckles (pinky base minus index base), so its normal is the cross
    product.  The thumb sticks out of the palm, so its direction picks the
    palm side over the back of the hand.
    """
    def subtract(a, b):
        return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

    def cross(a, b):
        return (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )

    def unit(vector):
        length = math.sqrt(sum(value * value for value in vector))
        if length < 1.0e-9:
            return None
        return tuple(value / length for value in vector)

    hand_forward = unit(forward)
    spread = unit(subtract(pinky, index))
    if hand_forward is None or spread is None:
        return None
    normal = unit(cross(hand_forward, spread))
    if normal is None:
        return None
    if thumb is not None:
        thumb_axis = unit(thumb)
        if thumb_axis is not None and sum(
            normal[i] * thumb_axis[i] for i in range(3)
        ) < 0.0:
            normal = tuple(-value for value in normal)
    return normal


def root_height_reference(bones) -> str | None:
    """The bone whose rest head marks the pelvis height, or None.

    `bones` is the bone collection of the target armature.  The first
    candidate that exists and does not stand on the floor of the rig wins;
    when none does there is nothing to measure the height from, and the pose
    is left where the rig puts it instead of being moved off its own
    origin.
    """
    floor = rest_floor(bones)
    for name in ROOT_HEIGHT_REFERENCES:
        bone = bones.get(name) if bones is not None else None
        if bone is not None and bone.head_local.z > floor + _ROOT_HEIGHT_MIN:
            return name
    return None


def root_height_carrier(bones) -> str | None:
    """The bone the height offset is written into, or None."""
    for name in ROOT_HEIGHT_CARRIERS:
        bone = bones.get(name) if bones is not None else None
        if bone is not None:
            return name
    return None

_source_rest_cache: dict | None = None
_global_position_cache: dict | None = None


def _load_rest_data(path) -> dict:
    """A rest data file as a dict, or an empty dict when it is unusable."""
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _collect_positions(data: dict, include_global: bool = False) -> dict:
    """The validated bone positions of a rest data file.

    ``{bone: ((hx, hy, hz), (tx, ty, tz))}``.  The bones whose direction is
    a convention of the rig instead of an anatomical direction (see
    ``_GLOBAL_SOURCE_BONES``) are left out, because aiming a target bone at
    them would follow the reference rig's convention rather than the body.
    `include_global` keeps them anyway; their *position* still marks the
    pelvis, which is what the root height is measured from.
    """
    positions: dict = {}
    for name, values in (data.get("positions") or {}).items():
        if not include_global and name in _GLOBAL_SOURCE_BONES:
            continue
        if (
            isinstance(values, list)
            and len(values) == 2
            and all(len(point) == 3 for point in values)
        ):
            positions[name] = tuple(
                tuple(float(value) for value in point) for point in values
            )
    return positions


def global_positions() -> dict:
    """The rest positions of the bones whose direction is a rig convention.

    The root and the pelvis bones are excluded from the source positions -
    their direction says nothing about the body - but their *position* marks
    the pelvis, which is what the root height is measured from.
    """
    global _global_position_cache
    if _global_position_cache is None:
        data = _load_rest_data(_REST_DATA)
        _global_position_cache = {
            name: values
            for name, values in _collect_positions(data, include_global=True).items()
            if name in _GLOBAL_SOURCE_BONES
        }

    return dict(_global_position_cache)


def source_rig_data() -> dict:
    """The reference source rig: rest orientations and bone positions.

    Returns ``{"orientations": {bone: (w, x, y, z)},
    "positions": {bone: ((hx, hy, hz), (tx, ty, tz))},
    "segments": {segment: (source bone, ...)},
    "predicted_chord": True}``.  The deltas of the retargeter are relative to
    the rest orientations of that rig.  A rig that rests in a different pose
    than the source rig - a Rigify human in the T-pose for example - uses the
    source bone positions to follow the source directions while preserving the
    target rig's roll convention.

    The predicted chord is what a source chain actually points at once every
    bone of it carries its own delta.  A target that collapses several source
    bones onto one control, the neck chain onto the Rigify ``neck`` control for
    example, has to follow that posed chord instead of the deepest bone's delta
    alone.

    The bones listed in ``_GLOBAL_SOURCE_BONES`` are left out, because their
    rest orientation is a convention of the rig and not an anatomical
    direction.  Empty dictionaries are returned when the data file is
    missing.
    """
    global _source_rest_cache
    if _source_rest_cache is None:
        data = _load_rest_data(_REST_DATA)

        orientations: dict = {}
        for name, values in (data.get("bones") or {}).items():
            if name in _GLOBAL_SOURCE_BONES:
                continue
            if isinstance(values, list) and len(values) == 4:
                orientations[name] = tuple(float(value) for value in values)

        # The reference rig is the no_toes variant, but the retargeter emits
        # toe2-1.L/R and the Rigify preset aims that bone at its toe_fk
        # control.  The positions of the rig with toes go in as well, so the
        # control follows the same forefoot direction.
        positions = _collect_positions(data)
        positions.update(_collect_positions(_load_rest_data(_TOE_REST_DATA)))

        _source_rest_cache = {
            "orientations": orientations,
            "positions": positions,
            "segments": dict(SEGMENT_CHAINS),
            "predicted_chord": True,
        }

    return _source_rest_cache


# Source stem -> target stem, used by the auto matcher.
_ALIASES = {
    "upperarm": "upperarm",
    "lowerarm": "lowerarm",
    "forearm": "lowerarm",
    "upperleg": "thigh",
    "thigh": "thigh",
    "lowerleg": "shin",
    "shin": "shin",
    "calf": "shin",
    "shoulder": "shoulder",
    "clavicle": "clavicle",
    "neck": "neck",
    "spine": "spine",
    "wrist": "hand",
    "hand": "hand",
    "foot": "foot",
    "toe": "toe",
    "head": "head",
    "root": "root",
    "hips": "root",
    "pelvis": "root",
}

_SEPARATORS = re.compile(r"[.\-_ ]+")
_DIGITS = re.compile(r"[0-9]+$")


def normalize(name: str) -> str:
    """Lower-cases a bone name and removes the separators."""
    return _SEPARATORS.sub("", name.strip().lower())


def stem(name: str) -> tuple:
    """Splits a bone name into its stem and its side.

    ``"upperarm01.L"`` becomes ``("upperarm", "L")``, ``"Head"`` becomes
    ``("head", "")``.
    """
    key = normalize(name)
    side = ""
    if key and key[-1] in "lr":
        side = key[-1].upper()
        key = key[:-1]
    key = _DIGITS.sub("", key)
    return key, side


def load_custom_mapping(text: str) -> dict:
    """Parses a user supplied JSON bone mapping.

    The value of a source bone is either the name of a target bone or a
    list of names, when one source bone drives several controls.
    """
    if not text or not text.strip():
        return {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Custom bone map is not valid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("Custom bone map must be a JSON object")

    mapping = {}
    for source, target in data.items():
        if isinstance(target, str):
            mapping[str(source)] = target
        elif isinstance(target, (list, tuple)):
            names = [str(name) for name in target if isinstance(name, str)]
            if names:
                mapping[str(source)] = names if len(names) > 1 else names[0]
    return mapping


def _strip_rigify_prefix(name: str) -> str:
    """Removes the DEF-/ORG-/MCH- prefix a Rigify bone may carry."""
    for prefix in _RIGIFY_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def _numbered_chain(names: list, base: str) -> list:
    """The bones called `base`, `base.001`, ... ordered by their number."""
    found = []
    for name in names:
        key = _strip_rigify_prefix(name)
        stem, _, number = key.partition(".")
        if stem != base:
            continue
        found.append((int(number) if number.isdigit() else 0, name))
    found.sort()
    return [name for _, name in found]


def _spine_controls(target_bones: list, bases: tuple = ()) -> list:
    """The chain of spine controls of a Rigify rig, from the pelvis up.

    `bases` limits the search to the given control families; by default the
    first family that the rig has is used.
    """
    for base in (bases or _RIGIFY_SPINE_CHAINS):
        chain = _numbered_chain(target_bones, base)
        if chain:
            return chain
    return []


def _distribute_chain(source_chain: list, target_chain: list) -> dict:
    """Spreads the source chain over the target chain.

    The source and the target rarely have the same number of bones, so the
    source bones are spread proportionally.  Because the pose is applied
    through absolute world rotations, a target bone that stands in for two
    source bones simply takes the later one's rotation and the skipped bend
    is folded into it - no motion is lost.

    The chain stays contiguous: the target bones never skip a source bone in
    the middle, otherwise the skipped bone would keep its rest orientation
    and break the chain.
    """
    mapping: dict = {}
    if not source_chain or not target_chain:
        return mapping

    count = len(source_chain)
    positions = len(target_chain)
    used: set = set()

    for index, target in enumerate(target_chain):
        if positions == 1:
            source_index = 0
        else:
            source_index = int(-(-index * (count - 1) // (positions - 1)))
            source_index = max(0, min(count - 1, source_index))
        source = source_chain[source_index]
        if source in used:
            # The target has more bones than the source; the extra ones stay
            # at the end of the chain and follow their parent.
            continue
        used.add(source)
        mapping[source] = target

    return mapping


def _rigify_mapping(source_bones: list, target_bones: list) -> dict:
    """Maps the source bones onto the controls of a Rigify rig.

    The spine is matched by position, not by name: the source rig counts its
    spine bones from the neck down (``spine01`` is the top one) while Rigify
    counts them from the pelvis up (``spine`` is the bottom one), so a plain
    name table turns the torso upside down.

    The limbs are matched by segment: both source bones of a segment go
    to the single FK control that drives that segment.
    """
    available = set(target_bones)
    mapping: dict = {}

    # The torso: root, spine, neck and head.
    for source, candidates in _RIGIFY_TORSO.items():
        if source not in source_bones:
            continue
        for candidate in candidates:
            if candidate in available:
                mapping[source] = candidate
                break

    source_spine = [name for name in SOURCE_SPINE if name in source_bones]
    target_spine = _spine_controls(target_bones)
    mapping.update(_distribute_chain(source_spine, target_spine))

    # A Rigify spine has two layers: the "fk" controls give the spine its
    # shape and the "tweak" controls twist the individual bones.  Both have
    # to be moved for the spine to follow the source pose.
    target_spine_fk = _spine_controls(target_bones, ("spine_fk",))
    if target_spine_fk and target_spine:
        for source, fk in _distribute_chain(source_spine, target_spine_fk).items():
            tweak = mapping.get(source)
            if tweak is None or tweak == fk:
                mapping[source] = fk
            elif isinstance(tweak, list):
                tweak.append(fk)
            else:
                mapping[source] = [tweak, fk]

    # The limbs: every bone of a segment goes to the control of that segment.
    for _segment, (stems, candidates) in _RIGIFY_SEGMENTS.items():
        for side in ("L", "R"):
            target = None
            for candidate in candidates:
                name = f"{candidate}.{side}"
                if name in available:
                    target = name
                    break
            if target is None:
                continue
            for stem_name in stems:
                source = f"{stem_name}.{side}"
                if source in source_bones:
                    mapping[source] = target

    # The pelvis bones of the source rig drive the hips control of Rigify.
    for source in ("pelvis.L", "pelvis.R"):
        if source in source_bones and "hips" in available:
            mapping[source] = "hips"

    # The fingers.
    for stem_name, candidates in _RIGIFY_FINGERS.items():
        for side in ("L", "R"):
            source = f"{stem_name}.{side}"
            if source not in source_bones:
                continue
            for candidate in candidates:
                target = f"{candidate}.{side}"
                if target in available:
                    mapping[source] = target
                    break

    return mapping


def _auto_mapping(source_bones: Iterable[str], target_bones: Iterable[str]) -> dict:
    """Matches bones by name, ignoring case, separators and side spelling."""
    by_normalized: dict[str, str] = {}
    by_stem: dict[str, list] = {}
    for target in target_bones:
        by_normalized.setdefault(normalize(target), target)
        key, side = stem(target)
        by_stem.setdefault(key, []).append((side, target))

    mapping: dict[str, str] = {}
    taken: set[str] = set()

    # Exact matches win.
    for source in source_bones:
        key = normalize(source)
        if key in by_normalized and by_normalized[key] not in taken:
            mapping[source] = by_normalized[key]
            taken.add(by_normalized[key])

    # Then the stem aliases, which also understand the side suffix.
    for source in source_bones:
        if source in mapping:
            continue
        source_stem, source_side = stem(source)
        target_stem = _ALIASES.get(source_stem)
        if not target_stem:
            continue
        for side, target in by_stem.get(target_stem, ()):  # pragma: no branch
            if target in taken:
                continue
            if source_side and side and source_side != side:
                continue
            mapping[source] = target
            taken.add(target)
            break

    return mapping


# The proximal bones of the five toes of one foot, innermost toe first.
#
# The retargeter emits a single toe bone - ``toe2-1`` - which is the bone
# that lifts the forefoot.  A source rig with toes has one proximal
# bone per toe, and driving only the second one would leave the other four at
# rest while a Rigify rig moves the whole forefoot block with its ``toe_fk``
# control.  Mapping the single source bone onto every toe bone the target has
# makes the forefoot move as a unit.
_FOREFOOT_TOES = ("toe1-1", "toe2-1", "toe3-1", "toe4-1", "toe5-1")


def _expand_forefoot(mapping: dict, target_bones: Iterable[str]) -> dict:
    """Lets the retargeter's single toe bone drive all five toes.

    The value of the mapping stays a plain name when the target rig has no
    individual toe bones, so a rig without them maps exactly as before.
    """
    available = set(target_bones)
    for side in ("L", "R"):
        source = f"toe2-1.{side}"
        current = mapping.get(source)
        if current is None:
            continue
        targets = (current,) if isinstance(current, str) else tuple(current)
        toes = tuple(
            f"{stem}.{side}" for stem in _FOREFOOT_TOES if f"{stem}.{side}" in available
        )
        # Only a mapping that already points at the toes of this foot is
        # widened; a rig that named its toe bone differently keeps it.
        if len(toes) > 1 and any(target in toes for target in targets):
            mapping[source] = list(toes)
    return mapping


def resolve(
    preset: str,
    source_bones: Iterable[str],
    target_bones: Iterable[str],
    custom_text: str = "",
) -> dict:
    """Returns a mapping of source bone name -> target bone name.

    The value is a list of target names when one source bone drives several
    controls - the forefoot toes, or both layers of a Rigify spine.  Bones
    that cannot be resolved are simply absent from the result.
    """
    source_bones = list(source_bones)
    target_bones = list(target_bones)

    if preset == "custom":
        mapping = load_custom_mapping(custom_text)
        return {source: mapping[source] for source in source_bones if source in mapping}

    if preset == "rigify":
        return _rigify_mapping(source_bones, target_bones)

    # An unknown preset maps nothing; the caller reports the empty map.
    return {}


def suggest_bone_map(target_bones: Iterable[str], preset: str = "rigify") -> dict:
    """A starting point for a custom bone map.

    The result maps every source bone the retargeter emits onto the target
    bone that is most likely to be the one: the preset's own table first,
    then the name based matcher.  A source bone without a match keeps its own
    name as a placeholder, so the template shows every bone that has to be
    looked at instead of hiding the ones that were not found.

    A target name that does not exist in the rig is simply ignored by the
    pose applier, so the template is safe to use as it is.
    """
    target_bones = list(target_bones)
    suggested: dict = {}

    if preset and preset != "custom":
        try:
            suggested.update(resolve(preset, SOURCE_BONES, target_bones))
        except ValueError:  # pragma: no cover - a broken custom map
            pass

    for source, target in _expand_forefoot(
        _auto_mapping(SOURCE_BONES, target_bones), target_bones
    ).items():
        suggested.setdefault(source, target)

    template: dict = {}
    for source in SOURCE_BONES:
        value = suggested.get(source, source)
        if isinstance(value, (list, tuple)):
            value = list(value)
        template[source] = value
    return template


def enable_fk(armature) -> int:
    """Switches every Rigify limb of the rig into FK mode.

    Rigify drives the limbs with inverse kinematics by default and the FK
    controls are ignored while the IK is active, so the pose would be lost.
    Returns the number of switches that were flipped.
    """
    count = 0
    for pb in armature.pose.bones:
        if "IK_FK" in pb.keys():
            pb["IK_FK"] = 1.0
            count += 1
    return count


PRESET_ITEMS = (
    ("rigify", "Rigify (FK)", "The control bones of a Rigify human rig"),
    ("custom", "Custom map", "A JSON object mapping source bone names to rig bones"),
)


def describe(mapping: Mapping[str, str | list[str]]) -> str:
    return f"{len(mapping)} bone(s) mapped"
