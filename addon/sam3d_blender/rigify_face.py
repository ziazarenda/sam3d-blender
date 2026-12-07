"""Drives a Rigify face rig with the 52 ARKit blendshape scores.

Rigify animates the face through pose bones, not through shape keys.  The
deforming bones sit behind a stack of constraints, so the *control* bones have
to be moved instead.  This module maps every coefficient onto the controls of
the standard Rigify human face rig and adds the result to whatever pose the
artist already made.

The offsets are expressed in fractions of the head size for locations and in
radians for rotations, then converted from armature space into the local space
of each control bone.  That keeps the same expression readable on a 1.7 m
human and on a scaled-up character: a pose that is 2 % of the head height is
always 2 % of the head height, independent of the rig's units.

Rigify releases name a few of the face controls differently (the jaw rig has
``lips.L`` in some versions while others only have ``lip.T.L``/``lip.B.L``),
so every semantic target carries a list of candidate names and the first one
that exists on the rig wins.
"""

from __future__ import annotations

import json
import math

# The state lives in a custom property of the armature object.  It records the
# offset this add-on added to every control, so the next Apply or Reset can
# subtract exactly what it added without disturbing the artist's own pose.
_STATE_PROPERTY = "sam3d_rigify_face_state"


# ---------------------------------------------------------------------------
# Quaternion and matrix helpers
#
# The module stays free of bpy and mathutils so the table and the maths can be
# tested outside Blender.  The helpers use (w, x, y, z) quaternions exactly
# like Blender does.
# ---------------------------------------------------------------------------


def _quat_identity() -> tuple:
    return (1.0, 0.0, 0.0, 0.0)


def _quat_normalize(quat) -> tuple:
    w, x, y, z = (float(value) for value in quat)
    length = math.sqrt(w * w + x * x + y * y + z * z)
    if length < 1.0e-12:
        return _quat_identity()
    return (w / length, x / length, y / length, z / length)


def _quat_multiply(left, right) -> tuple:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return (
        lw * rw - lx * rx - ly * ry - lz * rz,
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
    )


def _quat_inverse(quat) -> tuple:
    w, x, y, z = _quat_normalize(quat)
    return (w, -x, -y, -z)


def _quat_from_axis_angle(axis, angle: float) -> tuple:
    ax, ay, az = (float(value) for value in axis)
    length = math.sqrt(ax * ax + ay * ay + az * az)
    if length < 1.0e-12:
        return _quat_identity()
    half = 0.5 * float(angle)
    sine = math.sin(half) / length
    return _quat_normalize((math.cos(half), ax * sine, ay * sine, az * sine))


def _quat_from_xyz(rx: float, ry: float, rz: float) -> tuple:
    """A quaternion from an armature space XYZ rotation (radians)."""
    qx = _quat_from_axis_angle((1.0, 0.0, 0.0), rx)
    qy = _quat_from_axis_angle((0.0, 1.0, 0.0), ry)
    qz = _quat_from_axis_angle((0.0, 0.0, 1.0), rz)
    return _quat_normalize(_quat_multiply(qz, _quat_multiply(qy, qx)))


def _matrix_identity() -> tuple:
    return (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )


def _matrix_multiply(left, right) -> tuple:
    return tuple(
        tuple(
            sum(left[row][index] * right[index][column] for index in range(3))
            for column in range(3)
        )
        for row in range(3)
    )


def _matrix_transpose(matrix) -> tuple:
    return tuple(tuple(matrix[column][row] for column in range(3)) for row in range(3))


def _matrix_vector(matrix, vector) -> tuple:
    return tuple(
        sum(matrix[row][index] * vector[index] for index in range(3))
        for row in range(3)
    )


def _quat_to_matrix(quat) -> tuple:
    w, x, y, z = _quat_normalize(quat)
    return (
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)),
        (2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)),
        (2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)),
    )


def _matrix_to_quat(matrix) -> tuple:
    """The quaternion of a 3x3 rotation matrix, with no scale assumed."""
    trace = matrix[0][0] + matrix[1][1] + matrix[2][2]
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quat = (
            0.25 * scale,
            (matrix[2][1] - matrix[1][2]) / scale,
            (matrix[0][2] - matrix[2][0]) / scale,
            (matrix[1][0] - matrix[0][1]) / scale,
        )
    elif matrix[0][0] > matrix[1][1] and matrix[0][0] > matrix[2][2]:
        scale = math.sqrt(1.0 + matrix[0][0] - matrix[1][1] - matrix[2][2]) * 2.0
        quat = (
            (matrix[2][1] - matrix[1][2]) / scale,
            0.25 * scale,
            (matrix[0][1] + matrix[1][0]) / scale,
            (matrix[0][2] + matrix[2][0]) / scale,
        )
    elif matrix[1][1] > matrix[2][2]:
        scale = math.sqrt(1.0 + matrix[1][1] - matrix[0][0] - matrix[2][2]) * 2.0
        quat = (
            (matrix[0][2] - matrix[2][0]) / scale,
            (matrix[0][1] + matrix[1][0]) / scale,
            0.25 * scale,
            (matrix[1][2] + matrix[2][1]) / scale,
        )
    else:
        scale = math.sqrt(1.0 + matrix[2][2] - matrix[0][0] - matrix[1][1]) * 2.0
        quat = (
            (matrix[1][0] - matrix[0][1]) / scale,
            (matrix[0][2] + matrix[2][0]) / scale,
            (matrix[1][2] + matrix[2][1]) / scale,
            0.25 * scale,
        )
    return _quat_normalize(quat)


def _quat_to_axis_angle(quat) -> tuple:
    w, x, y, z = _quat_normalize(quat)
    w = max(-1.0, min(1.0, w))
    angle = 2.0 * math.acos(w)
    sine = math.sqrt(max(0.0, 1.0 - w * w))
    if sine < 1.0e-9:
        return (0.0, 1.0, 0.0, 0.0)
    return (angle, x / sine, y / sine, z / sine)


def _quat_to_euler_xyz(quat) -> tuple:
    """The XYZ Euler angles of a quaternion, in radians."""
    matrix = _quat_to_matrix(quat)
    sy = -matrix[2][0]
    cy = math.sqrt(max(0.0, matrix[0][0] * matrix[0][0] + matrix[1][0] * matrix[1][0]))
    if cy > 1.0e-8:
        rx = math.atan2(matrix[2][1], matrix[2][2])
        ry = math.atan2(sy, cy)
        rz = math.atan2(matrix[1][0], matrix[0][0])
    else:
        rx = math.atan2(-matrix[1][2], matrix[1][1])
        ry = math.atan2(sy, cy)
        rz = 0.0
    return (rx, ry, rz)


def _matrix_from_bone(pose_bone) -> tuple:
    """The rest rotation of a pose bone, in armature space."""
    bone = getattr(pose_bone, "bone", None)
    matrix = getattr(bone, "matrix_local", None)
    if matrix is None:
        return _matrix_identity()
    try:
        if hasattr(matrix, "to_3x3"):
            matrix = matrix.to_3x3()
        return tuple(
            tuple(float(matrix[row][column]) for column in range(3))
            for row in range(3)
        )
    except (IndexError, TypeError, ValueError):  # pragma: no cover - broken data
        return _matrix_identity()


def _localize_rotation(bone_matrix, quat) -> tuple:
    """Turns an armature space rotation into a rotation of the bone local basis."""
    rotation = _quat_to_matrix(quat)
    local = _matrix_multiply(
        _matrix_transpose(bone_matrix),
        _matrix_multiply(rotation, bone_matrix),
    )
    return _matrix_to_quat(local)


# ---------------------------------------------------------------------------
# Blendshape -> Rigify control table
# ---------------------------------------------------------------------------
#
# Every entry is a tuple of (target, location, rotation) operations:
#
#   target    A semantic name from _CONTROL_CANDIDATES.
#   location  Armature space offset in fractions of the head size.  The
#             character faces -Y, +X is the character's left and +Z is up.
#   rotation  Armature space XYZ Euler offsets in radians.
#
# A coefficient may drive more than one control; all of its operations are
# summed, which is what makes the application additive.
#
# The table values are the raw offsets.  Calibration against a generated
# Rigify face rig showed that the brow, cheek, mouth and eye controls only
# reach about two thirds of the anatomical travel at a full blendshape
# weight, so those targets carry a gain that brings a weight of 1.0 to a
# realistic expression.  The eyelids and the jaw already matched the rig and
# keep a gain of 1.0.


def _op(target: str, location=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0)) -> tuple:
    return (target, tuple(float(value) for value in location),
            tuple(float(value) for value in rotation))


# Per-control calibration gain applied to every offset of that control.
_TARGET_GAIN = {
    "brow.T.L": 1.5,
    "brow.T.R": 1.5,
    "brow.B.L": 1.5,
    "brow.B.R": 1.5,
    "cheek.T.L": 1.5,
    "cheek.T.R": 1.5,
    "cheek.B.L": 1.5,
    "cheek.B.R": 1.5,
    "lip.T": 1.5,
    "lip.B": 1.5,
    "corner.L": 1.5,
    "corner.R": 1.5,
    "lip.T.L": 1.5,
    "lip.T.R": 1.5,
    "lip.B.L": 1.5,
    "lip.B.R": 1.5,
    "eye.L": 1.5,
    "eye.R": 1.5,
}


BLENDSHAPE_MAP = {
    "_neutral": (),

    # Brows -----------------------------------------------------------------
    # A gentle drop keeps a smile-squint from reading as an angry scowl.
    "browDownLeft": (
        _op("brow.T.L", (0.0, 0.0, -0.008)),
        _op("brow.B.L", (0.0, 0.0, -0.008)),
    ),
    "browDownRight": (
        _op("brow.T.R", (0.0, 0.0, -0.008)),
        _op("brow.B.R", (0.0, 0.0, -0.008)),
    ),
    "browInnerUp": (
        _op("brow.T.L", (-0.004, 0.0, 0.018)),
        _op("brow.T.R", (0.004, 0.0, 0.018)),
    ),
    "browOuterUpLeft": (_op("brow.T.L", (0.008, 0.0, 0.022)),),
    "browOuterUpRight": (_op("brow.T.R", (-0.008, 0.0, 0.022)),),

    # Cheeks ----------------------------------------------------------------
    # The cheek tip drives the puff; the lower cheek follows at a fraction so
    # the whole cheek rounds out without over-stacking the tip.
    "cheekPuff": (
        _op("cheek.T.L", (0.028, -0.006, 0.004)),
        _op("cheek.B.L", (0.014, 0.0, 0.0)),
        _op("cheek.T.R", (-0.028, -0.006, 0.004)),
        _op("cheek.B.R", (-0.014, 0.0, 0.0)),
    ),
    "cheekSquintLeft": (
        _op("cheek.T.L", (0.008, 0.0, 0.025)),
    ),
    "cheekSquintRight": (
        _op("cheek.T.R", (-0.008, 0.0, 0.025)),
    ),

    # Eyes ------------------------------------------------------------------
    # The upper lid carries the blink; the lower lid only rises a little so
    # the lids meet instead of crossing over each other.
    "eyeBlinkLeft": (
        _op("lid.T.L", (0.0, 0.0, -0.055)),
        _op("lid.B.L", (0.0, 0.0, 0.012)),
    ),
    "eyeBlinkRight": (
        _op("lid.T.R", (0.0, 0.0, -0.055)),
        _op("lid.B.R", (0.0, 0.0, 0.012)),
    ),
    "eyeLookDownLeft": (_op("eye.L", rotation=(0.25, 0.0, 0.0)),),
    "eyeLookDownRight": (_op("eye.R", rotation=(0.25, 0.0, 0.0)),),
    "eyeLookInLeft": (_op("eye.L", rotation=(0.0, 0.0, -0.20)),),
    "eyeLookInRight": (_op("eye.R", rotation=(0.0, 0.0, 0.20)),),
    "eyeLookOutLeft": (_op("eye.L", rotation=(0.0, 0.0, 0.20)),),
    "eyeLookOutRight": (_op("eye.R", rotation=(0.0, 0.0, -0.20)),),
    "eyeLookUpLeft": (_op("eye.L", rotation=(-0.25, 0.0, 0.0)),),
    "eyeLookUpRight": (_op("eye.R", rotation=(-0.25, 0.0, 0.0)),),
    # A squint narrows the eye without closing it; the heavy lifting belongs
    # to eyeBlink, so the lid travel here stays small.
    "eyeSquintLeft": (
        _op("lid.T.L", (0.0, 0.0, -0.010)),
        _op("lid.B.L", (0.0, 0.0, 0.008)),
        _op("cheek.T.L", (0.0, 0.0, 0.012)),
    ),
    "eyeSquintRight": (
        _op("lid.T.R", (0.0, 0.0, -0.010)),
        _op("lid.B.R", (0.0, 0.0, 0.008)),
        _op("cheek.T.R", (0.0, 0.0, 0.012)),
    ),
    "eyeWideLeft": (
        _op("lid.T.L", (0.0, 0.0, 0.035)),
        _op("lid.B.L", (0.0, 0.0, -0.018)),
        _op("brow.T.L", (0.0, 0.0, 0.008)),
    ),
    "eyeWideRight": (
        _op("lid.T.R", (0.0, 0.0, 0.035)),
        _op("lid.B.R", (0.0, 0.0, -0.018)),
        _op("brow.T.R", (0.0, 0.0, 0.008)),
    ),

    # Jaw -------------------------------------------------------------------
    "jawForward": (_op("jaw", (0.0, -0.025, 0.0)),),
    "jawLeft": (_op("jaw", (0.020, 0.0, 0.0)),),
    "jawOpen": (
        _op("jaw", (0.0, -0.018, 0.0), rotation=(0.22, 0.0, 0.0)),
    ),
    "jawRight": (_op("jaw", (-0.020, 0.0, 0.0)),),

    # Mouth ----------------------------------------------------------------
    "mouthClose": (
        _op("lip.T", (0.0, 0.0, -0.013)),
        _op("lip.T.L", (0.0, 0.0, -0.013)),
        _op("lip.T.R", (0.0, 0.0, -0.013)),
        _op("lip.B", (0.0, 0.0, 0.010)),
        _op("lip.B.L", (0.0, 0.0, 0.010)),
        _op("lip.B.R", (0.0, 0.0, 0.010)),
    ),
    "mouthDimpleLeft": (
        _op("lip.T.L", (0.012, 0.0, 0.016)),
        _op("lip.B.L", (0.012, 0.0, 0.016)),
        _op("cheek.T.L", (0.0, 0.0, 0.006)),
    ),
    "mouthDimpleRight": (
        _op("lip.T.R", (-0.012, 0.0, 0.016)),
        _op("lip.B.R", (-0.012, 0.0, 0.016)),
        _op("cheek.T.R", (0.0, 0.0, 0.006)),
    ),
    "mouthFrownLeft": (
        _op("corner.L", (-0.002, 0.0, -0.016)),
        _op("lip.T.L", (0.0, 0.0, -0.006)),
        _op("lip.B.L", (0.0, 0.0, -0.006)),
    ),
    "mouthFrownRight": (
        _op("corner.R", (0.002, 0.0, -0.016)),
        _op("lip.T.R", (0.0, 0.0, -0.006)),
        _op("lip.B.R", (0.0, 0.0, -0.006)),
    ),
    "mouthFunnel": (
        _op("lip.T.L", (-0.010, -0.016, 0.0)),
        _op("lip.B.L", (-0.010, -0.016, 0.0)),
        _op("lip.T.R", (0.010, -0.016, 0.0)),
        _op("lip.B.R", (0.010, -0.016, 0.0)),
    ),
    "mouthLeft": (
        _op("lip.T.L", (0.016, 0.0, 0.0)),
        _op("lip.T.R", (0.016, 0.0, 0.0)),
        _op("lip.B.L", (0.016, 0.0, 0.0)),
        _op("lip.B.R", (0.016, 0.0, 0.0)),
    ),
    "mouthLowerDownLeft": (
        _op("lip.B.L", (0.004, 0.0, -0.024)),
        _op("lip.B", (0.0, 0.0, -0.010)),
    ),
    "mouthLowerDownRight": (
        _op("lip.B.R", (-0.004, 0.0, -0.024)),
        _op("lip.B", (0.0, 0.0, -0.010)),
    ),
    "mouthPressLeft": (
        _op("lip.T.L", (0.0, 0.0, -0.010)),
        _op("lip.B.L", (0.0, 0.0, 0.010)),
    ),
    "mouthPressRight": (
        _op("lip.T.R", (0.0, 0.0, -0.010)),
        _op("lip.B.R", (0.0, 0.0, 0.010)),
    ),
    "mouthPucker": (
        _op("lip.T.L", (-0.012, -0.018, 0.0)),
        _op("lip.B.L", (-0.012, -0.018, 0.0)),
        _op("lip.T.R", (0.012, -0.018, 0.0)),
        _op("lip.B.R", (0.012, -0.018, 0.0)),
    ),
    "mouthRight": (
        _op("lip.T.L", (-0.016, 0.0, 0.0)),
        _op("lip.T.R", (-0.016, 0.0, 0.0)),
        _op("lip.B.L", (-0.016, 0.0, 0.0)),
        _op("lip.B.R", (-0.016, 0.0, 0.0)),
    ),
    "mouthRollLower": (
        _op("lip.B.L", (0.0, 0.0, 0.006), (0.15, 0.0, 0.0)),
        _op("lip.B.R", (0.0, 0.0, 0.006), (0.15, 0.0, 0.0)),
    ),
    "mouthRollUpper": (
        _op("lip.T.L", (0.0, 0.0, -0.004), (-0.15, 0.0, 0.0)),
        _op("lip.T.R", (0.0, 0.0, -0.004), (-0.15, 0.0, 0.0)),
    ),
    "mouthShrugLower": (
        _op("lip.B.L", (0.0, 0.0, 0.018)),
        _op("lip.B.R", (0.0, 0.0, 0.018)),
    ),
    "mouthShrugUpper": (
        _op("lip.T.L", (0.0, 0.0, 0.016)),
        _op("lip.T.R", (0.0, 0.0, 0.016)),
    ),
    # The smile is the stronger shape: the corners pull wide and up on the
    # outer lip controls and the cheek lift, so they sit above the centre of
    # the upper lip instead of letting mouthUpperUp bow the lip into an
    # inverted "M".
    "mouthSmileLeft": (
        _op("corner.L", (0.020, 0.010, 0.032)),
        _op("lip.B.L", (0.010, 0.004, 0.020)),
        _op("lip.T.L", (0.006, 0.004, 0.012)),
        _op("cheek.T.L", (0.0, 0.0, 0.012)),
    ),
    "mouthSmileRight": (
        _op("corner.R", (-0.020, 0.010, 0.032)),
        _op("lip.B.R", (-0.010, 0.004, 0.020)),
        _op("lip.T.R", (-0.006, 0.004, 0.012)),
        _op("cheek.T.R", (0.0, 0.0, 0.012)),
    ),
    "mouthStretchLeft": (
        _op("corner.L", (0.018, 0.0, 0.0)),
        _op("lip.T.L", (0.016, 0.0, 0.0)),
        _op("lip.B.L", (0.016, 0.0, 0.0)),
    ),
    "mouthStretchRight": (
        _op("corner.R", (-0.018, 0.0, 0.0)),
        _op("lip.T.R", (-0.016, 0.0, 0.0)),
        _op("lip.B.R", (-0.016, 0.0, 0.0)),
    ),
    # Small on purpose: a high weight must not outrun the corners. The
    # centre control lifts Cupid's bow, the side controls the outer lip.
    "mouthUpperUpLeft": (
        _op("lip.T.L", (0.004, 0.0, 0.012)),
        _op("lip.T", (0.0, 0.0, 0.004)),
    ),
    "mouthUpperUpRight": (
        _op("lip.T.R", (-0.004, 0.0, 0.012)),
        _op("lip.T", (0.0, 0.0, 0.004)),
    ),

    # Nose ------------------------------------------------------------------
    "noseSneerLeft": (_op("nose.L", (0.0, -0.004, 0.025)),),
    "noseSneerRight": (_op("nose.R", (0.0, -0.004, 0.025)),),
}


# The candidate control bone names of every semantic target.  A generated
# Rigify rig uses the first names on Blender 5.x; older 4.2 rigs use the
# shorter names.  The first name that exists in the rig wins.
_CONTROL_CANDIDATES = {
    "brow.T.L": ("brow.T.L", "brow.T.L.001"),
    "brow.T.R": ("brow.T.R", "brow.T.R.001"),
    "brow.B.L": ("brow.B.L", "brow.B.L.001"),
    "brow.B.R": ("brow.B.R", "brow.B.R.001"),
    "cheek.T.L": ("cheek.T.L", "cheek.T.L.001"),
    "cheek.T.R": ("cheek.T.R", "cheek.T.R.001"),
    "cheek.B.L": ("cheek.B.L", "cheek.B.L.001"),
    "cheek.B.R": ("cheek.B.R", "cheek.B.R.001"),
    "lid.T.L": ("lid.T.L", "eyelid.T.L"),
    "lid.T.R": ("lid.T.R", "eyelid.T.R"),
    "lid.B.L": ("lid.B.L", "eyelid.B.L"),
    "lid.B.R": ("lid.B.R", "eyelid.B.R"),
    "eye.L": ("eye.L", "master_eye.L"),
    "eye.R": ("eye.R", "master_eye.R"),
    "jaw": ("jaw_master", "jaw"),
    "lip.T": ("lip.T",),
    "lip.T.L": ("lip.T.L", "lip.T.L.001"),
    "lip.T.R": ("lip.T.R", "lip.T.R.001"),
    "lip.B": ("lip.B",),
    "lip.B.L": ("lip.B.L", "lip.B.L.001"),
    "lip.B.R": ("lip.B.R", "lip.B.R.001"),
    # Legacy super_face control, absent on the modern skin-face (MPFB) rig.
    # Kept so an old custom map that asks for it still resolves.
    "lips.L": ("lips.L", "lip.T.L", "lip.T.L.001", "lip.B.L", "lip.B.L.001"),
    "lips.R": ("lips.R", "lip.T.R", "lip.T.R.001", "lip.B.R", "lip.B.R.001"),
    # The mouth corner: the legacy rigs drive it with lips.L, the modern
    # skin-face rigs with the lip_end chain.  Both raise the corner above the
    # centre of the lip, so a single semantic covers both.
    "corner.L": ("lips.L", "lip_end.L.001", "lip.T.L.001", "lip.B.L.001"),
    "corner.R": ("lips.R", "lip_end.R.001", "lip.T.R.001", "lip.B.R.001"),
    "nose.L": ("nose.L", "nose.L.001"),
    "nose.R": ("nose.R", "nose.R.001"),
    "head": ("head", "ORG-head"),
}

# The groups that tell a Rigify face rig apart from an ordinary rig that only
# happens to have a bone called "head".
_FACE_MARKERS = (
    "brow.T.L", "brow.B.L", "lid.T.L", "lid.B.L", "cheek.T.L",
    "lip.T.L", "lips.L", "eye.L",
)


def _pose_bones(armature) -> dict:
    pose = getattr(armature, "pose", None)
    bones = getattr(pose, "bones", None)
    if bones is None:
        return {}
    try:
        return {bone.name: bone for bone in bones}
    except (AttributeError, TypeError):  # pragma: no cover - not a bpy rig
        return {}


def resolve_controls(armature) -> dict:
    """Maps every semantic control onto an existing pose bone name.

    Targets that the rig does not have are left out.  The result is the
    translation table between :data:`BLENDSHAPE_MAP` and the actual rig.
    """
    names = set(_pose_bones(armature))
    controls = {}
    for semantic, candidates in _CONTROL_CANDIDATES.items():
        for candidate in candidates:
            if candidate in names:
                controls[semantic] = candidate
                break
    return controls


def has_face_controls(armature) -> bool:
    """True when `armature` has the controls of a Rigify face rig.

    A standard human Rigify metarig has all of them.  Requiring a few
    independent groups keeps an ordinary armature with a lone ``head`` bone
    from being mistaken for a face rig.
    """
    controls = resolve_controls(armature)
    found = sum(1 for name in _FACE_MARKERS if name in controls)
    return found >= 3 and ("jaw" in controls or "lips.L" in controls)


def head_size(armature) -> float:
    """The size of the head in Blender units.

    The length of the Rigify ``head`` control scales with the character, so
    it is the natural unit for the location offsets.  Rigs without it fall
    back to the face control bounds and finally to a human head height.
    """
    bones = _pose_bones(armature)
    for name in ("head", "ORG-head", "face", "ORG-face"):
        pose_bone = bones.get(name)
        length = float(getattr(getattr(pose_bone, "bone", None), "length", 0.0) or 0.0)
        if length > 1.0e-6:
            return length

    points = []
    for name in resolve_controls(armature).values():
        bone = getattr(bones.get(name), "bone", None)
        if bone is None:
            continue
        for attribute in ("head_local", "tail_local"):
            point = getattr(bone, attribute, None)
            if point is None:
                continue
            try:
                points.append((float(point[0]), float(point[1]), float(point[2])))
            except (IndexError, TypeError, ValueError):
                pass
    if points:
        extents = [
            max(point[index] for point in points)
            - min(point[index] for point in points)
            for index in range(3)
        ]
        size = max(extents[1] * 1.5, extents[2], extents[0] * 1.5)
        if size > 1.0e-3:
            return size
    return 0.20


# ---------------------------------------------------------------------------
# Pose bone transform access
# ---------------------------------------------------------------------------


def _bone_rotation_mode(pose_bone) -> str:
    return str(getattr(pose_bone, "rotation_mode", "QUATERNION"))


def _get_bone_quaternion(pose_bone) -> tuple:
    mode = _bone_rotation_mode(pose_bone)
    if mode == "QUATERNION":
        value = getattr(pose_bone, "rotation_quaternion", _quat_identity())
        try:
            return _quat_normalize(tuple(float(item) for item in value))
        except (TypeError, ValueError):  # pragma: no cover - broken data
            return _quat_identity()
    if mode == "AXIS_ANGLE":
        value = getattr(pose_bone, "rotation_axis_angle", (0.0, 0.0, 1.0, 0.0))
        try:
            angle = float(value[0])
            axis = (float(value[1]), float(value[2]), float(value[3]))
            return _quat_from_axis_angle(axis, angle)
        except (IndexError, TypeError, ValueError):  # pragma: no cover
            return _quat_identity()
    value = getattr(pose_bone, "rotation_euler", (0.0, 0.0, 0.0))
    try:
        return _quat_from_xyz(*(float(item) for item in value[:3]))
    except (TypeError, ValueError):  # pragma: no cover
        return _quat_identity()


def _set_bone_quaternion(pose_bone, quat) -> None:
    mode = _bone_rotation_mode(pose_bone)
    if mode == "QUATERNION":
        pose_bone.rotation_quaternion = _quat_normalize(quat)
    elif mode == "AXIS_ANGLE":
        pose_bone.rotation_axis_angle = _quat_to_axis_angle(quat)
    else:
        pose_bone.rotation_euler = _quat_to_euler_xyz(quat)


def _rotation_channel(pose_bone) -> str:
    mode = _bone_rotation_mode(pose_bone)
    if mode == "AXIS_ANGLE":
        return "rotation_axis_angle"
    if mode == "QUATERNION":
        return "rotation_quaternion"
    return "rotation_euler"


def _bone_location(pose_bone) -> tuple:
    value = getattr(pose_bone, "location", (0.0, 0.0, 0.0))
    try:
        return tuple(float(item) for item in value[:3])
    except (TypeError, ValueError):  # pragma: no cover - broken data
        return (0.0, 0.0, 0.0)


def _compose_offset(pose_bone, location, rotation, inverse: bool = False) -> None:
    """Adds (or removes) a bone local location and rotation offset."""
    current_location = _bone_location(pose_bone)
    if inverse:
        pose_bone.location = tuple(
            current_location[index] - location[index] for index in range(3)
        )
        rotation = _quat_inverse(rotation)
    else:
        pose_bone.location = tuple(
            current_location[index] + location[index] for index in range(3)
        )

    current_rotation = _get_bone_quaternion(pose_bone)
    # A local offset is pre-multiplied, so removing it is the inverse
    # operation and leaves the artist's own pose untouched.
    _set_bone_quaternion(pose_bone, _quat_multiply(rotation, current_rotation))


# ---------------------------------------------------------------------------
# Offset state
# ---------------------------------------------------------------------------


def _read_state(armature) -> dict:
    try:
        raw = armature.get(_STATE_PROPERTY, "")
    except AttributeError:  # pragma: no cover - not a bpy object
        return {}
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        data = json.loads(raw)
    except ValueError:  # pragma: no cover - a corrupt property
        return {}
    bones = data.get("bones") if isinstance(data, dict) else None
    return bones if isinstance(bones, dict) else {}


def _write_state(armature, bones: dict) -> None:
    payload = json.dumps({"bones": bones}, sort_keys=True)
    try:
        armature[_STATE_PROPERTY] = payload
    except (AttributeError, TypeError):  # pragma: no cover - not a bpy object
        pass


def clear_state(armature) -> None:
    """Forgets the recorded offsets without touching the controls.

    A full pose reset (:func:`pose_applier.reset_pose`) already zeroes every
    control, so the offsets must not be subtracted again by a later Reset
    Face.  This only drops the record; the face controls stay as they are.
    """
    _write_state(armature, {})


def _state_offsets(entry: dict) -> tuple | None:
    """The (location, rotation) of one stored bone entry, or None."""
    if not isinstance(entry, dict):
        return None
    try:
        location = tuple(
            float(value) for value in entry.get("location", (0.0, 0.0, 0.0))
        )
        rotation = tuple(
            float(value) for value in entry.get("rotation", _quat_identity())
        )
    except (TypeError, ValueError):
        return None
    return location, _quat_normalize(rotation)


# ---------------------------------------------------------------------------
# Applying the expression
# ---------------------------------------------------------------------------


def _as_float(value, fallback: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def _clamp(value) -> float:
    return max(0.0, min(1.0, _as_float(value, 0.0)))


def apply_face(armature, scores: dict, head_rotation=None, keyframe: bool = False,
               frame: int = 0, strength: float = 1.0) -> dict:
    """Applies the ARKit scores to the Rigify face controls of `armature`.

    `head_rotation` is an optional armature space quaternion
    ``(w, x, y, z)`` for the head control.  `strength` scales the expression
    offsets, not the head rotation, so the same estimation can be softened or
    exaggerated without recalibrating the table.  Returns a report with the
    number of mapped blendshapes and the driven controls.
    """
    bones = _pose_bones(armature)
    controls = resolve_controls(armature)
    previous = _read_state(armature)

    scale = head_size(armature)
    expression_scale = max(0.0, _as_float(strength, 1.0))
    accumulated: dict[str, dict] = {}
    unmatched = []
    matched = 0

    for name, operations in BLENDSHAPE_MAP.items():
        value = _clamp((scores or {}).get(name, 0.0))
        resolved = not operations  # _neutral maps to no control by design
        if operations:
            resolved = any(target in controls for target, _loc, _rot in operations)
        if resolved:
            matched += 1
        else:
            unmatched.append(name)

        weight = value * expression_scale
        if weight <= 0.0:
            continue
        for target, location, rotation in operations:
            bone_name = controls.get(target)
            if bone_name is None:
                continue
            gain = _TARGET_GAIN.get(target, 1.0)
            entry = accumulated.setdefault(
                bone_name,
                {"location": [0.0, 0.0, 0.0], "rotation": _quat_identity()},
            )
            for index in range(3):
                entry["location"][index] += location[index] * weight * gain
            if any(rotation):
                entry["rotation"] = _quat_multiply(
                    _quat_from_xyz(
                        *(angle * weight * gain for angle in rotation)
                    ),
                    entry["rotation"],
                )

    head_bone = None
    if head_rotation is not None:
        head_bone = controls.get("head")
        if head_bone is not None:
            entry = accumulated.setdefault(
                head_bone,
                {"location": [0.0, 0.0, 0.0], "rotation": _quat_identity()},
            )
            entry["rotation"] = _quat_multiply(
                _quat_normalize(head_rotation), entry["rotation"]
            )

    # Remove the offsets of the previous run before the new ones are added.
    for bone_name, entry in previous.items():
        pose_bone = bones.get(bone_name)
        offsets = _state_offsets(entry)
        if pose_bone is not None and offsets is not None:
            _compose_offset(pose_bone, offsets[0], offsets[1], inverse=True)

    state = {}
    for bone_name, entry in accumulated.items():
        pose_bone = bones.get(bone_name)
        if pose_bone is None:
            continue
        bone_matrix = _matrix_from_bone(pose_bone)
        local_location = _matrix_vector(
            _matrix_transpose(bone_matrix),
            (entry["location"][0] * scale,
             entry["location"][1] * scale,
             entry["location"][2] * scale),
        )
        local_rotation = _localize_rotation(bone_matrix, entry["rotation"])
        _compose_offset(pose_bone, local_location, local_rotation)
        state[bone_name] = {
            "location": list(local_location),
            "rotation": list(local_rotation),
            "mode": _bone_rotation_mode(pose_bone),
        }

    _write_state(armature, state)

    if keyframe:
        # Key the union of the old and new controls so a control that returns
        # to rest still gets a key at this frame.
        for bone_name in sorted(set(previous) | set(state)):
            pose_bone = bones.get(bone_name)
            if pose_bone is None:
                continue
            try:
                pose_bone.keyframe_insert("location", frame=frame)
                pose_bone.keyframe_insert(_rotation_channel(pose_bone), frame=frame)
            except (AttributeError, TypeError, RuntimeError):  # pragma: no cover
                pass

    return {
        "matched": matched,
        "unmatched": unmatched,
        "bones": sorted(state),
        "head": head_bone,
    }


def reset_face(armature) -> int:
    """Removes every offset that :func:`apply_face` added.

    Only the offsets this add-on recorded are subtracted, so a pose the
    artist made on top of the expression is kept.  Returns the number of
    control bones that were cleared.
    """
    bones = _pose_bones(armature)
    previous = _read_state(armature)
    cleared = 0
    for bone_name, entry in previous.items():
        pose_bone = bones.get(bone_name)
        offsets = _state_offsets(entry)
        if pose_bone is None or offsets is None:
            continue
        _compose_offset(pose_bone, offsets[0], offsets[1], inverse=True)
        cleared += 1
    clear_state(armature)
    return cleared


# ---------------------------------------------------------------------------
# Optional head rotation in a face result
# ---------------------------------------------------------------------------


def _coerce_rotation(value, degrees: bool = False) -> tuple | None:
    """Turns the common rotation spellings into a (w, x, y, z) quaternion."""
    if value is None:
        return None

    if isinstance(value, dict):
        if "quaternion" in value:
            return _coerce_rotation(value["quaternion"], degrees)
        if "rotation" in value:
            return _coerce_rotation(value["rotation"], degrees)
        if "euler" in value:
            return _coerce_rotation(value["euler"], degrees)
        if "matrix" in value:
            return _coerce_rotation(value["matrix"], degrees)
        if all(key in value for key in ("w", "x", "y", "z")):
            return _quat_normalize(
                (value["w"], value["x"], value["y"], value["z"])
            )
        return None

    if isinstance(value, (list, tuple)):
        if len(value) == 1 and isinstance(value[0], (list, tuple)):
            return _coerce_rotation(value[0], degrees)
        if len(value) == 4 and not isinstance(value[0], (list, tuple)):
            return _quat_normalize(tuple(float(item) for item in value))
        if len(value) == 3 and not isinstance(value[0], (list, tuple)):
            angles = tuple(float(item) for item in value)
            if degrees or any(abs(item) > 2.0 * math.pi for item in angles):
                angles = tuple(math.radians(item) for item in angles)
            return _quat_from_xyz(*angles)
        if len(value) == 9 and all(
            isinstance(item, (int, float)) for item in value
        ):
            matrix = tuple(
                tuple(float(value[row * 3 + column]) for column in range(3))
                for row in range(3)
            )
            return _matrix_to_quat(matrix)
        if len(value) == 16 and all(
            isinstance(item, (int, float)) for item in value
        ):
            matrix = tuple(
                tuple(float(value[row * 4 + column]) for column in range(3))
                for row in range(3)
            )
            return _matrix_to_quat(matrix)
        # A 4x4 matrix as a nested list.
        try:
            if len(value) == 4 and all(len(row) == 4 for row in value):
                return _coerce_rotation([row[:3] for row in value[:3]], degrees)
            if len(value) == 3 and all(len(row) == 3 for row in value):
                matrix = tuple(
                    tuple(float(row[column]) for column in range(3))
                    for row in value
                )
                return _matrix_to_quat(matrix)
        except (TypeError, ValueError):
            return None
    return None


def head_rotation_from_result(face_result: dict) -> tuple | None:
    """Reads an optional head rotation from a ``sam3d-cli --face`` entry.

    The engine currently reports only blendshapes, so a result without a head
    rotation simply returns None.  The accepted spellings cover the likely
    additions - a quaternion, Euler angles, or a transformation matrix - so
    the applier starts using the value as soon as the engine emits one.
    """
    if not isinstance(face_result, dict):
        return None

    for key in (
        "head_rotation", "headRotation", "head_rot", "head_quat",
        "head_quaternion", "head_orientation",
    ):
        if key in face_result:
            return _coerce_rotation(
                face_result[key], degrees="deg" in key.lower()
            )

    for key in (
        "head_pose", "head_transform", "head_matrix",
        "facial_transformation_matrix", "facial_transformation_matrixes",
        "transformation_matrix",
    ):
        if key in face_result:
            return _coerce_rotation(face_result[key])

    return None
