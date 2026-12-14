#!/usr/bin/env python3
"""Unit tests for the parts of the Blender extension that do not need bpy.

Run with:  pixi run python addon/tests/test_extension_logic.py
"""
from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import os
import pathlib
import sys
import tempfile
import threading
import time

ADDON = pathlib.Path(__file__).resolve().parents[1] / "sam3d_blender"
REPO = pathlib.Path(__file__).resolve().parents[2]
FAKE_WORKER = pathlib.Path(__file__).resolve().parent / "fake_worker.py"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ADDON / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


rigs = _load("rigs")
face_applier = _load("face_applier")
cli = _load("cli")
estimation = _load("estimation")
image_formats = _load("image_formats")

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


def test_image_filter_matches_the_engine() -> None:
    """The native formats must match the engine exactly.

    The engine builds stb_image with STBI_ONLY_JPEG/PNG/BMP/TGA/PNM; the
    native list of the extension is the contract with that build, so the two
    must stay in sync.  The browser offers more - the formats Blender can
    read and the extension converts - but never less.
    """
    engine = (REPO / "engine/src/inference/image_io.cpp").read_text(encoding="utf-8")
    native_glob = image_formats.NATIVE_IMAGE_FILTER_GLOB

    for define, extensions in (
        ("STBI_ONLY_JPEG", ("jpg", "jpeg")),
        ("STBI_ONLY_PNG", ("png",)),
        ("STBI_ONLY_BMP", ("bmp",)),
        ("STBI_ONLY_TGA", ("tga",)),
        ("STBI_ONLY_PNM", ("ppm", "pgm", "pnm")),
    ):
        check(f"#define {define}" in engine, f"the engine no longer defines {define}")
        for extension in extensions:
            check(
                f"*.{extension}" in native_glob,
                f"the native filter misses *.{extension}",
            )
            check(
                f"*.{extension.upper()}" in native_glob,
                f"the native filter misses *.{extension.upper()}",
            )

    for extension in ("tif", "tiff", "webp", "gif", "exr", "hdr", "psd"):
        check(
            f"*.{extension}" not in native_glob,
            f"the native filter offers the unsupported *.{extension}",
        )

    check(
        native_glob.count(";") + 1 == len(image_formats.NATIVE_IMAGE_EXTENSIONS) * 2,
        "the native filter must hold every extension in lower and upper case",
    )


def test_image_filter_covers_the_convertible_formats() -> None:
    """The browser offers the native formats and the convertible ones.

    Everything Blender reads but the engine cannot decode is converted to
    a PNG before the inference, so those files may be picked as well.
    """
    glob = image_formats.IMAGE_FILTER_GLOB

    check(
        tuple(image_formats.CONVERTIBLE_IMAGE_EXTENSIONS) == ("webp", "tif", "tiff", "exr", "hdr"),
        "the convertible formats must be webp, tif, tiff, exr and hdr",
    )
    check(
        tuple(image_formats.SUPPORTED_IMAGE_EXTENSIONS)
        == tuple(image_formats.NATIVE_IMAGE_EXTENSIONS)
        + tuple(image_formats.CONVERTIBLE_IMAGE_EXTENSIONS),
        "the supported formats must be the native plus the convertible ones",
    )
    check(
        not set(image_formats.NATIVE_IMAGE_EXTENSIONS)
        & set(image_formats.CONVERTIBLE_IMAGE_EXTENSIONS),
        "a format cannot be native and convertible at the same time",
    )

    for extension in image_formats.SUPPORTED_IMAGE_EXTENSIONS:
        check(
            f"*.{extension}" in glob,
            f"the file filter misses *.{extension}",
        )
        check(
            f"*.{extension.upper()}" in glob,
            f"the file filter misses *.{extension.upper()}",
        )

    for extension in ("gif", "psd", "dds", "svg"):
        check(
            f"*.{extension}" not in glob,
            f"the file filter offers the unsupported *.{extension}",
        )

    check(
        glob.count(";") + 1 == len(image_formats.SUPPORTED_IMAGE_EXTENSIONS) * 2,
        "the file filter must hold every extension in lower and upper case",
    )

    # The helpers decide what the engine gets to see.
    check(image_formats.is_native("a/b.PNG"), "a PNG is native")
    check(image_formats.is_native("a/b.jpg"), "a JPEG is native")
    check(not image_formats.is_native("a/b.webp"), "a WebP is not native")
    check(image_formats.is_convertible("a/b.WEBP"), "a WebP is convertible")
    check(image_formats.is_convertible("a/b.tif"), "a TIFF is convertible")
    check(image_formats.is_convertible("a/b.tiff"), "a TIFF is convertible")
    check(image_formats.is_convertible("a/b.exr"), "an EXR is convertible")
    check(image_formats.is_convertible("a/b.hdr"), "an HDR is convertible")
    check(not image_formats.is_convertible("a/b.png"), "a PNG is not convertible")
    check(not image_formats.is_convertible("a/b.gif"), "a GIF is not convertible")


def test_estimation_cache() -> None:
    """The estimation cache keeps the payload and hands out the person."""
    estimation.clear()
    check(estimation.get() is None, "a fresh cache must be empty")

    payload = {
        "output": {"active_provider": "cpu", "face": [{"jawOpen": 0.5}]},
        "pose": {"people": [{"bone_parents": {}}]},
    }
    cache = estimation.store(payload, "/tmp/reference.png")
    check(estimation.get() is cache, "the cache does not return the stored estimation")
    check(cache.image_path == "/tmp/reference.png", "the cache forgot the image path")
    check(cache.output.get("active_provider") == "cpu", "the raw output is missing")
    check(cache.person() == {"bone_parents": {}}, "the cache does not return the person")
    check(bool(cache.faces), "the cache does not return the face results")

    estimation.clear()
    check(estimation.get() is None, "clear() did not empty the cache")


def test_source_directions() -> None:
    """The exact segment directions come from the MHR joint coordinates."""
    joints = [0.0] * (127 * 3)

    def place(joint: int, values) -> None:
        joints[joint * 3:joint * 3 + 3] = values

    # MHR is mirrored against the source frame: (x, y, z) -> (x, z, -y).
    place(4, (0.0, 0.0, 0.0))
    place(8, (0.0, -2.0, 0.0))       # +Z in the source frame
    place(78, (1.0, 0.0, 0.0))
    place(88, (1.0, 0.0, 3.0))       # +Y in the source frame

    directions = rigs.source_directions(joints)
    check(
        directions.get("foot.L") == (0.0, 0.0, 1.0),
        f"the foot direction is wrong: {directions.get('foot.L')}",
    )
    check(
        "toe2-1.L" not in directions,
        "the toe has no MHR joint pair of its own; it must follow the ball rotation",
    )
    check(
        directions.get("wrist.L") == (0.0, 1.0, 0.0),
        f"the wrist direction is wrong: {directions.get('wrist.L')}",
    )

    nested = [joints[index * 3:index * 3 + 3] for index in range(127)]
    check(
        rigs.source_directions(nested) == directions,
        "the nested pred_joint_coords shape is not accepted",
    )
    check(rigs.source_directions([]) == {}, "empty joint data must yield no directions")
    check(
        "foot.L" not in rigs.source_directions([0.0] * 12),
        "a missing joint must not produce a direction",
    )


def test_floor_level_direction() -> None:
    """Only a planted limb gets a level forward direction.

    The function is the decision behind the ``flatten_hands_to_floor`` and
    ``flatten_feet_to_floor`` toggles: it returns None for an airborne limb,
    so the caller keeps the predicted pitch unchanged.  A planted limb is
    leveled to horizontal by default, or to the pitch of a rest vector, which
    is how a foot keeps the sole flat without tilting up at the ankle.
    """
    floor = -0.87
    forward = (0.6, -0.8, -0.5)

    # Airborne, above the threshold: no flattening.
    for height in (floor + 0.19, floor + 0.50):
        check(
            rigs.floor_level_direction(
                forward, height, floor, rigs.FOOT_FLOOR_THRESHOLD
            ) is None,
            f"an airborne joint at {height} was treated as planted",
        )

    # Planted, within the threshold: z is zero and the heading is kept.
    level = rigs.floor_level_direction(
        forward, floor + 0.05, floor, rigs.FOOT_FLOOR_THRESHOLD
    )
    check(level is not None, "a planted joint got no level direction")
    if level is not None:
        check(abs(level[2]) < 1.0e-12, f"the level direction still pitches: {level}")
        check(
            abs(level[0] * forward[1] - level[1] * forward[0]) < 1.0e-9,
            f"the level direction changed the heading: {level}",
        )
        check(
            abs(math.hypot(level[0], level[1]) - 1.0) < 1.0e-9,
            f"the level direction is not unit length: {level}",
        )

    # A rest vector keeps the pitch of the rest pose, which is the flat sole
    # of a foot, while the heading still comes from the posed bone.
    rest = (0.0, 1.0, -0.6)
    pitched = rigs.floor_level_direction(
        forward, floor + 0.05, floor, rigs.FOOT_FLOOR_THRESHOLD, rest
    )
    check(pitched is not None, "a planted foot got no rest-pitch direction")
    if pitched is not None:
        expected = math.atan2(rest[2], math.hypot(rest[0], rest[1]))
        got = math.atan2(pitched[2], math.hypot(pitched[0], pitched[1]))
        check(
            abs(got - expected) < 1.0e-9,
            f"the rest pitch was not kept: {got} != {expected}",
        )
        check(
            abs(pitched[0] * forward[1] - pitched[1] * forward[0]) < 1.0e-9,
            f"the rest-pitch direction changed the heading: {pitched}",
        )

    # The threshold is inclusive; one millimetre above it is airborne.
    check(
        rigs.floor_level_direction(
            forward, floor + rigs.FOOT_FLOOR_THRESHOLD, floor,
            rigs.FOOT_FLOOR_THRESHOLD,
        ) is not None,
        "the threshold itself must still count as planted",
    )
    check(
        rigs.floor_level_direction(
            forward, floor + rigs.FOOT_FLOOR_THRESHOLD + 0.001, floor,
            rigs.FOOT_FLOOR_THRESHOLD,
        ) is None,
        "a joint above the threshold must stay airborne",
    )

    # A joint already below the floor is left alone; leveling it could push
    # its far end even further down.
    check(
        rigs.floor_level_direction(
            forward, floor - 0.01, floor, rigs.FOOT_FLOOR_THRESHOLD
        ) is None,
        "a joint below the floor must not be leveled",
    )

    # A vertical bone has no heading to preserve.
    check(
        rigs.floor_level_direction(
            (0.0, 0.0, -1.0), floor + 0.05, floor, rigs.FOOT_FLOOR_THRESHOLD
        ) is None,
        "a vertical bone got an arbitrary heading",
    )

    # The hand threshold is tighter than the foot threshold.
    check(
        rigs.floor_level_direction(
            forward, floor + 0.15, floor, rigs.HAND_FLOOR_THRESHOLD
        ) is None,
        "a wrist above the hand threshold was treated as planted",
    )


def test_flatten_contact() -> None:
    """The hand and foot toggles select their own contacts, independently.

    The floor pass always looks at every hand and foot to find the plane the
    pose rests on, but it only levels the kind whose toggle is on.  A toe or
    finger is never a contact of its own: it follows the limb it hangs off.
    """
    for flatten_hands in (False, True):
        for flatten_feet in (False, True):
            expected = {
                "wrist.L": flatten_hands,
                "wrist.R": flatten_hands,
                "foot.L": flatten_feet,
                "foot.R": flatten_feet,
            }
            for source, selected in expected.items():
                check(
                    rigs.flatten_contact(
                        source, flatten_hands, flatten_feet
                    ) is selected,
                    f"flatten_contact({source!r}, hands={flatten_hands}, "
                    f"feet={flatten_feet}) was wrong",
                )
            for source in ("toe2-1.L", "finger2-1.L", "root", "pelvis"):
                check(
                    not rigs.flatten_contact(
                        source, flatten_hands, flatten_feet
                    ),
                    f"the toggle pass treated {source} as a contact",
                )


def test_palm_normal() -> None:
    """The palm normal is the cross of the hand axis and the knuckle line.

    The thumb sticks out of the palm, so its direction picks the palm side
    over the back of the hand; flipping the thumb flips the normal.
    """
    forward = (0.0, 0.0, -1.0)          # hand points down
    index = (0.0, -0.1, 0.0)
    pinky = (0.0, 0.1, 0.0)             # knuckle line along +Y
    thumb_palm = (0.1, 0.0, -0.1)       # thumb on the +X side
    normal = rigs.palm_normal(forward, index, pinky, thumb_palm)
    check(normal is not None, "a palm plane got no normal")
    if normal is not None:
        check(
            all(abs(a - b) < 1.0e-9 for a, b in zip(normal, (1.0, 0.0, 0.0))),
            f"the palm normal is wrong: {normal}",
        )
    flipped = rigs.palm_normal(forward, index, pinky, (-0.1, 0.0, -0.1))
    check(
        flipped is not None and flipped[0] < 0.0,
        f"the thumb must pick the palm side: {flipped}",
    )
    check(
        rigs.palm_normal((0.0, 0.0, -1.0), index, index) is None,
        "a degenerate knuckle line must have no normal",
    )


def test_rest_floor() -> None:
    """The ground plane is the lowest point of the rest skeleton."""
    class _Point:
        def __init__(self, z: float) -> None:
            self.z = z

    class _Bone:
        def __init__(self, head: float, tail: float) -> None:
            self.head_local = _Point(head)
            self.tail_local = _Point(tail)

    check(
        abs(rigs.rest_floor([])) < 1.0e-12,
        "an empty rig has no usable floor",
    )
    check(
        abs(rigs.rest_floor([_Bone(0.8, 0.6), _Bone(0.4, -0.25)]) + 0.25)
        < 1.0e-9,
        "the floor is not the lowest rest bone point",
    )


# The MHR joints of every finger phalanx, head then tail.  They come from
# ``default_rig_retargeter.cpp`` and ``body_model.lbs``: the third joint of
# the green keypoint overlay is the metacarpophalangeal joint, the first is
# the distal interphalangeal joint and the tip is the next joint of the
# chain.  A source finger bone spans one joint of that chain to the next.
_FINGER_CHAINS = {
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


def test_finger_directions() -> None:
    """Every finger phalanx follows its own MHR joint chain.

    A finger bone has to point from the joint it starts at to the next joint
    of the chain; the rest chord of the source hand is not that direction,
    which is what makes an extended hand curl inwards.
    """
    joints = [0.0] * (127 * 3)

    def mhr_point(index: int):
        # A curved, non-linear layout so that a wrong joint pair produces a
        # different direction instead of the same axis.
        return (
            index * 0.17,
            math.sin(index * 0.7) * 0.3,
            math.cos(index * 1.1) * 0.2,
        )

    for index in sorted({joint for pair in _FINGER_CHAINS.values() for joint in pair}):
        x, y, z = mhr_point(index)
        joints[index * 3:index * 3 + 3] = (x, y, z)

    directions = rigs.source_directions(joints)

    def expected(head: int, tail: int):
        start = mhr_point(head)
        end = mhr_point(tail)
        # MHR is mirrored against the source frame: (x, y, z) -> (x, z, -y).
        vector = (end[0] - start[0], end[2] - start[2], start[1] - end[1])
        length = math.sqrt(sum(value * value for value in vector))
        return tuple(value / length for value in vector)

    finger_count = sum(1 for name in directions if name.startswith("finger"))
    check(
        finger_count == len(_FINGER_CHAINS),
        f"the finger joints produced {finger_count} directions",
    )
    for name, (head, tail) in _FINGER_CHAINS.items():
        wanted = expected(head, tail)
        got = directions.get(name)
        check(got is not None, f"the direction of {name} is missing")
        if got is None:
            continue
        check(
            all(abs(a - b) < 1.0e-9 for a, b in zip(got, wanted)),
            f"the direction of {name} is {got}, expected {wanted}",
        )


def test_estimation_joint_coords() -> None:
    """The cache hands out the joints that belong to the cached person."""
    estimation.clear()
    joints = [[float(index)] * 3 for index in range(127)]
    other = [[float(index) + 0.5] * 3 for index in range(127)]
    payload = {
        "output": {"pred_joint_coords": [joints, other]},
        "pose": {"people": [{"bone_parents": {}, "person_index": 1}]},
    }
    cache = estimation.store(payload, "")

    person = cache.person()
    check(
        person.get("source_joint_coords") == other,
        "the person is not linked to its own joint coordinates",
    )
    check(
        "source_joint_coords" not in payload["pose"]["people"][0],
        "the cached pose document must not be mutated",
    )
    check(
        cache.person() == person,
        "reading the person twice must give the same data",
    )
    estimation.clear()


def test_rigify_preset() -> None:
    """The Rigify preset has to drive the controls, not the deform bones.

    A generated Rigify rig puts its deform bones behind constraints, so the
    controls in front of them have to be moved instead.  The FK control of a
    limb spans a whole segment, so both source bones of that segment go
    to the same control.
    """
    target = [
        "root", "torso", "hips",
        "tweak_spine", "tweak_spine.001", "tweak_spine.002",
        "tweak_spine.003", "tweak_spine.004",
        "spine_fk", "spine_fk.001", "spine_fk.002", "spine_fk.003",
        "spine_fk.004",
        "neck", "head",
        "shoulder.L", "shoulder.R",
        "upper_arm_fk.L", "upper_arm_fk.R",
        "forearm_fk.L", "forearm_fk.R",
        "hand_fk.L", "hand_fk.R",
        "thigh_fk.L", "thigh_fk.R",
        "shin_fk.L", "shin_fk.R",
        "foot_fk.L", "foot_fk.R",
        "toe_fk.L", "toe_fk.R",
        "thumb.01.L", "thumb.02.L", "thumb.03.L",
        "f_index.01.L", "f_index.02.L", "f_index.03.L",
        "f_pinky.01.L", "f_pinky.02.L", "f_pinky.03.L",
    ]
    mapping = rigs.resolve("rigify", rigs.SOURCE_BONES, target, "")

    check(mapping.get("upperarm01.L") == "upper_arm_fk.L", "rigify arm mapping broken")
    check(mapping.get("upperarm02.L") == "upper_arm_fk.L", "rigify arm mapping broken")
    check(mapping.get("lowerarm01.L") == "forearm_fk.L", "rigify forearm mapping broken")
    check(mapping.get("wrist.L") == "hand_fk.L", "rigify wrist mapping broken")
    check(mapping.get("upperleg01.L") == "thigh_fk.L", "rigify thigh mapping broken")
    check(mapping.get("lowerleg01.L") == "shin_fk.L", "rigify shin mapping broken")
    check(mapping.get("foot.L") == "foot_fk.L", "rigify foot mapping broken")
    check(mapping.get("toe2-1.L") == "toe_fk.L", "rigify toe mapping broken")
    check(mapping.get("finger1-1.L") == "thumb.01.L", "rigify thumb mapping broken")
    check(mapping.get("finger2-2.L") == "f_index.02.L", "rigify index mapping broken")
    check(mapping.get("finger5-1.L") == "f_pinky.01.L", "rigify pinky mapping broken")

    # The spine is matched by position, and it has two layers: the tweak
    # controls twist the bones, the fk controls give the spine its shape.
    check(mapping.get("spine05") == ["tweak_spine", "spine_fk"], "rigify spine mapping broken")
    check(mapping.get("spine04") == ["tweak_spine.001", "spine_fk.001"], "rigify spine mapping broken")
    check(mapping.get("spine01") == ["tweak_spine.004", "spine_fk.004"], "rigify spine mapping broken")

    check(mapping.get("neck03") == "neck", "rigify neck mapping broken")
    check(mapping.get("head") == "head", "rigify head mapping broken")
    check(mapping.get("pelvis.L") == "hips", "rigify pelvis mapping broken")


def test_rigify_preset_does_not_drive_deform_bones() -> None:
    """The deform bones of a Rigify rig must never be driven directly."""
    target = [
        "DEF-upper_arm.L", "DEF-forearm.L", "DEF-thigh.L",
        "ORG-upper_arm.L", "MCH-upper_arm_tweak.L",
    ]
    mapping = rigs.resolve("rigify", rigs.SOURCE_BONES, target, "")
    check(not mapping, "the Rigify preset must not map onto mechanism bones")


def test_rigify_maps_every_source_but_the_metacarpals() -> None:
    """The Rigify preset covers every source bone except the metacarpals.

    A generated Rigify hand has one rigid palm control in front of the whole
    metacarpal chain and no per-metacarpal control, so the four metacarpals of
    each hand have nothing to drive.  The retargeter gives all of them the
    wrist rotation anyway, so the hand control already carries that motion.
    """
    targets = []
    for candidates in rigs._RIGIFY_TORSO.values():
        targets.extend(candidates)
    targets += ["torso", "root", "hips", "neck", "head"]
    for family in ("spine", "tweak_spine", "spine_fk"):
        targets.append(family)
        targets += [f"{family}.{index:03d}" for index in range(1, 5)]
    for _segment, (_stems, candidates) in rigs._RIGIFY_SEGMENTS.items():
        for side in ("L", "R"):
            targets.extend(f"{name}.{side}" for name in candidates)
    for _stem, candidates in rigs._RIGIFY_FINGERS.items():
        for side in ("L", "R"):
            targets.extend(f"{name}.{side}" for name in candidates)

    mapping = rigs.resolve("rigify", rigs.SOURCE_BONES, targets, "")
    metacarpals = {
        f"metacarpal{index}.{side}"
        for index in (1, 2, 3, 4)
        for side in ("L", "R")
    }
    unmapped = {name for name in rigs.SOURCE_BONES if name not in mapping}
    check(
        unmapped == metacarpals,
        f"only the metacarpals have no Rigify control, got {sorted(unmapped)}",
    )


def test_source_rig_data() -> None:
    """The reference source rig has to be complete enough to place bones.

    The deltas of the retargeter are relative to the rest orientation of
    the source bones, so the reference rig is what puts a Rigify bone in
    the same world orientation as the source bone.
    """
    data = rigs.source_rig_data()
    orientations = data.get("orientations") or {}
    positions = data.get("positions") or {}

    check(len(orientations) > 60, f"expected the source rest orientations, got {len(orientations)}")
    check(len(positions) > 60, f"expected the source bone positions, got {len(positions)}")
    check(
        data.get("predicted_chord") is True,
        "the source rig must follow the predicted chord of a posed chain",
    )

    for bone in ("upperarm01.L", "lowerarm02.R", "spine05", "finger1-1.L"):
        check(bone in orientations, f"missing rest orientation for {bone}")
        check(bone in positions, f"missing bone position for {bone}")

    # The forefoot direction comes from the rig with toes, because the
    # reference rig itself is the no_toes variant.
    for bone in ("toe2-1.L", "toe2-1.R"):
        check(bone in positions, f"missing toe position for {bone}")
        check(bone not in orientations, f"unexpected rest orientation for {bone}")

    # The root and the pelvis point in directions that are a convention of
    # the rig and not an anatomical direction, so they are left out.
    check("root" not in orientations, "the root must keep the rest orientation of the target rig")
    check("pelvis.L" not in orientations, "the pelvis must keep the rest orientation of the target rig")


def test_grounded_contacts() -> None:
    """The floor of a pose is its own lowest contact, not the rest floor.

    A wheel pose or a side plank rests on a mat while the pelvis stays near
    its standing height, so the contact is around 0.4-0.55 m rather than 0.
    """
    heights = {
        "foot_fk.L": 0.48, "foot_fk.R": 0.44,
        "hand_fk.L": 0.46, "hand_fk.R": 1.90,
    }
    thresholds = {
        "foot_fk.L": rigs.FOOT_FLOOR_THRESHOLD,
        "foot_fk.R": rigs.FOOT_FLOOR_THRESHOLD,
        "hand_fk.L": rigs.HAND_FLOOR_THRESHOLD,
        "hand_fk.R": rigs.HAND_FLOOR_THRESHOLD,
    }
    floor, grounded = rigs.grounded_contacts(heights, thresholds)
    check(abs(floor - 0.44) < 1.0e-9, f"the pose floor is wrong: {floor}")
    check(
        grounded == {"foot_fk.L", "foot_fk.R", "hand_fk.L"},
        f"the raised hand must stay airborne: {sorted(grounded)}",
    )

    check(
        rigs.grounded_contacts({}, {}) == (None, set()),
        "an empty pose must have no floor",
    )


def test_preset_surface() -> None:
    """Only Rigify and the custom map are offered, and Rigify is the default."""
    values = [item[0] for item in rigs.PRESET_ITEMS]
    check(values == ["rigify", "custom"], f"unexpected rig presets: {values}")

    unknown = rigs.resolve("does-not-exist", rigs.SOURCE_BONES, ["Head"], "")
    check(unknown == {}, "an unknown preset must resolve to nothing")


def test_suggest_bone_map() -> None:
    """The template favours the preset, then falls back to name matching."""
    target = ["upper_arm_fk.L", "forearm_fk.L", "head"]
    template = rigs.suggest_bone_map(target, "rigify")
    check(template.get("upperarm01.L") == "upper_arm_fk.L", "rigify suggestion broken")
    check(template.get("head") == "head", "the template must keep the preset suggestion")

    custom = rigs.suggest_bone_map(["UpperArm_L", "Head"], "custom")
    check(custom.get("upperarm01.L") == "UpperArm_L", "name suggestion broken")
    check(custom.get("head") == "Head", "name suggestion broken")

    # Every source bone stays visible in the template.
    check(set(template) == set(rigs.SOURCE_BONES), "the template must list every source bone")


def test_custom_preset() -> None:
    text = '{"spine01": "torso", "head": "skull"}'
    mapping = rigs.resolve("custom", rigs.SOURCE_BONES, ["torso", "skull"], text)
    check(mapping == {"spine01": "torso", "head": "skull"}, "custom mapping broken")


def test_custom_preset_rejects_garbage() -> None:
    try:
        rigs.resolve("custom", rigs.SOURCE_BONES, [], "not json")
    except ValueError:
        return
    failures.append("custom mapping must reject invalid JSON")


def test_blendshape_aliases() -> None:
    table = face_applier._alias_table()
    for name in face_applier.BLENDSHAPE_NAMES:
        key = face_applier.normalize(name)
        check(key in table, f"missing alias entry for {name}")
    check(face_applier.normalize("jawOpen") in table, "jawOpen alias missing")
    check(face_applier.normalize("mouthSmileLeft") in table, "mouthSmileLeft alias missing")
    check(len(face_applier.BLENDSHAPE_NAMES) == 52, "expected 52 blendshape names")
    check(face_applier.BLENDSHAPE_NAMES[0] == "_neutral", "_neutral must be first")
    check(face_applier.BLENDSHAPE_NAMES[25] == "jawOpen", "jawOpen must be index 25")


def test_scores_from_result() -> None:
    scores = face_applier.scores_from_result(
        {"blendshapes": {"jawOpen": 0.5, "mouthSmileLeft": 0.25}}
    )
    check(scores.get("jawOpen") == 0.5, "blendshape scores not extracted")
    check(scores.get("mouthSmileLeft") == 0.25, "blendshape scores not extracted")

    scores = face_applier.scores_from_result(
        {"blendshape_names": ["jawOpen"], "blendshape_scores": [0.75]}
    )
    check(scores.get("jawOpen") == 0.75, "positional blendshape scores not extracted")


def test_infer_asks_for_the_retargeted_pose() -> None:
    """The body inference must write the default-rig pose document.

    ``sam3d-cli --out`` only contains the raw SAM 3D tensors; the retargeted
    bone rotations live in ``--pose-out``.  The pose applier needs the
    second one, so the bridge has to ask for both.
    """
    import tempfile

    runner = cli.Sam3dCli(executable="/bin/true", repo_root=tempfile.gettempdir())
    seen: dict = {}

    def fake_run(args):
        seen["args"] = list(args)
        out = args[args.index("--out") + 1]
        pose = args[args.index("--pose-out") + 1]
        with open(out, "w", encoding="utf-8") as handle:
            json.dump({"active_provider": "CUDA"}, handle)
        with open(pose, "w", encoding="utf-8") as handle:
            json.dump({"bone_world_rotations": {"root": [1.0, 0.0, 0.0, 0.0]}}, handle)
        return cli.Sam3dResult(0, "", "")

    runner.run = fake_run

    with tempfile.TemporaryDirectory() as work:
        result = runner.infer(
            image="image.png",
            output_path=work + "/output.json",
            pose_path=work + "/pose.json",
            bundle=work + "/bundle",
            manifest=work + "/manifest.json",
        )

    check("--pose-out" in seen["args"], "infer() must ask for the retargeted pose")
    check(
        result["output"].get("active_provider") == "CUDA",
        "infer() must return the raw inference document",
    )
    check(
        "root" in result["pose"].get("bone_world_rotations", {}),
        "infer() must return the retargeted pose document",
    )


def test_infer_without_pose_path_still_runs() -> None:
    """The face-only path must not require a pose document."""
    import tempfile

    runner = cli.Sam3dCli(executable="/bin/true", repo_root=tempfile.gettempdir())
    seen: dict = {}

    def fake_run(args):
        seen["args"] = list(args)
        out = args[args.index("--out") + 1]
        with open(out, "w", encoding="utf-8") as handle:
            json.dump({"faces": []}, handle)
        return cli.Sam3dResult(0, "", "")

    runner.run = fake_run

    with tempfile.TemporaryDirectory() as work:
        result = runner.infer(
            image="image.png",
            output_path=work + "/output.json",
            bundle=work + "/bundle",
            manifest=work + "/manifest.json",
        )

    check("--pose-out" not in seen["args"], "infer() must not force a pose document")
    check(result["pose"] == {}, "infer() must return an empty pose without a pose path")


# -- persistent worker ------------------------------------------------------


def _worker_settings(**overrides) -> cli.WorkerSettings:
    base = dict(
        executable="/nonexistent/sam3d-cli",
        repo_root=tempfile.gettempdir(),
        provider="cpu",
        verify_hashes=True,
        extra_args="",
        timeout=5,
        hands=False,
        face=False,
        bundle="/models/weights",
        manifest="/models/manifest.json",
        detector_manifest="",
        face_models="/models/face",
        det_score=0.35,
        det_nms=0.45,
        max_people=16,
    )
    base.update(overrides)
    return cli.WorkerSettings(**base)


def _fake_command(args) -> list:
    return [sys.executable, str(FAKE_WORKER), *args]


@contextlib.contextmanager
def _fake_worker_env(mode: str, *, marker: str = "", log: str = ""):
    keys = {
        "FAKE_WORKER_MODE": mode,
        "FAKE_WORKER_MARKER": marker,
        "FAKE_WORKER_LOG": log,
    }
    previous = {key: os.environ.get(key) for key in keys}
    os.environ.update(keys)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _starts(log_path: str) -> int:
    if not os.path.isfile(log_path):
        return 0
    with open(log_path, encoding="utf-8") as handle:
        return len(handle.read().splitlines())


def test_worker_startup_args() -> None:
    """The worker must be started with the settings the panels expose."""
    handle = cli.WorkerHandle(command_builder=_fake_command)

    args = handle.startup_args(
        _worker_settings(
            provider="cuda",
            verify_hashes=False,
            hands=True,
            face=True,
            detector_manifest="/models/detectors.json",
        )
    )
    check(args[0] == "--worker", "the worker must start with --worker")
    check("--provider" in args and "cuda" in args, "the provider must be forwarded")
    check("--no-verify" in args, "verify_hashes=False must map to --no-verify")
    check("--hands" in args, "the hands flag must be forwarded")
    check("--face" in args and "/models/face" in args, "the face models must be forwarded")
    check("--landmarks" in args, "the face landmarks must always be requested")
    check("--detect" in args and "/models/detectors.json" in args, "the detector must be forwarded")
    check("--det-score" in args and "--max-people" in args, "detector tuning must be forwarded")

    plain = handle.startup_args(_worker_settings())
    check("--no-verify" not in plain, "verify_hashes=True must not add --no-verify")
    check("--detect" not in plain, "no detector flag without a detector manifest")
    check("--hands" not in plain and "--face" not in plain, "no hands/face by default")
    check(
        "--face-models" in plain and "/models/face" in plain,
        "the worker needs the face models to serve a face request lazily",
    )


def test_pose_worker_never_requests_face() -> None:
    """The body pose workflow must stay independent from face estimation.

    The Face panel runs its own pipeline.  A scene left over from an older
    version may still carry a ``face`` flag, but the pose worker must not
    turn it into a face request.
    """
    from types import SimpleNamespace

    prefs = SimpleNamespace(
        repo_root=str(REPO),
        executable="cpu",
        provider="cpu",
        verify_hashes=False,
        timeout=10,
        extra_args="",
    )
    scene = SimpleNamespace(
        hands=True,
        face=True,
        mask_offscreen=False,
        det_score=0.35,
        det_nms=0.45,
        max_people=16,
    )
    settings = cli.worker_settings(prefs, scene_settings=scene)
    check(settings.hands, "the hands flag must still come from the pose options")
    check(not settings.face, "the pose worker must never request face data")


def test_worker_preload() -> None:
    """The Engine panel's Load button must actually load the body model."""
    with tempfile.TemporaryDirectory() as work:
        log_path = os.path.join(work, "starts.log")
        handle = cli.WorkerHandle(command_builder=_fake_command)
        with _fake_worker_env("normal", log=log_path):
            try:
                cold_ms = handle.load(_worker_settings(timeout=10))
                check(cold_ms > 0, "load() must report the model load time")
                check(handle.cold_load_ms == cold_ms, "cold_load_ms must be updated")
                check(handle.status() == "Loaded", "the worker must be loaded")
                check(handle.body_loaded, "load() must default to the body model")
                check(not handle.face_loaded, "load() must not report the face loaded")
                check(_starts(log_path) == 1, "load() must start exactly one worker")
            finally:
                handle.stop()


def test_worker_model_status() -> None:
    """The per-model flags track preload and unload targets."""
    with tempfile.TemporaryDirectory() as work:
        log_path = os.path.join(work, "starts.log")
        handle = cli.WorkerHandle(command_builder=_fake_command)
        with _fake_worker_env("normal", log=log_path):
            try:
                check(
                    not handle.body_loaded and not handle.face_loaded,
                    "a fresh handle has nothing resident",
                )
                handle.load(_worker_settings(timeout=10), target="both")
                check(
                    handle.body_loaded and handle.face_loaded,
                    "load(both) must report both models resident",
                )

                handle.unload("face")
                check(
                    handle.body_loaded and not handle.face_loaded,
                    "unload(face) must free only the face model",
                )

                handle.unload("body")
                check(
                    not handle.body_loaded and not handle.face_loaded,
                    "unload(body) must free the body model",
                )

                handle.load(_worker_settings(timeout=10), target="face")
                check(
                    not handle.body_loaded and handle.face_loaded,
                    "load(face) must load only the face model",
                )

                handle.unload("all")
                check(
                    not handle.body_loaded and not handle.face_loaded,
                    "unload(all) must free both models",
                )
                check(
                    _starts(log_path) == 1,
                    "the worker must stay alive across load/unload",
                )
            finally:
                handle.stop()

        check(
            not handle.body_loaded and not handle.face_loaded,
            "stopping the worker must clear the resident flags",
        )


def test_worker_preload_fallbacks_for_old_binaries() -> None:
    """A worker without the preload op already loaded its models at startup."""
    with tempfile.TemporaryDirectory() as work:
        log_path = os.path.join(work, "starts.log")
        handle = cli.WorkerHandle(command_builder=_fake_command)
        with _fake_worker_env("no_preload", log=log_path):
            try:
                cold_ms = handle.load(_worker_settings(timeout=10))
                check(cold_ms > 0, "an old binary must still report a load time")
                check(handle.status() == "Loaded", "the worker must stay loaded")
                check(_starts(log_path) == 1, "the fallback must not restart the worker")
            finally:
                handle.stop()


def test_worker_infer_roundtrip() -> None:
    """Start -> infer -> stop against the protocol fake."""
    with tempfile.TemporaryDirectory() as work:
        log_path = os.path.join(work, "starts.log")
        handle = cli.WorkerHandle(command_builder=_fake_command)
        with _fake_worker_env("normal", log=log_path):
            try:
                check(handle.status() == "Unloaded", "a fresh handle must be unloaded")
                response = handle.infer(_worker_settings(timeout=10), image="portrait.jpg")

                check(handle.status() == "Loaded", "the worker must be loaded after infer")
                check(response.get("result", {}).get("batch_size") == 1, "bad result payload")
                check(bool(response.get("pose")), "the pose document is missing")
                check(response.get("timing_ms", {}).get("total", 0) > 0, "timing_ms is missing")
                check(handle.body_loaded, "infer must report the body resident")
                check(not handle.face_loaded, "infer must not report the face resident")
                check(handle.cold_load_ms > 0, "cold_load_ms is missing")
                check(handle.idle_seconds() is not None, "a loaded worker must report idle time")
                check(_starts(log_path) == 1, "exactly one worker must have started")
            finally:
                handle.stop()

        check(handle.status() == "Unloaded", "the worker must be unloaded after stop")
        check(handle.idle_seconds() is None, "a stopped worker has no idle time")


def test_worker_serializes_concurrent_requests() -> None:
    """Two threads on one worker must not swap each other's responses.

    The ``pipeline`` fake answers the first request last, so a client that
    let two requests be in flight at once would read the answers out of
    order and either match the wrong id or restart the worker.
    """
    with tempfile.TemporaryDirectory() as work:
        log_path = os.path.join(work, "starts.log")
        handle = cli.WorkerHandle(command_builder=_fake_command)
        results: dict = {}
        errors: list = []
        with _fake_worker_env("pipeline", log=log_path):
            try:
                def request(label):
                    try:
                        results[label] = handle.infer(
                            _worker_settings(timeout=10), image="a.png"
                        )
                    except Exception as exc:  # noqa: BLE001 - reported below
                        errors.append((label, str(exc)))

                first = threading.Thread(target=request, args=("first",))
                first.start()
                # Let the first request reach the worker before the second
                # one starts, so the two really do overlap.
                deadline = time.monotonic() + 10.0
                while _starts(log_path) == 0 and time.monotonic() < deadline:
                    time.sleep(0.02)
                time.sleep(0.2)

                second = threading.Thread(target=request, args=("second",))
                second.start()
                first.join(timeout=15)
                second.join(timeout=15)
            finally:
                handle.stop()

        check(not errors, f"a concurrent request failed: {errors}")
        check(not first.is_alive() and not second.is_alive(), "a request thread hung")
        check(
            (results.get("first") or {}).get("result", {}).get("batch_size") == 1,
            f"the first response was swapped: {results.get('first')}",
        )
        check(
            (results.get("second") or {}).get("result", {}).get("batch_size") == 2,
            f"the second response was swapped: {results.get('second')}",
        )
        check(
            _starts(log_path) == 1,
            "concurrent requests must reuse one worker, not restart it",
        )


def test_worker_restarts_when_settings_change() -> None:
    """Changing a startup setting must restart the worker with it."""
    with tempfile.TemporaryDirectory() as work:
        log_path = os.path.join(work, "starts.log")
        handle = cli.WorkerHandle(command_builder=_fake_command)
        with _fake_worker_env("normal", log=log_path):
            try:
                handle.infer(_worker_settings(provider="cpu"), image="a.png")
                handle.infer(_worker_settings(provider="cuda"), image="a.png")
            finally:
                handle.stop()
        check(_starts(log_path) == 2, "a settings change must restart the worker")


def test_worker_retries_after_a_crash() -> None:
    """A worker that dies mid-request is restarted and the request retried."""
    with tempfile.TemporaryDirectory() as work:
        marker = os.path.join(work, "marker")
        log_path = os.path.join(work, "starts.log")
        handle = cli.WorkerHandle(command_builder=_fake_command)
        with _fake_worker_env("die_once", marker=marker, log=log_path):
            try:
                response = handle.infer(_worker_settings(timeout=5), image="a.png")
                check(response.get("ok") is True, "the retry must succeed")
                check(_starts(log_path) == 2, "the crashed worker must restart exactly once")
            finally:
                handle.stop()


def test_worker_retries_after_a_hang() -> None:
    """A worker that stops answering is killed, restarted and retried."""
    with tempfile.TemporaryDirectory() as work:
        marker = os.path.join(work, "marker")
        log_path = os.path.join(work, "starts.log")
        handle = cli.WorkerHandle(command_builder=_fake_command)
        with _fake_worker_env("hang_once", marker=marker, log=log_path):
            try:
                response = handle.infer(_worker_settings(timeout=2), image="a.png")
                check(response.get("ok") is True, "the retry after a hang must succeed")
                check(_starts(log_path) == 2, "the hung worker must restart exactly once")
            finally:
                handle.stop()


def test_worker_reports_unsupported_binary() -> None:
    """A binary built without --worker must fall back to the one-shot CLI."""
    handle = cli.WorkerHandle(command_builder=_fake_command)
    with _fake_worker_env("unsupported"):
        try:
            raised = None
            try:
                handle.infer(_worker_settings(timeout=5), image="a.png")
            except cli.WorkerUnsupported as exc:
                raised = exc
            check(raised is not None, "an old binary must raise WorkerUnsupported")
            check(handle.status() == "Unloaded", "no worker process may stay behind")
        finally:
            handle.stop()


def test_worker_cancel_stops_the_request() -> None:
    """A cancelled request must end at once and not restart the worker."""
    with tempfile.TemporaryDirectory() as work:
        marker = os.path.join(work, "marker")
        log_path = os.path.join(work, "starts.log")
        handle = cli.WorkerHandle(command_builder=_fake_command)
        with _fake_worker_env("hang_once", marker=marker, log=log_path):
            try:
                # The generation is captured before the request starts, the
                # way the operator does it.
                generation = handle.generation()
                handle.cancel()

                raised = None
                try:
                    handle.infer(
                        _worker_settings(timeout=10),
                        image="a.png",
                        generation=generation,
                    )
                except cli.WorkerCancelled as exc:
                    raised = exc
                check(raised is not None, "a cancelled request must raise WorkerCancelled")
                check(
                    _starts(log_path) == 0,
                    "a cancelled request must not start a worker",
                )
            finally:
                handle.stop()


def test_worker_cancel_ends_a_running_request() -> None:
    """Cancelling a hanging request must kill the worker at once."""
    with tempfile.TemporaryDirectory() as work:
        marker = os.path.join(work, "marker")
        log_path = os.path.join(work, "starts.log")
        handle = cli.WorkerHandle(command_builder=_fake_command)
        with _fake_worker_env("hang_once", marker=marker, log=log_path):
            try:
                generation = handle.generation()
                outcome: dict = {}

                def request():
                    try:
                        handle.infer(
                            _worker_settings(timeout=30),
                            image="a.png",
                            generation=generation,
                        )
                    except cli.WorkerCancelled:
                        outcome["cancelled"] = True
                    except Exception as exc:  # noqa: BLE001
                        outcome["error"] = str(exc)

                thread = threading.Thread(target=request)
                thread.start()
                # Wait until the worker hangs inside the request.
                deadline = time.monotonic() + 10.0
                while _starts(log_path) == 0 and time.monotonic() < deadline:
                    time.sleep(0.05)
                time.sleep(0.2)

                handle.cancel()
                thread.join(timeout=10)
                check(not thread.is_alive(), "the cancelled request must end")
                check(outcome.get("cancelled"), f"the request did not end: {outcome}")
                check(handle.status() == "Unloaded", "the cancelled worker must be gone")
            finally:
                handle.stop()


def test_worker_infer_normalizes_the_response() -> None:
    """worker_infer() must return Sam3dCli.infer()'s shape plus timings."""
    from types import SimpleNamespace

    prefs = SimpleNamespace(
        repo_root=str(REPO),
        executable="cpu",
        timeout=10,
        extra_args="",
        provider="cpu",
        verify_hashes=False,
    )
    scene = SimpleNamespace(
        hands=False,
        face=False,
        mask_offscreen=False,
        det_score=0.35,
        det_nms=0.45,
        max_people=16,
    )
    handle = cli.WorkerHandle(command_builder=_fake_command)
    with _fake_worker_env("normal"):
        try:
            result = cli.worker_infer(
                prefs, scene_settings=scene, image="a.png", handle=handle
            )
            check("output" in result, "worker_infer must expose the output document")
            check(bool(result.get("pose")), "worker_infer must expose the pose document")
            check(result.get("timing", {}).get("total", 0) > 0, "worker_infer must expose timings")
        finally:
            handle.stop()


def test_worker_face_roundtrip() -> None:
    """Face inference must run on the resident worker, warm on the second call."""
    with tempfile.TemporaryDirectory() as work:
        log_path = os.path.join(work, "starts.log")
        handle = cli.WorkerHandle(command_builder=_fake_command)
        with _fake_worker_env("normal", log=log_path):
            try:
                first = handle.face(_worker_settings(timeout=10), image="portrait.jpg")
                second = handle.face(_worker_settings(timeout=10), image="portrait.jpg")

                faces = first.get("result", {}).get("faces") or []
                check(len(faces) == 1, "the face document must carry the detected face")
                check(faces[0].get("bbox") == [0.0, 0.0, 2.0, 2.0], "bad face bbox")
                check(
                    first.get("result", {}).get("image") == "portrait.jpg",
                    "the worker must report the image it read",
                )
                check(
                    second.get("result") == first.get("result"),
                    "a warm face call must return the same document",
                )
                check(
                    first.get("timing_ms", {}).get("total", 0) > 0,
                    "timing_ms is missing from the face response",
                )
                check(handle.face_loaded, "a face call must report the face resident")
                check(
                    _starts(log_path) == 1,
                    "the second face call must reuse the running worker",
                )
            finally:
                handle.stop()


def test_worker_face_reports_unsupported_op() -> None:
    """A binary that predates the face op must raise WorkerUnsupported."""
    handle = cli.WorkerHandle(command_builder=_fake_command)
    with _fake_worker_env("no_face"):
        try:
            raised = None
            try:
                handle.face(_worker_settings(timeout=5), image="a.png")
            except cli.WorkerUnsupported as exc:
                raised = exc
            check(raised is not None, "an unknown face op must raise WorkerUnsupported")
        finally:
            handle.stop()


def test_worker_face_normalizes_the_response() -> None:
    """worker_face() must return the one-shot face document itself."""
    from types import SimpleNamespace

    prefs = SimpleNamespace(
        repo_root=str(REPO),
        executable="cpu",
        timeout=10,
        extra_args="",
        provider="cpu",
        verify_hashes=False,
    )
    scene = SimpleNamespace(
        hands=False,
        face=False,
        mask_offscreen=False,
        det_score=0.35,
        det_nms=0.45,
        max_people=16,
    )
    handle = cli.WorkerHandle(command_builder=_fake_command)
    with _fake_worker_env("normal"):
        try:
            document = cli.worker_face(
                prefs,
                scene_settings=scene,
                image="a.png",
                handle=handle,
            )
            check("faces" in document, "worker_face must expose the face list")
            check(document.get("provider") == "CPU", "worker_face must expose the provider")
            check(document.get("image") == "a.png", "worker_face must expose the image path")
        finally:
            handle.stop()


def main() -> int:
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            function()

    if failures:
        for message in failures:
            print("FAIL:", message)
        print(f"{len(failures)} check(s) failed")
        return 1

    print("Extension logic tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
