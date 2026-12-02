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

    # MHR is mirrored against the MakeHuman frame: (x, y, z) -> (x, z, -y).
    place(4, (0.0, 0.0, 0.0))
    place(8, (0.0, -2.0, 0.0))       # +Z in the MakeHuman frame
    place(78, (1.0, 0.0, 0.0))
    place(88, (1.0, 0.0, 3.0))       # +Y in the MakeHuman frame

    directions = rigs.source_directions(joints)
    check(
        directions.get("foot.L") == (0.0, 0.0, 1.0),
        f"the foot direction is wrong: {directions.get('foot.L')}",
    )
    check(
        directions.get("toe2-1.L") == directions.get("foot.L"),
        "the toe has to share the foot's MHR chord",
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

    The function is the decision behind the ``flatten_to_floor`` toggle: it
    returns None for an airborne limb, so the caller keeps the predicted
    pitch unchanged, and it returns a horizontal direction for a planted
    one without touching its heading.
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
# chain.  A MakeHuman finger bone spans one joint of that chain to the next.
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
    of the chain; the rest chord of the MakeHuman hand is not that direction,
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
        # MHR is mirrored against the MakeHuman frame: (x, y, z) -> (x, z, -y).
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


def test_makehuman_identity() -> None:
    bones = list(rigs.MAKEHUMAN_BONES)
    mapping = rigs.resolve("makehuman", bones, bones, "")
    check(len(mapping) == len(bones), "makehuman preset must map every bone")
    check(mapping["upperarm01.L"] == "upperarm01.L", "identity mapping broken")


def test_makehuman_forefoot_mapping() -> None:
    """The retargeter's single toe bone drives the whole forefoot.

    The pose document only carries ``toe2-1.L``/``toe2-1.R``.  On a rig that
    has the individual toe bones the other four would stay at rest while
    this one bends, so it is mapped onto every proximal toe bone and the
    forefoot moves as a unit - the way Rigify's ``toe_fk`` control and
    Mixamo's ``ToeBase`` move theirs.
    """
    toes = [f"toe{number}-1.{side}" for side in ("L", "R") for number in range(1, 6)]
    target = list(rigs.MAKEHUMAN_BONES) + [
        name for name in toes if name not in rigs.MAKEHUMAN_BONES
    ]

    mapping = rigs.resolve("makehuman", rigs.MAKEHUMAN_BONES, target, "")
    check(
        mapping.get("toe2-1.L") == [f"toe{number}-1.L" for number in range(1, 6)],
        "makehuman left forefoot mapping broken",
    )
    check(
        mapping.get("toe2-1.R") == [f"toe{number}-1.R" for number in range(1, 6)],
        "makehuman right forefoot mapping broken",
    )
    check(len(mapping) == len(rigs.MAKEHUMAN_BONES), "the forefoot must not add bones")

    # Auto mode widens the mapping the same way.
    auto = rigs.resolve("auto", rigs.MAKEHUMAN_BONES, target, "")
    check(
        auto.get("toe2-1.L") == [f"toe{number}-1.L" for number in range(1, 6)],
        "auto forefoot mapping broken",
    )

    # A rig without individual toe bones keeps the plain name, and the
    # Rigify preset keeps driving its single forefoot control.
    plain = rigs.resolve("makehuman", rigs.MAKEHUMAN_BONES, list(rigs.MAKEHUMAN_BONES), "")
    check(plain.get("toe2-1.L") == "toe2-1.L", "the toe mapping must stay a plain name")
    rigify = rigs.resolve(
        "rigify", rigs.MAKEHUMAN_BONES, ["foot.L", "toe_fk.L", "toe1-1.L"], ""
    )
    check(rigify.get("toe2-1.L") == "toe_fk.L", "rigify toe mapping broken")


def test_rigify_preset() -> None:
    """The Rigify preset has to drive the controls, not the deform bones.

    A generated Rigify rig puts its deform bones behind constraints, so the
    controls in front of them have to be moved instead.  The FK control of a
    limb spans a whole segment, so both MakeHuman bones of that segment go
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
    mapping = rigs.resolve("rigify", rigs.MAKEHUMAN_BONES, target, "")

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
    mapping = rigs.resolve("rigify", rigs.MAKEHUMAN_BONES, target, "")
    check(not mapping, "the Rigify preset must not map onto mechanism bones")


def test_mixamo_preset() -> None:
    """Mixamo's one-bone limbs stand for MakeHuman's two-bone segments."""
    target = list(rigs.MIXAMO_CORE_BONES)
    mapping = rigs.resolve("mixamo", rigs.MAKEHUMAN_BONES, target, "")

    check(len(rigs.MIXAMO_CORE_BONES) == 52, "expected 52 core Mixamo bones")
    check(set(mapping.values()) == set(target), "mixamo mapping misses core bones")

    check(mapping.get("upperarm01.L") == "mixamorig:LeftArm", "mixamo arm mapping broken")
    check(mapping.get("upperarm02.L") == "mixamorig:LeftArm", "mixamo arm mapping broken")
    check(mapping.get("lowerarm01.L") == "mixamorig:LeftForeArm", "mixamo forearm mapping broken")
    check(mapping.get("lowerarm02.R") == "mixamorig:RightForeArm", "mixamo forearm mapping broken")
    check(mapping.get("upperleg01.L") == "mixamorig:LeftUpLeg", "mixamo thigh mapping broken")
    check(mapping.get("upperleg02.L") == "mixamorig:LeftUpLeg", "mixamo thigh mapping broken")
    check(mapping.get("lowerleg01.L") == "mixamorig:LeftLeg", "mixamo shin mapping broken")
    check(mapping.get("lowerleg02.R") == "mixamorig:RightLeg", "mixamo shin mapping broken")
    check(mapping.get("wrist.L") == "mixamorig:LeftHand", "mixamo hand mapping broken")
    check(mapping.get("foot.L") == "mixamorig:LeftFoot", "mixamo foot mapping broken")
    check(mapping.get("toe2-1.L") == "mixamorig:LeftToeBase", "mixamo toe mapping broken")

    for side, mixamo_side in (("L", "Left"), ("R", "Right")):
        for finger, mixamo_finger in (
            (1, "Thumb"),
            (2, "Index"),
            (3, "Middle"),
            (4, "Ring"),
            (5, "Pinky"),
        ):
            for segment in (1, 2, 3):
                source = f"finger{finger}-{segment}.{side}"
                target_name = f"mixamorig:{mixamo_side}Hand{mixamo_finger}{segment}"
                check(
                    mapping.get(source) == target_name,
                    f"mixamo finger mapping broken for {source}",
                )


def test_mixamo_unity_extras() -> None:
    """MPFB2's Unity extension bones have no MakeHuman counterpart."""
    extras = [
        "mixamorig:Root",
        "mixamorig:LeftBreast",
        "mixamorig:RightBreast",
        "mixamorig:Jaw",
        "mixamorig:LeftEye",
        "mixamorig:RightEye",
        "mixamorig:LeftButtock",
        "mixamorig:RightButtock",
    ]
    target = list(rigs.MIXAMO_CORE_BONES) + extras
    mapping = rigs.resolve("mixamo", rigs.MAKEHUMAN_BONES, target, "")

    check(set(mapping.values()) == set(rigs.MIXAMO_CORE_BONES), "Unity extras must stay unmapped")
    check("mixamorig:Root" not in mapping.values(), "Unity root must stay unmapped")


def test_mixamo_auto_detection() -> None:
    """The Mixamo namespace selects the Mixamo mapping in auto mode."""
    target = list(rigs.MIXAMO_CORE_BONES)
    check(rigs.detect_preset(target) == "mixamo", "mixamorig: bones were not detected")
    check(rigs.detect_preset(["Head", "Hips"]) is None, "non-Mixamo rig was detected as Mixamo")
    check(
        rigs.effective_preset("auto", target) == "mixamo",
        "auto mode did not select the Mixamo preset",
    )
    check(
        rigs.resolve("auto", rigs.MAKEHUMAN_BONES, target, "")
        == rigs.resolve("mixamo", rigs.MAKEHUMAN_BONES, target, ""),
        "auto mode did not use the Mixamo mapping",
    )
    check(
        any(item[0] == "mixamo" for item in rigs.PRESET_ITEMS),
        "the Mixamo preset is missing from the UI",
    )


def test_mixamo_source_rig_data() -> None:
    """Mixamo adds chord prediction on top of the shared source data."""
    shared = rigs.source_rig_data()["positions"]
    mixamo = rigs.mixamo_source_rig_data()

    check("toe2-1.L" in shared, "the shared source data must carry the toe positions")
    check("toe2-1.R" in shared, "the shared source data must carry the toe positions")
    check(
        mixamo["positions"]["toe2-1.L"] == shared["toe2-1.L"],
        "Mixamo must use the shared toe positions",
    )
    check(
        mixamo["positions"]["toe2-1.R"] == shared["toe2-1.R"],
        "Mixamo must use the shared toe positions",
    )
    check(mixamo.get("predicted_chord") is True, "Mixamo must predict the chord")


def test_source_rig_data() -> None:
    """The reference MakeHuman rig has to be complete enough to place bones.

    The deltas of the retargeter are relative to the rest orientation of
    the MakeHuman bones, so the reference rig is what puts a Rigify bone in
    the same world orientation as the MakeHuman bone.
    """
    data = rigs.source_rig_data()
    orientations = data.get("orientations") or {}
    positions = data.get("positions") or {}

    check(len(orientations) > 60, f"expected the MakeHuman rest orientations, got {len(orientations)}")
    check(len(positions) > 60, f"expected the MakeHuman bone positions, got {len(positions)}")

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


def test_auto_preset() -> None:
    target = ["UpperArm_L", "lowerarm.L", "Hand.L", "Head", "thigh.L"]
    mapping = rigs.resolve("auto", rigs.MAKEHUMAN_BONES, target, "")
    check(mapping.get("upperarm01.L") == "UpperArm_L", "auto arm mapping broken")
    check(mapping.get("lowerarm01.L") == "lowerarm.L", "auto forearm mapping broken")
    check(mapping.get("wrist.L") == "Hand.L", "auto wrist mapping broken")
    check(mapping.get("head") == "Head", "auto head mapping broken")
    check(mapping.get("upperleg01.L") == "thigh.L", "auto thigh mapping broken")


def test_custom_preset() -> None:
    text = '{"spine01": "torso", "head": "skull"}'
    mapping = rigs.resolve("custom", rigs.MAKEHUMAN_BONES, ["torso", "skull"], text)
    check(mapping == {"spine01": "torso", "head": "skull"}, "custom mapping broken")


def test_custom_preset_rejects_garbage() -> None:
    try:
        rigs.resolve("custom", rigs.MAKEHUMAN_BONES, [], "not json")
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
    """The body inference must write the MakeHuman pose document.

    ``sam3d-cli --out`` only contains the raw SAM 3D tensors; the retargeted
    bone rotations live in ``--makehuman-out``.  The pose applier needs the
    second one, so the bridge has to ask for both.
    """
    import tempfile

    runner = cli.Sam3dCli(executable="/bin/true", repo_root=tempfile.gettempdir())
    seen: dict = {}

    def fake_run(args):
        seen["args"] = list(args)
        out = args[args.index("--out") + 1]
        pose = args[args.index("--makehuman-out") + 1]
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

    check("--makehuman-out" in seen["args"], "infer() must ask for the retargeted pose")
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

    check("--makehuman-out" not in seen["args"], "infer() must not force a pose document")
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
    check("--detect" in args and "/models/detectors.json" in args, "the detector must be forwarded")
    check("--det-score" in args and "--max-people" in args, "detector tuning must be forwarded")

    plain = handle.startup_args(_worker_settings())
    check("--no-verify" not in plain, "verify_hashes=True must not add --no-verify")
    check("--detect" not in plain, "no detector flag without a detector manifest")
    check("--hands" not in plain and "--face" not in plain, "no hands/face by default")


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
                check(handle.cold_load_ms > 0, "cold_load_ms is missing")
                check(handle.idle_seconds() is not None, "a loaded worker must report idle time")
                check(_starts(log_path) == 1, "exactly one worker must have started")
            finally:
                handle.stop()

        check(handle.status() == "Unloaded", "the worker must be unloaded after stop")
        check(handle.idle_seconds() is None, "a stopped worker has no idle time")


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
