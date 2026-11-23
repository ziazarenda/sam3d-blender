#!/usr/bin/env python3
"""Unit tests for the parts of the Blender extension that do not need bpy.

Run with:  pixi run python addon/tests/test_extension_logic.py
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

ADDON = pathlib.Path(__file__).resolve().parents[1] / "sam3d_blender"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ADDON / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


rigs = _load("rigs")
face_applier = _load("face_applier")
cli = _load("cli")

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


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
