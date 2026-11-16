#!/usr/bin/env python3
"""Unit tests for the parts of the Blender extension that do not need bpy.

Run with:  pixi run python addon/tests/test_extension_logic.py
"""
from __future__ import annotations

import importlib.util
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

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


def test_makehuman_identity() -> None:
    bones = list(rigs.MAKEHUMAN_BONES)
    mapping = rigs.resolve("makehuman", bones, bones, "")
    check(len(mapping) == len(bones), "makehuman preset must map every bone")
    check(mapping["upperarm01.L"] == "upperarm01.L", "identity mapping broken")


def test_rigify_preset() -> None:
    target = [
        "root", "spine", "spine.001", "spine.002", "spine.003", "spine.004",
        "neck", "neck.001", "neck.002", "head",
        "clavicle.L", "shoulder.L", "upper_arm.L", "forearm.L", "hand.L",
        "thigh.L", "shin.L", "foot.L", "toe.L",
        "thumb_01.L", "thumb_02.L", "thumb_03.L",
        "pinky_01.L", "pinky_02.L", "pinky_03.L",
    ]
    mapping = rigs.resolve("rigify", rigs.MAKEHUMAN_BONES, target, "")
    check(mapping.get("upperarm01.L") == "upper_arm.L", "rigify arm mapping broken")
    check(mapping.get("lowerarm01.L") == "forearm.L", "rigify forearm mapping broken")
    check(mapping.get("finger1-1.L") == "thumb_01.L", "rigify thumb mapping broken")
    check(mapping.get("finger5-1.L") == "pinky_01.L", "rigify pinky mapping broken")
    check(mapping.get("spine04") == "spine.003", "rigify spine mapping broken")
    check(mapping.get("toe2-1.L") == "toe.L", "rigify toe mapping broken")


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
