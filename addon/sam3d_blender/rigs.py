"""Bone name presets and resolution for the pose applier.

``sam3d-cli`` retargets the SAM 3D Body estimate onto the MakeHuman / MPFB2
default rig and emits bone names such as ``upperarm01.L`` or ``spine04``.  A
different rig needs a translation table, which this module provides:

``makehuman``
    The identity mapping.  A MakeHuman or MPFB2 default armature already uses
    these names.
``rigify``
    The FK deform bones of a Rigify human metarig.
``auto``
    Name based matching that ignores case and the ``.``/``-``/``_``
    separators, plus a small alias table for the common naming styles.
``custom``
    A JSON mapping supplied by the user, ``{"source": "target", ...}``.
"""

from __future__ import annotations

import json
import re
from typing import Iterable, Mapping

# The bones emitted by the MakeHuman retargeter.
MAKEHUMAN_BONES = (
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

# Rigify FK deform bones.
_RIGIFY = {
    "root": "root",
    "spine01": "spine", "spine02": "spine.001", "spine03": "spine.002",
    "spine04": "spine.003", "spine05": "spine.004",
    "neck01": "neck", "neck02": "neck.001", "neck03": "neck.002",
    "head": "head",
    "clavicle.L": "clavicle.L", "clavicle.R": "clavicle.R",
    "shoulder01.L": "shoulder.L", "shoulder01.R": "shoulder.R",
    "upperarm01.L": "upper_arm.L", "upperarm02.L": "upper_arm.L",
    "upperarm01.R": "upper_arm.R", "upperarm02.R": "upper_arm.R",
    "lowerarm01.L": "forearm.L", "lowerarm02.L": "forearm.L",
    "lowerarm01.R": "forearm.R", "lowerarm02.R": "forearm.R",
    "wrist.L": "hand.L", "wrist.R": "hand.R",
    "upperleg01.L": "thigh.L", "upperleg02.L": "thigh.L",
    "upperleg01.R": "thigh.R", "upperleg02.R": "thigh.R",
    "lowerleg01.L": "shin.L", "lowerleg02.L": "shin.L",
    "lowerleg01.R": "shin.R", "lowerleg02.R": "shin.R",
    "foot.L": "foot.L", "foot.R": "foot.R",
    "toe2-1.L": "toe.L", "toe2-1.R": "toe.R",
    "metacarpal1.L": "hand.L", "metacarpal2.L": "hand.L",
    "metacarpal3.L": "hand.L", "metacarpal4.L": "hand.L",
    "metacarpal1.R": "hand.R", "metacarpal2.R": "hand.R",
    "metacarpal3.R": "hand.R", "metacarpal4.R": "hand.R",
    "finger1-1.L": "thumb_01.L", "finger1-2.L": "thumb_02.L", "finger1-3.L": "thumb_03.L",
    "finger1-1.R": "thumb_01.R", "finger1-2.R": "thumb_02.R", "finger1-3.R": "thumb_03.R",
    "finger2-1.L": "index_01.L", "finger2-2.L": "index_02.L", "finger2-3.L": "index_03.L",
    "finger2-1.R": "index_01.R", "finger2-2.R": "index_02.R", "finger2-3.R": "index_03.R",
    "finger3-1.L": "middle_01.L", "finger3-2.L": "middle_02.L", "finger3-3.L": "middle_03.L",
    "finger3-1.R": "middle_01.R", "finger3-2.R": "middle_02.R", "finger3-3.R": "middle_03.R",
    "finger4-1.L": "ring_01.L", "finger4-2.L": "ring_02.L", "finger4-3.L": "ring_03.L",
    "finger4-1.R": "ring_01.R", "finger4-2.R": "ring_02.R", "finger4-3.R": "ring_03.R",
    "finger5-1.L": "pinky_01.L", "finger5-2.L": "pinky_02.L", "finger5-3.L": "pinky_03.L",
    "finger5-1.R": "pinky_01.R", "finger5-2.R": "pinky_02.R", "finger5-3.R": "pinky_03.R",
}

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
    """Parses a user supplied JSON bone mapping."""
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


def resolve(
    preset: str,
    source_bones: Iterable[str],
    target_bones: Iterable[str],
    custom_text: str = "",
) -> dict:
    """Returns a mapping of source bone name -> target bone name.

    Bones that cannot be resolved are simply absent from the result.
    """
    source_bones = list(source_bones)
    target_bones = list(target_bones)

    if preset == "custom":
        mapping = load_custom_mapping(custom_text)
        return {source: mapping[source] for source in source_bones if source in mapping}

    if preset == "rigify":
        candidates = _RIGIFY
        mapping = {}
        for source in source_bones:
            target = candidates.get(source)
            if target and target in target_bones:
                mapping[source] = target
        return mapping

    if preset == "auto":
        return _auto_mapping(source_bones, target_bones)

    # "makehuman": the identity mapping.
    available = set(target_bones)
    return {source: source for source in source_bones if source in available}


PRESET_ITEMS = (
    ("makehuman", "MakeHuman / MPFB2", "The default MakeHuman rig, names match exactly"),
    ("rigify", "Rigify (FK)", "The FK deform bones of a Rigify human metarig"),
    ("auto", "Auto detect", "Match bone names ignoring case and separators"),
    ("custom", "Custom map", "A JSON object mapping source bone names to rig bones"),
)


def describe(mapping: Mapping[str, str]) -> str:
    return f"{len(mapping)} bone(s) mapped"
