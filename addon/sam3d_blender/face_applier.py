"""Applies the 52 ARKit blendshape scores to Blender shape keys.

``sam3d-cli --face`` returns the standard ARKit coefficient set.  Most rigs
name their shape keys differently, so the applier matches the keys by name
first and then through a table of common aliases.
"""

from __future__ import annotations

import json
import re

# The 52 coefficients in the order MediaPipe emits them.
BLENDSHAPE_NAMES = (
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp",
    "browOuterUpLeft", "browOuterUpRight", "cheekPuff", "cheekSquintLeft",
    "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft",
    "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft",
    "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft",
    "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft",
    "jawOpen", "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight",
    "mouthFrownLeft", "mouthFrownRight", "mouthFunnel", "mouthLeft",
    "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft",
    "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower",
    "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft",
    "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight",
)

# Alternative spellings for the ARKit names, already normalized.
_ALIASES = {
    "jawOpen": ("mouthopen", "openjaw", "openmouth", "jawdrop"),
    "jawForward": ("jawpush",),
    "mouthClose": ("lipsclose", "closemouth"),
    "mouthFunnel": ("funnel",),
    "mouthPucker": ("pucker", "kiss"),
    "mouthSmileLeft": ("smileleft", "smile_l", "cornerupleft"),
    "mouthSmileRight": ("smileright", "smile_r", "cornerupright"),
    "mouthFrownLeft": ("frownleft", "cornerdownleft"),
    "mouthFrownRight": ("frownright", "cornerdownright"),
    "mouthDimpleLeft": ("dimpleleft",),
    "mouthDimpleRight": ("dimpleright",),
    "mouthPressLeft": ("pressleft",),
    "mouthPressRight": ("pressright",),
    "mouthRollLower": ("lowerliproll", "rolllowerlip"),
    "mouthRollUpper": ("upperliproll", "rollupperlip"),
    "mouthShrugLower": ("lowerlipshrug", "shruglowerlip"),
    "mouthShrugUpper": ("upperlipshrug", "shrugupperlip"),
    "mouthLowerDownLeft": ("lowerdownleft", "lowerlipdownleft"),
    "mouthLowerDownRight": ("lowerdownright", "lowerlipdownright"),
    "mouthUpperUpLeft": ("upperupleft", "upperlipupleft"),
    "mouthUpperUpRight": ("upperupright", "upperlipupright"),
    "mouthStretchLeft": ("stretchleft",),
    "mouthStretchRight": ("stretchright",),
    "browDownLeft": ("browdown_l", "innerbrowdownleft"),
    "browDownRight": ("browdown_r", "innerbrowdownright"),
    "browInnerUp": ("innerbrowup", "browraiseinner"),
    "browOuterUpLeft": ("outerbrowupleft", "browraiseleft"),
    "browOuterUpRight": ("outerbrowupright", "browraiseright"),
    "eyeBlinkLeft": ("blinkleft", "eyelidcloseleft"),
    "eyeBlinkRight": ("blinkright", "eyelidcloseright"),
    "eyeSquintLeft": ("squintleft", "cheeksquintleft"),
    "eyeSquintRight": ("squintright", "cheeksquintright"),
    "eyeWideLeft": ("wideleft", "eyewidenleft"),
    "eyeWideRight": ("wideright", "eyewidenright"),
    "eyeLookInLeft": ("lookinleft",),
    "eyeLookInRight": ("lookinright",),
    "eyeLookOutLeft": ("lookoutleft",),
    "eyeLookOutRight": ("lookoutright",),
    "eyeLookUpLeft": ("lookupleft",),
    "eyeLookUpRight": ("lookupright",),
    "eyeLookDownLeft": ("lookdownleft",),
    "eyeLookDownRight": ("lookdownright",),
    "cheekPuff": ("puff", "cheeksinflate"),
    "cheekSquintLeft": ("cheeksquint_l",),
    "cheekSquintRight": ("cheeksquint_r",),
    "noseSneerLeft": ("snearleft",),
    "noseSneerRight": ("snearright",),
}

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def normalize(name: str) -> str:
    """Lower-cases a name and drops every non alphanumeric character."""
    return _NON_ALNUM.sub("", name.strip().lower())


def _alias_table() -> dict:
    """Maps the normalized ARKit name onto the normalized target names."""
    table: dict[str, set] = {}
    for name in BLENDSHAPE_NAMES:
        key = normalize(name)
        candidates = table.setdefault(key, set())
        candidates.add(key)
        for alias in _ALIASES.get(name, ()):  # pragma: no branch
            candidates.add(normalize(alias))
            candidates.update(_side_variants(normalize(alias)))
    return table


def _side_variants(name: str) -> set:
    """Adds the ".l"/".r" spellings of a name.

    ``"smileleft"`` also matches a shape key called ``"Smile.L"``.
    """
    variants = set()
    for suffix, replacement in (("left", "l"), ("right", "r")):
        if name.endswith(suffix):
            variants.add(name[: -len(suffix)] + replacement)
    return variants


def load_custom_mapping(text: str) -> dict:
    """Parses a user supplied ``{"ARKitName": "ShapeKeyName"}`` mapping."""
    if not text or not text.strip():
        return {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Custom face map is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Custom face map must be a JSON object")
    return {str(key): str(value) for key, value in data.items()}


def build_key_lookup(mesh, custom_mapping: dict = "") -> dict:
    """Maps the ARKit names onto the shape key blocks of `mesh`."""
    shape_keys = getattr(getattr(mesh, "data", None), "shape_keys", None)
    if shape_keys is None:
        return {}

    blocks = {block.name: block for block in shape_keys.key_blocks}

    lookup: dict[str, object] = {}
    used = set()

    # 1. explicit user mapping
    for source, target in load_custom_mapping(custom_mapping).items():
        block = blocks.get(target)
        if block is not None:
            lookup[source] = block
            used.add(block.name)

    # 2. exact and alias name matching
    alias_table = _alias_table()
    by_normalized: dict[str, list] = {}
    for name, block in blocks.items():
        by_normalized.setdefault(normalize(name), []).append(block)

    for arkit in BLENDSHAPE_NAMES:
        if arkit in lookup:
            continue
        for alias in alias_table.get(normalize(arkit), ()):  # pragma: no branch
            for block in by_normalized.get(alias, ()):  # pragma: no branch
                if block.name not in used:
                    lookup[arkit] = block
                    used.add(block.name)
                    break
            if arkit in lookup:
                break

    return lookup


def find_mesh(armature, explicit=None):
    """Returns the mesh that carries the face shape keys."""
    if explicit is not None:
        return explicit
    if armature is None:
        return None
    parent = armature.parent
    if parent is not None and getattr(parent, "type", "") == "MESH":
        return parent
    for child in getattr(armature, "children", ()):  # pragma: no branch
        if getattr(child, "type", "") == "MESH":
            return child
    return None


_DRIVEN_KEYS_PROPERTY = "sam3d_driven_shape_keys"


def _previously_driven(mesh) -> list:
    try:
        value = mesh.get(_DRIVEN_KEYS_PROPERTY, [])
    except (AttributeError, TypeError):  # pragma: no cover - not a bpy object
        return []
    try:
        return [str(item) for item in value]
    except TypeError:  # pragma: no cover
        return []


def apply_blendshapes(mesh, scores: dict, custom_mapping: str = "", keyframe: bool = False,
                      frame: int = 0) -> dict:
    """Applies the blendshape scores to the shape keys of `mesh`.

    The shape keys that a previous run drove are reset first, so a
    coefficient that disappears from the result does not leave a stale value
    behind.

    Returns a report with the number of matched and unmatched coefficients.
    """
    lookup = build_key_lookup(mesh, custom_mapping)
    if not lookup:
        return {"matched": 0, "unmatched": list(BLENDSHAPE_NAMES), "keys": {}}

    shape_keys = getattr(getattr(mesh, "data", None), "shape_keys", None)
    blocks = {block.name: block for block in shape_keys.key_blocks} if shape_keys else {}

    for name in _previously_driven(mesh):
        block = blocks.get(name)
        if block is not None:
            block.value = 0.0

    matched = 0
    unmatched = []
    applied = {}

    for name in BLENDSHAPE_NAMES:
        block = lookup.get(name)
        if block is None:
            unmatched.append(name)
            continue

        value = float(scores.get(name, 0.0))
        value = max(0.0, min(1.0, value))
        block.value = value
        applied[name] = block.name
        matched += 1

        if keyframe:
            block.keyframe_insert("value", frame=frame)

    try:
        mesh[_DRIVEN_KEYS_PROPERTY] = sorted(set(applied.values()))
    except (AttributeError, TypeError):  # pragma: no cover - not a bpy object
        pass

    return {"matched": matched, "unmatched": unmatched, "keys": applied}


def scores_from_result(face_result: dict) -> dict:
    """Extracts ``{name: score}`` from a ``sam3d-cli --face`` JSON entry."""
    if not face_result:
        return {}
    scores = face_result.get("blendshapes")
    if isinstance(scores, dict):
        return {str(k): float(v) for k, v in scores.items()}
    names = face_result.get("blendshape_names")
    values = face_result.get("blendshape_scores")
    if names and values:
        return {str(n): float(v) for n, v in zip(names, values)}
    return {}
