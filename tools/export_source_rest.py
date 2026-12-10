#!/usr/bin/env python3
"""Export the rest orientations of the reference source rig.

The retargeter of ``sam3d-cli`` works in the source frame and emits, for
every bone, a *world frame delta*: the rotation that takes the neutral
orientation of the bone to the predicted one.  A delta only says how much a
bone turns; to place it in a rig whose rest pose is different from the
source one, the rest orientation of the source bone is needed as well::

    world_pose = delta * source_rest

This script writes those rest orientations to
``addon/sam3d_blender/data/source_rest.json``.  The reference rig is a
standard human rig that carries the source bone names; the script builds it
through the extension that provides it.

The script needs Blender and that extension::

    blender --background --factory-startup \
        --python tools/export_source_rest.py

Run it again whenever the source rest pose changes.
"""

from __future__ import annotations

import json
import pathlib
import sys

import addon_utils
import bpy

REPO = pathlib.Path(__file__).resolve().parents[1]
ADDON = REPO / "addon"
TARGET = ADDON / "sam3d_blender" / "data" / "source_rest.json"

sys.path.insert(0, str(ADDON))

from sam3d_blender import rigs  # noqa: E402


def main() -> int:
    addon_utils.enable("rigify", default_set=True, persistent=False)
    addon_utils.enable("bl_ext.blender_org.mpfb", default_set=True, persistent=False)

    bpy.ops.mpfb.create_human()
    bpy.ops.mpfb.add_standard_rig()

    armature = None
    for obj in bpy.data.objects:
        if obj.type == "ARMATURE" and "metarig" not in obj.name.lower():
            armature = obj
            break
    if armature is None:
        print("Could not find the reference standard rig")
        return 1

    bones = {}
    positions = {}
    for name in rigs.SOURCE_BONES:
        bone = armature.data.bones.get(name)
        if bone is None:
            continue
        # ``matrix_local`` is the armature space orientation of the bone: its
        # Y axis points from the head to the tail.
        quaternion = bone.matrix_local.to_3x3().to_quaternion()
        bones[name] = [round(float(value), 6) for value in quaternion]
        positions[name] = [
            [round(float(value), 6) for value in bone.head_local],
            [round(float(value), 6) for value in bone.tail_local],
        ]

    payload = {
        "description": (
            "Armature space rest orientations of the reference source rig, "
            "as w,x,y,z quaternions, and the head and "
            "tail of every bone."
        ),
        "rig": armature.name,
        "bones": bones,
        "positions": positions,
    }

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    missing = [name for name in rigs.SOURCE_BONES if name not in bones]
    print(f"Wrote {TARGET} ({len(bones)} bones)")
    if missing:
        print("The reference rig does not have: " + ", ".join(missing))
    return 0


if __name__ == "__main__":
    sys.exit(main())
