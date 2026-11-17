#!/usr/bin/env python3
"""Dump the exact rest data of MPFB2's two Mixamo rigs.

The script creates a human through MPFB2 and adds both built-in Mixamo rigs
without opening or rendering any image.  It writes the bone names, parent
hierarchy, armature-space head/tail coordinates, roll and inheritance flags
to JSON.

Usage:
    blender --background --python tools/dump_mpfb_mixamo_rigs.py -- \
        [output.json]
"""

from __future__ import annotations

import json
import pathlib
import sys

import addon_utils
import bpy

MODULE = "bl_ext.blender_org.mpfb"
REPO = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO / "addon" / "tests" / "assets" / "mpfb2_mixamo_rigs.json"


def _dump_armature(armature: bpy.types.Object) -> dict:
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    rolls = {bone.name: float(bone.roll) for bone in armature.data.edit_bones}
    bpy.ops.object.mode_set(mode="OBJECT")

    bones = []
    for bone in armature.data.bones:
        bones.append(
            {
                "name": bone.name,
                "parent": bone.parent.name if bone.parent else "",
                "head_local": list(bone.head_local),
                "tail_local": list(bone.tail_local),
                "roll": rolls[bone.name],
                "use_connect": bone.use_connect,
                "use_inherit_rotation": bone.use_inherit_rotation,
            }
        )

    return {
        "armature_name": armature.name,
        "bone_count": len(bones),
        "bones": bones,
    }


def main() -> int:
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    output = pathlib.Path(args[0]) if args else DEFAULT_OUTPUT

    addon_utils.enable(MODULE, default_set=False, persistent=False)
    from bl_ext.blender_org.mpfb.services import HumanService

    result = {
        "_comment": (
            "Exact rest data captured headlessly from MPFB2 Mixamo and Mixamo "
            "(unity extensions) armatures: names, parents, armature-space "
            "heads/tails, roll and inheritance flags."
        )
    }

    for rig_name in ("mixamo", "mixamo_unity"):
        # Start each rig in an empty scene.
        bpy.ops.wm.read_factory_settings(use_empty=True)
        basemesh = HumanService.create_human(
            mask_helpers=False,
            detailed_helpers=False,
            extra_vertex_groups=False,
            feet_on_ground=True,
            scale=0.1,
        )
        armature = HumanService.add_builtin_rig(
            basemesh,
            rig_name,
            import_weights=False,
        )
        if armature is None:
            raise RuntimeError(f"MPFB2 did not create the {rig_name} rig")
        bpy.context.view_layer.update()
        result[rig_name] = _dump_armature(armature)
        print(f"{rig_name}: {result[rig_name]['bone_count']} bones")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
