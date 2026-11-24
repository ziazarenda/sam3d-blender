"""Scene level settings for the SAM 3D extension."""

from __future__ import annotations

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from . import rigs


def _armature_updated(self, context) -> None:
    """Selects the Mixamo preset when a Mixamo armature is assigned."""
    armature = self.armature
    if armature is None or armature.type != "ARMATURE":
        return

    detected = rigs.detect_preset(bone.name for bone in armature.pose.bones)
    if detected:
        self.rig_preset = detected
    elif self.rig_preset == "mixamo":
        # Do not leave a stale Mixamo mapping on a different rig.
        self.rig_preset = "makehuman"


class SAM3D_PG_settings(bpy.types.PropertyGroup):
    image_path: StringProperty(name="Reference image", subtype="FILE_PATH")
    armature: PointerProperty(
        name="Armature",
        type=bpy.types.Object,
        update=_armature_updated,
    )
    face_mesh: PointerProperty(name="Face mesh", type=bpy.types.Object)

    rig_preset: EnumProperty(
        name="Rig",
        description="How the MakeHuman bone names map onto the rig",
        items=rigs.PRESET_ITEMS,
        default="makehuman",
    )
    custom_bone_map: StringProperty(
        name="Bone map",
        description='JSON object mapping the pose bone names onto the rig, e.g. {"spine01": "spine"}',
        default="",
    )
    custom_face_map: StringProperty(
        name="Shape key map",
        description='JSON object mapping the ARKit blendshape names onto shape keys, e.g. {"jawOpen": "Jaw Open"}',
        default="",
    )

    use_manual_bbox: BoolProperty(name="Manual box", default=False)
    bbox: FloatVectorProperty(
        name="Box",
        size=4,
        default=(0.0, 0.0, 0.0, 0.0),
        description="Person bounding box in pixels: x1 y1 x2 y2",
    )
    det_score: FloatProperty(name="Detect score", default=0.35, min=0.0, max=1.0)
    det_nms: FloatProperty(name="Detect NMS", default=0.45, min=0.0, max=1.0)
    max_people: IntProperty(name="Max people", default=1, min=1, max=16)

    hands: BoolProperty(name="Hands", default=False)
    face: BoolProperty(name="Face", default=False)
    mask_offscreen: BoolProperty(name="Mask offscreen bones", default=False)
    apply_root_height: BoolProperty(name="Apply root height", default=False)
    insert_keyframe: BoolProperty(name="Keyframe at current frame", default=False)

    last_result: StringProperty(default="")
    last_command: StringProperty(default="")
    last_face_result: StringProperty(default="")
    last_timing: StringProperty(default="")
