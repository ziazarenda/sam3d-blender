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


# The JSON schema of the two maps.  The tooltips of the properties show it
# verbatim, so the artist knows what to type without opening the docs.
BONE_MAP_SCHEMA = """{
  "spine01": "spine",
  "upperarm01.L": ["upperarm01.L", "upperarm02.L"]
}"""

SHAPE_KEY_MAP_SCHEMA = """{
  "jawOpen": "Jaw Open",
  "mouthSmileLeft": ["mouthSmileLeft", "Smile.L"]
}"""


def _image_path_updated(self, context) -> None:
    """Refreshes the reference preview and drops the stale estimation."""
    from . import estimation, previews

    estimation.clear()
    previews.clear_estimation()
    previews.clear_face()
    previews.set_reference(bpy.path.abspath(self.image_path or ""))


def _show_overlay_updated(self, context) -> None:
    """Redraws the estimation preview with or without the skeleton."""
    from . import estimation, previews

    previews.set_estimation(estimation.get(), bool(self.show_overlay))


def _show_face_overlay_updated(self, context) -> None:
    """Redraws the face preview with or without the landmarks."""
    from . import estimation, previews

    previews.set_face(estimation.get_face(), bool(self.show_face_overlay))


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
    image_path: StringProperty(
        name="Reference image",
        subtype="FILE_PATH",
        update=_image_path_updated,
    )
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
        description=(
            "JSON object that maps the MakeHuman bone names of the source rig "
            "onto the bones of the target rig.\n\n"
            "The keys are the names of the source bones, the values the names "
            "of the target bones.  A value may be a list of names when "
            "several target bones follow the same source bone.\n\n"
            "Example:\n" + BONE_MAP_SCHEMA
        ),
        default="",
    )
    custom_face_map: StringProperty(
        name="Shape key map",
        description=(
            "JSON object that maps the 52 ARKit blendshape names onto the "
            "shape keys of the face mesh.\n\n"
            "The keys are the ARKit names, the values the shape key names.  "
            "A value may be a list of names when several shape keys follow "
            "the same blendshape.\n\n"
            "Example:\n" + SHAPE_KEY_MAP_SCHEMA
        ),
        default="",
    )

    custom_bone_map_path: StringProperty(
        name="Bone map file",
        default="",
    )
    custom_face_map_path: StringProperty(
        name="Shape key map file",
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
    flatten_to_floor: BoolProperty(
        name="Flatten to floor",
        description=(
            "Level hands and feet that are planted on the rest floor, "
            "keeping their heading; airborne limbs keep the predicted pitch"
        ),
        default=False,
    )
    insert_keyframe: BoolProperty(name="Keyframe at current frame", default=False)

    last_result: StringProperty(default="")
    last_face_result: StringProperty(default="")
    last_timing: StringProperty(default="")

    # The two-step workflow: Estimate Pose caches a result, Apply Pose puts
    # it on the armature.  The payload itself lives in the session (see
    # sam3d_blender.estimation); the scene only remembers the state.
    estimate_status: StringProperty(default="")
    estimate_source: StringProperty(default="")
    estimate_running: BoolProperty(default=False)

    show_overlay: BoolProperty(
        name="Show Overlay",
        description="Draw the 2D skeleton and the person box on the preview",
        default=True,
        update=_show_overlay_updated,
    )
    show_face_overlay: BoolProperty(
        name="Show Overlay",
        description="Draw the face box and the 2D face landmarks on the preview",
        default=True,
        update=_show_face_overlay_updated,
    )
    reference_preview_open: BoolProperty(
        name="Reference Preview",
        default=True,
    )
    estimation_preview_open: BoolProperty(
        name="Estimation Preview",
        default=True,
    )
    face_estimation_preview_open: BoolProperty(
        name="Estimation Preview",
        default=True,
    )
    detection_open: BoolProperty(
        name="Detection Settings",
        default=False,
    )
    pose_options_open: BoolProperty(
        name="Options",
        default=False,
    )
    pose_results_open: BoolProperty(
        name="Estimation Result",
        default=True,
    )
    face_results_open: BoolProperty(
        name="Face Result",
        default=True,
    )
    face_mapping_open: BoolProperty(
        name="Shape Key Map",
        default=False,
    )

    # The face panel mirrors the pose panel: Estimate Face caches the
    # result, Apply Face puts it on the mesh and Reset Face clears it again.
    face_estimate_running: BoolProperty(default=False)
    face_estimate_status: StringProperty(default="")
    face_estimate_source: StringProperty(default="")
