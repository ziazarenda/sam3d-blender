"""The 3D viewport sidebar panels."""

from __future__ import annotations

import bpy

from . import cli, face_applier, operators


def _preferences(context):
    """The extension preferences, or None when they cannot be reached."""
    return operators._preferences(context)


class SAM3D_PT_panel(bpy.types.Panel):
    bl_label = "SAM 3D Pose"
    bl_idname = "SAM3D_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "SAM3D"

    def draw(self, context):
        self.draw_into(self.layout, context)

    def draw_into(self, layout, context):
        settings = context.scene.sam3d_pose

        column = layout.column(align=True)
        column.prop(settings, "image_path", text="")
        column.prop(settings, "armature", text="")

        options = layout.box()
        options.label(text="Options")
        options.prop(settings, "hands")
        options.prop(settings, "face")
        options.prop(settings, "mask_offscreen")
        options.prop(settings, "apply_root_height")
        options.prop(settings, "insert_keyframe")

        rig = layout.box()
        rig.label(text="Rig")
        rig.prop(settings, "rig_preset")
        if settings.rig_preset == "custom":
            rig.prop(settings, "custom_bone_map")

        detection = layout.box()
        detection.label(text="Detection")
        detection.prop(settings, "use_manual_bbox")
        if settings.use_manual_bbox:
            detection.prop(settings, "bbox", text="Box")
        else:
            detection.prop(settings, "det_score")
            detection.prop(settings, "det_nms")
            detection.prop(settings, "max_people")

        # Setup: show what is missing instead of failing silently later on.
        prefs = _preferences(context)
        if prefs is None:
            setup = layout.box()
            setup.label(text="Extension is not configured", icon="ERROR")
            setup.operator("sam3d.open_preferences", icon="PREFERENCES")
        else:
            problems = cli.setup_problems(prefs)
            if problems:
                setup = layout.box()
                setup.label(text="Setup required", icon="ERROR")
                for problem in problems:
                    setup.label(text=problem)
                setup.operator("sam3d.open_preferences", icon="PREFERENCES")
                setup.operator("sam3d.detect_repo", icon="FILE_REFRESH")

        layout.operator("sam3d.estimate_pose", icon="ARMATURE_DATA")
        layout.operator("sam3d.reset_pose", icon="LOOP_BACK")

        if settings.last_result:
            layout.label(text=settings.last_result, icon="CHECKMARK")
        if settings.last_timing:
            layout.label(text=settings.last_timing, icon="TIME")

        worker = layout.row(align=True)
        worker.label(
            text="Worker: " + cli.WORKER.status(),
            icon="CHECKMARK" if cli.WORKER.running else "PAUSE",
        )
        worker.operator("sam3d.worker_stop", text="Unload", icon="CANCEL")


class SAM3D_PT_face_panel(bpy.types.Panel):
    bl_label = "SAM 3D Face"
    bl_idname = "SAM3D_PT_face_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "SAM3D"

    def draw(self, context):
        self.draw_into(self.layout, context)

    def draw_into(self, layout, context):
        settings = context.scene.sam3d_pose

        column = layout.column(align=True)
        column.prop(settings, "image_path", text="")
        column.prop(settings, "face_mesh", text="")

        options = layout.box()
        options.label(text="Options")
        options.prop(settings, "insert_keyframe")

        mapping = layout.box()
        mapping.label(text="Shape keys")
        mapping.prop(settings, "custom_face_map")

        prefs = _preferences(context)
        if prefs is None:
            setup = layout.box()
            setup.label(text="Extension is not configured", icon="ERROR")
            setup.operator("sam3d.open_preferences", icon="PREFERENCES")
        elif not cli.describe_setup(prefs)["face_models_ok"]:
            setup = layout.box()
            setup.label(text="Face models are missing", icon="ERROR")
            setup.operator("sam3d.open_preferences", icon="PREFERENCES")

        layout.operator("sam3d.estimate_face", icon="FACE_MAPS")

        if settings.last_face_result:
            layout.label(text=settings.last_face_result, icon="CHECKMARK")

        layout.label(text=f"{len(face_applier.BLENDSHAPE_NAMES)} ARKit coefficients")
