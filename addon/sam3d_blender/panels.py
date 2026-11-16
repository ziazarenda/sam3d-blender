"""The 3D viewport sidebar panels."""

from __future__ import annotations

import os

import bpy

from . import cli, face_applier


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

        prefs = None
        entry = context.preferences.addons.get(__name__.rsplit(".", 1)[0])
        if entry:
            prefs = entry.preferences

        if prefs is not None:
            binary = cli.find_executable(prefs, cli.repo_root(prefs))
            if not os.path.isfile(binary):
                layout.label(text="Binary not found", icon="ERROR")
                layout.label(text=binary)

        layout.operator("sam3d.estimate_pose", icon="ARMATURE_DATA")
        layout.operator("sam3d.reset_pose", icon="LOOP_BACK")

        if settings.last_result:
            layout.label(text=settings.last_result, icon="CHECKMARK")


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

        layout.operator("sam3d.estimate_face", icon="FACE_MAPS")

        if settings.last_face_result:
            layout.label(text=settings.last_face_result, icon="CHECKMARK")

        layout.label(text=f"{len(face_applier.BLENDSHAPE_NAMES)} ARKit coefficients")
