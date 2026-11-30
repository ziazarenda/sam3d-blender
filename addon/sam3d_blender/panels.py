"""The 3D viewport sidebar panels."""

from __future__ import annotations

import bpy

from . import cli, estimation, face_applier, operators, previews
from .ui import BUTTON_SCALE_Y, INPUT_SCALE_Y, wrapped_labels


# The previews are drawn as large icon views; the scale is the size of the
# icon relative to the button Blender would use by default.
REFERENCE_PREVIEW_SCALE = 10.0
ESTIMATION_PREVIEW_SCALE = 12.0


def _preview_scale(context, target_scale: float) -> float:
    region = getattr(context, "region", None)
    width = getattr(region, "width", 0) or 0
    if width > 40:
        return max(4.0, min(target_scale, (width - 36) / 20.0))
    return target_scale


def _preferences(context):
    """The extension preferences, or None when they cannot be reached."""
    return operators._preferences(context)


def _collapsible_header(layout, settings, prop: str, title: str):
    """A disclosure header for one of the preview sections.

    Returns the header row so that the caller can put widgets - like the
    overlay switch - into the header itself.
    """
    row = layout.row(align=True)
    icon = "DISCLOSURE_TRI_DOWN" if getattr(settings, prop) else "DISCLOSURE_TRI_RIGHT"
    row.prop(settings, prop, text=title, icon=icon, emboss=False)
    return row


def _draw_reference_section(layout, context, settings) -> None:
    picker = layout.box()
    picker.label(text="Reference Image")
    row = picker.row(align=True)
    row.scale_y = INPUT_SCALE_Y
    row.prop(settings, "image_path", text="")
    row.operator("sam3d.select_image", text="", icon="FILE_FOLDER")

    _collapsible_header(layout, settings, "reference_preview_open", "Reference Preview")
    if settings.reference_preview_open:
        previews.draw_reference(
            layout, context, _preview_scale(context, REFERENCE_PREVIEW_SCALE)
        )


def _map_row(layout, settings, prop: str, target: str):
    """The text field of a map with its *Browse* and *New Template* buttons.

    The buttons are on their own row: the text field needs the whole width
    of the panel to show a JSON document.
    """
    field = layout.row(align=True)
    field.scale_y = INPUT_SCALE_Y
    field.prop(settings, prop, text="")

    row = layout.row(align=True)
    row.scale_y = BUTTON_SCALE_Y
    op = row.operator("sam3d.select_map_file", text="Browse", icon="FILE_FOLDER")
    if op is not None:
        op.target = target
    if target == "bone":
        row.operator("sam3d.new_bone_map", text="New Template", icon="ADD")
    else:
        row.operator("sam3d.new_face_map", text="New Template", icon="ADD")
    return row


def _setup_box(layout, context):
    """The box that explains what still has to be configured."""
    prefs = _preferences(context)
    if prefs is None:
        box = layout.box()
        box.label(text="Extension is not configured", icon="ERROR")
        box.operator("sam3d.open_preferences", icon="PREFERENCES")
        return

    problems = cli.setup_problems(prefs)
    if not problems:
        return

    box = layout.box()
    box.label(text="Setup required", icon="ERROR")
    for problem in problems:
        wrapped_labels(box, problem, width=38)
    row = box.row(align=True)
    row.scale_y = BUTTON_SCALE_Y
    row.operator("sam3d.open_preferences", text="Preferences", icon="PREFERENCES")
    row.operator("sam3d.download_models", text="Download Models", icon="IMPORT")
    box.operator("sam3d.detect_models", text="Find Models", icon="FILE_REFRESH")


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

        # 1-2. The reference image and preview.
        _draw_reference_section(layout, context, settings)

        # 3. The options of the run.
        options = layout.box()
        options.label(text="Options")
        options.prop(settings, "hands")
        options.prop(settings, "face")
        options.prop(settings, "mask_offscreen")
        options.prop(settings, "apply_root_height")
        options.prop(settings, "insert_keyframe")

        # 4. How the person is found in the image.
        detection = layout.box()
        detection.label(text="Detection")
        detection.prop(settings, "use_manual_bbox")
        if settings.use_manual_bbox:
            col = detection.column(align=True)
            row1 = col.row(align=True)
            row1.prop(settings, "bbox", index=0, text="X1")
            row1.prop(settings, "bbox", index=1, text="Y1")
            row2 = col.row(align=True)
            row2.prop(settings, "bbox", index=2, text="X2")
            row2.prop(settings, "bbox", index=3, text="Y2")
        else:
            detection.prop(settings, "det_score")
            detection.prop(settings, "det_nms")
            detection.prop(settings, "max_people")

        # Setup: show what is missing instead of failing silently later on.
        _setup_box(layout, context)

        # 5. The estimation itself; it never touches the armature.
        row = layout.row(align=True)
        row.scale_y = BUTTON_SCALE_Y
        if settings.estimate_running:
            row.operator("sam3d.cancel_estimate", text="Cancel", icon="CANCEL")
        else:
            row.operator("sam3d.estimate_pose", icon="PLAY")
        if settings.estimate_status:
            wrapped_labels(layout, settings.estimate_status, icon="INFO", width=38)

        # 6. The estimation preview with the confidence coloured skeleton.
        header = _collapsible_header(
            layout, settings, "estimation_preview_open", "Estimation Preview"
        )
        header.prop(settings, "show_overlay", text="Overlay")
        if settings.estimation_preview_open:
            previews.draw_estimation(
                layout, context, _preview_scale(context, ESTIMATION_PREVIEW_SCALE)
            )
            if settings.show_overlay and estimation.get() is not None:
                previews.draw_legend(layout)

        # 7. The rig the pose is applied to.
        rig = layout.box()
        rig.label(text="Target Rig & Mapping")
        rig.prop(settings, "armature")
        rig.prop(settings, "rig_preset")
        if settings.rig_preset == "custom":
            _map_row(rig, settings, "custom_bone_map", "bone")
        if settings.face:
            rig.prop(settings, "face_mesh")

        # 8. Apply the cached pose or clear the rig again.
        row = layout.row(align=True)
        row.scale_y = BUTTON_SCALE_Y
        row.operator("sam3d.apply_pose", icon="ARMATURE_DATA")
        row.operator("sam3d.reset_pose", icon="LOOP_BACK")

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

        # 1-2. The reference image and preview.
        _draw_reference_section(layout, context, settings)

        # 3. The options of the run.
        options = layout.box()
        options.label(text="Options")
        options.prop(settings, "face_mesh")
        options.prop(settings, "insert_keyframe")

        # 4. The shape key map.
        mapping = layout.box()
        mapping.label(text="Shape Key Map")
        _map_row(mapping, settings, "custom_face_map", "shape")
        mapping.label(
            text=f"{len(face_applier.BLENDSHAPE_NAMES)} ARKit coefficients"
        )

        # Setup: the face models have to be there before the pipeline runs.
        prefs = _preferences(context)
        if prefs is None:
            setup = layout.box()
            setup.label(text="Extension is not configured", icon="ERROR")
            setup.operator("sam3d.open_preferences", icon="PREFERENCES")
        elif not cli.describe_setup(prefs)["face_models_ok"]:
            setup = layout.box()
            setup.label(text="Face models are missing", icon="ERROR")
            row = setup.row(align=True)
            row.scale_y = BUTTON_SCALE_Y
            row.operator("sam3d.open_preferences", text="Preferences", icon="PREFERENCES")
            row.operator("sam3d.download_models", text="Download Models", icon="IMPORT")

        # 5. The estimation itself; it never touches the mesh.
        row = layout.row(align=True)
        row.scale_y = BUTTON_SCALE_Y
        if settings.face_estimate_running:
            row.operator(
                "sam3d.cancel_face_estimate", text="Cancel", icon="CANCEL"
            )
        else:
            row.operator("sam3d.estimate_face", icon="PLAY")
        if settings.face_estimate_status:
            wrapped_labels(layout, settings.face_estimate_status, icon="INFO", width=38)

        # 6. The estimation preview with the face box and the landmarks.
        header = _collapsible_header(
            layout, settings, "face_estimation_preview_open", "Estimation Preview"
        )
        header.prop(settings, "show_face_overlay", text="Overlay")
        if settings.face_estimation_preview_open:
            previews.draw_face(
                layout, context, _preview_scale(context, ESTIMATION_PREVIEW_SCALE)
            )

        # 7. Apply the cached expression or clear it again.
        row = layout.row(align=True)
        row.scale_y = BUTTON_SCALE_Y
        row.operator("sam3d.apply_face", icon="SHAPEKEY_DATA")
        row.operator("sam3d.reset_face", icon="LOOP_BACK")

        if settings.last_face_result:
            layout.label(text=settings.last_face_result, icon="CHECKMARK")
