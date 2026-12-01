"""The 3D viewport sidebar panels."""

from __future__ import annotations

import bpy

from . import cli, estimation, face_applier, operators, previews
from .ui import (
    BUTTON_SCALE_Y,
    INPUT_SCALE_Y,
    draw_action_button,
    draw_collapsible_box,
    draw_multiline_message,
    draw_result_card,
    draw_value_row,
)

REFERENCE_PREVIEW_SCALE = 10.0
ESTIMATION_PREVIEW_SCALE = 12.0


def _preview_scale(context, target_scale: float) -> float:
    region = getattr(context, "region", None)
    width = getattr(region, "width", 0) or 0
    if width > 40:
        return max(4.0, min(target_scale, (width - 36) / 20.0))
    return target_scale


def _preferences(context):
    return operators._preferences(context)


def _draw_reference_box(layout, context, settings) -> None:
    picker = layout.box()
    path = (settings.image_path or "").strip()

    if not path:
        draw_action_button(
            picker,
            "sam3d.select_image",
            "Open Reference Image",
            icon="FILE_FOLDER",
        )
    else:
        filename = os.path.basename(path)
        row = picker.row(align=True)
        row.scale_y = BUTTON_SCALE_Y
        row.operator(
            "sam3d.select_image",
            text=filename if filename else "Change Image",
            icon="IMAGE_DATA",
        )
        row.operator("sam3d.clear_image", text="", icon="X")

    prev_box, prev_open = draw_collapsible_box(
        layout, settings, "reference_preview_open", "Reference Preview"
    )
    if prev_open:
        previews.draw_reference(
            prev_box, context, _preview_scale(context, REFERENCE_PREVIEW_SCALE)
        )


def _draw_map_field(layout, settings, prop: str, target: str):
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
    prefs = _preferences(context)
    if prefs is None:
        box = layout.box()
        box.label(text="Extension is not configured", icon="ERROR")
        draw_action_button(box, "sam3d.open_preferences", "Preferences", icon="PREFERENCES")
        return False

    problems = cli.setup_problems(prefs)
    if not problems:
        return True

    box = layout.box()
    box.label(text="Setup required", icon="ERROR")
    for problem in problems:
        draw_multiline_message(box, context, problem, width_offset=48)
    row = box.row(align=True)
    row.scale_y = BUTTON_SCALE_Y
    row.operator("sam3d.open_preferences", text="Preferences", icon="PREFERENCES")
    row.operator("sam3d.download_models", text="Download Models", icon="IMPORT")
    draw_action_button(box, "sam3d.detect_models", "Find Models", icon="FILE_REFRESH")
    return False


class SAM3D_PT_source(bpy.types.Panel):
    bl_label = "Reference & Detection"
    bl_idname = "SAM3D_PT_source"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "SAM3D"
    bl_order = 0

    def draw(self, context):
        layout = self.layout
        settings = context.scene.sam3d_pose

        _draw_reference_box(layout, context, settings)

        det_box, det_open = draw_collapsible_box(
            layout, settings, "detection_open", "Person Detection"
        )
        if det_open:
            col = det_box.column()
            col.scale_y = INPUT_SCALE_Y
            col.prop(settings, "use_manual_bbox")
            if settings.use_manual_bbox:
                row1 = col.row(align=True)
                row1.prop(settings, "bbox", index=0, text="X1")
                row1.prop(settings, "bbox", index=1, text="Y1")
                row2 = col.row(align=True)
                row2.prop(settings, "bbox", index=2, text="X2")
                row2.prop(settings, "bbox", index=3, text="Y2")
            else:
                col.prop(settings, "det_score")
                col.prop(settings, "det_nms")
                col.prop(settings, "max_people")


class SAM3D_PT_pose(bpy.types.Panel):
    bl_label = "Pose Estimation"
    bl_idname = "SAM3D_PT_pose"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "SAM3D"
    bl_order = 1

    def draw(self, context):
        layout = self.layout
        settings = context.scene.sam3d_pose

        opt_box, opt_open = draw_collapsible_box(
            layout, settings, "pose_options_open", "Options"
        )
        if opt_open:
            col = opt_box.column()
            col.scale_y = INPUT_SCALE_Y
            col.prop(settings, "hands")
            col.prop(settings, "face")
            col.prop(settings, "mask_offscreen")
            col.prop(settings, "apply_root_height")
            col.prop(settings, "insert_keyframe")

        if not _setup_box(layout, context):
            return

        btn_box = layout.box()
        if settings.estimate_running:
            draw_action_button(btn_box, "sam3d.cancel_estimate", "Cancel Estimation", icon="CANCEL")
        else:
            draw_action_button(btn_box, "sam3d.estimate_pose", "Estimate Pose", icon="PLAY")

        prev_box, prev_open = draw_collapsible_box(
            layout, settings, "estimation_preview_open", "Estimation Preview"
        )
        if prev_open:
            prev_box.prop(settings, "show_overlay", text="Show Overlay")
            previews.draw_estimation(
                prev_box, context, _preview_scale(context, ESTIMATION_PREVIEW_SCALE)
            )
            if settings.show_overlay and estimation.get() is not None:
                previews.draw_legend(prev_box)

        cache = estimation.get()
        if cache is not None or settings.estimate_status:
            res_box, res_open = draw_collapsible_box(
                layout, settings, "pose_results_open", "Last Estimation Result"
            )
            if res_open:
                status_text = "READY" if cache is not None else (
                    "RUNNING" if settings.estimate_running else "INFO"
                )
                title = "Person Detected" if cache is not None else "Estimation Status"
                card = draw_result_card(res_box, title, status_text)
                if cache is not None:
                    timing = cache.timing
                    if timing:
                        draw_value_row(card, "Total Time", f"{timing.get('total', 0.0):.0f} ms")
                        draw_value_row(card, "Backbone", f"{timing.get('backbone', 0.0):.0f} ms")
                    provider = cache.output.get("active_provider")
                    if provider:
                        draw_value_row(card, "Provider", provider)
                    people_cnt = len(cache.people())
                    draw_value_row(card, "People Found", people_cnt)
                if settings.estimate_status:
                    draw_multiline_message(card, context, settings.estimate_status)


class SAM3D_PT_rig(bpy.types.Panel):
    bl_label = "Target Rig & Apply"
    bl_idname = "SAM3D_PT_rig"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "SAM3D"
    bl_order = 2
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        settings = context.scene.sam3d_pose

        rig_box = layout.box()
        rig_box.label(text="Rig Settings")
        col = rig_box.column()
        col.scale_y = INPUT_SCALE_Y
        col.prop(settings, "armature")
        col.prop(settings, "rig_preset")

        if settings.rig_preset == "custom":
            _draw_map_field(rig_box, settings, "custom_bone_map", "bone")
        if settings.face:
            col.prop(settings, "face_mesh")

        act_box = layout.box()
        draw_action_button(act_box, "sam3d.apply_pose", "Apply Pose", icon="ARMATURE_DATA")
        draw_action_button(act_box, "sam3d.reset_pose", "Reset Pose", icon="LOOP_BACK")

        if settings.last_result:
            card = draw_result_card(layout, "Pose Application", "APPLIED")
            draw_multiline_message(card, context, settings.last_result)


class SAM3D_PT_face(bpy.types.Panel):
    bl_label = "SAM 3D Face"
    bl_idname = "SAM3D_PT_face"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "SAM3D"
    bl_order = 3
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        settings = context.scene.sam3d_pose

        _draw_reference_box(layout, context, settings)

        opt_box = layout.box()
        opt_box.label(text="Face Options")
        col = opt_box.column()
        col.scale_y = INPUT_SCALE_Y
        col.prop(settings, "face_mesh")
        col.prop(settings, "insert_keyframe")

        map_box, map_open = draw_collapsible_box(
            layout, settings, "face_mapping_open", "Shape Key Map"
        )
        if map_open:
            _draw_map_field(map_box, settings, "custom_face_map", "shape")
            map_box.label(
                text=f"{len(face_applier.BLENDSHAPE_NAMES)} ARKit coefficients",
                icon="INFO",
            )

        prefs = _preferences(context)
        if prefs is None:
            setup = layout.box()
            setup.label(text="Extension is not configured", icon="ERROR")
            draw_action_button(setup, "sam3d.open_preferences", "Preferences", icon="PREFERENCES")
            return
        elif not cli.describe_setup(prefs)["face_models_ok"]:
            setup = layout.box()
            setup.label(text="Face models are missing", icon="ERROR")
            row = setup.row(align=True)
            row.scale_y = BUTTON_SCALE_Y
            row.operator("sam3d.open_preferences", text="Preferences", icon="PREFERENCES")
            row.operator("sam3d.download_models", text="Download Models", icon="IMPORT")
            return

        btn_box = layout.box()
        if settings.face_estimate_running:
            draw_action_button(btn_box, "sam3d.cancel_face_estimate", "Cancel Face Estimation", icon="CANCEL")
        else:
            draw_action_button(btn_box, "sam3d.estimate_face", "Estimate Face", icon="PLAY")

        prev_box, prev_open = draw_collapsible_box(
            layout, settings, "face_estimation_preview_open", "Face Preview"
        )
        if prev_open:
            prev_box.prop(settings, "show_face_overlay", text="Show Overlay")
            previews.draw_face(
                prev_box, context, _preview_scale(context, ESTIMATION_PREVIEW_SCALE)
            )

        act_box = layout.box()
        draw_action_button(act_box, "sam3d.apply_face", "Apply Face", icon="SHAPEKEY_DATA")
        draw_action_button(act_box, "sam3d.reset_face", "Reset Face", icon="LOOP_BACK")

        face_cache = estimation.get_face()
        if face_cache is not None or settings.last_face_result or settings.face_estimate_status:
            res_box, res_open = draw_collapsible_box(
                layout, settings, "face_results_open", "Last Face Result"
            )
            if res_open:
                status_text = "READY" if face_cache is not None else "INFO"
                card = draw_result_card(res_box, "Face Result", status_text)
                if face_cache is not None:
                    faces_cnt = len(face_cache.faces)
                    draw_value_row(card, "Faces Detected", faces_cnt)
                if settings.last_face_result:
                    draw_value_row(card, "Applied", settings.last_face_result)
                if settings.face_estimate_status:
                    draw_multiline_message(card, context, settings.face_estimate_status)


class SAM3D_PT_engine(bpy.types.Panel):
    bl_label = "Engine & Worker"
    bl_idname = "SAM3D_PT_engine"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "SAM3D"
    bl_order = 4
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        worker_box = layout.box()
        worker_box.label(text="Model Worker Status")
        status_str = cli.WORKER.status()
        draw_value_row(worker_box, "Worker State", status_str)
        idle = cli.WORKER.idle_seconds()
        if idle is not None:
            draw_value_row(worker_box, "Idle Time", f"{idle:.0f}s")

        draw_action_button(
            worker_box,
            "sam3d.worker_stop",
            "Unload Worker",
            icon="CANCEL",
        )

        tools_box = layout.box()
        tools_box.label(text="Configuration")
        draw_action_button(
            tools_box,
            "sam3d.open_preferences",
            "Preferences",
            icon="PREFERENCES",
        )
