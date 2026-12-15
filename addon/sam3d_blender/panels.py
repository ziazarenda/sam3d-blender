"""The 3D viewport sidebar panels."""

from __future__ import annotations

import os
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
        clear_btn = row.row(align=True)
        clear_btn.scale_x = 1.5
        clear_btn.operator("sam3d.clear_image", text="", icon="X")

    prev_box, prev_open = draw_collapsible_box(
        layout, settings, "reference_preview_open", "Reference Preview"
    )
    if prev_open:
        previews.draw_reference(
            prev_box, context, _preview_scale(context, REFERENCE_PREVIEW_SCALE)
        )


def _draw_map_field(layout, context, settings, target: str):
    is_bone = target == "bone"
    map_path = (
        settings.custom_bone_map_path if is_bone else settings.custom_face_map_path
    ) or ""
    inline_text = (
        settings.custom_bone_map if is_bone else settings.custom_face_map
    ) or ""

    if map_path.strip():
        filename = os.path.basename(map_path.strip())
        resolved = bpy.path.abspath(map_path.strip())
        exists_on_disk = os.path.isfile(resolved)

        row = layout.row(align=True)
        row.scale_y = BUTTON_SCALE_Y
        op = row.operator(
            "sam3d.select_map_file",
            text=filename or "Custom Map",
            icon="TEXT",
        )
        op.target = target
        clr = row.row(align=True)
        clr.scale_x = 1.5
        clr_op = clr.operator("sam3d.clear_map", text="", icon="X")
        clr_op.target = target

        file_row = layout.row(align=True)
        file_row.scale_y = BUTTON_SCALE_Y
        edit_col = file_row.row(align=True)
        edit_col.enabled = exists_on_disk
        edit_op = edit_col.operator("sam3d.open_map_file", text="Edit File", icon="GREASEPENCIL")
        edit_op.target = target

        del_col = file_row.row(align=True)
        del_col.enabled = exists_on_disk
        del_op = del_col.operator("sam3d.delete_map_file", text="Remove", icon="TRASH")
        del_op.target = target

        actions = layout.row(align=True)
        actions.scale_y = BUTTON_SCALE_Y
    elif inline_text.strip():
        row = layout.row(align=True)
        row.scale_y = BUTTON_SCALE_Y
        op = row.operator(
            "sam3d.select_map_file",
            text="Inline JSON Map",
            icon="TEXT",
        )
        op.target = target
        clr = row.row(align=True)
        clr.scale_x = 1.5
        clr_op = clr.operator("sam3d.clear_map", text="", icon="X")
        clr_op.target = target

        actions = layout.row(align=True)
        actions.scale_y = BUTTON_SCALE_Y
    else:
        actions = layout.row(align=True)
        actions.scale_y = BUTTON_SCALE_Y
        op = actions.operator("sam3d.select_map_file", text="Open Map", icon="FILE_FOLDER")
        op.target = target

    if is_bone:
        actions.operator("sam3d.new_bone_map", text="New Template", icon="ADD")
        if operators._target_armature(context) is None:
            hint = layout.row()
            hint.enabled = False
            hint.label(text="Select an Armature to create a template", icon="INFO")
    else:
        actions.operator("sam3d.new_face_map", text="New Template", icon="ADD")
        if operators._target_mesh(context) is None:
            hint = layout.row()
            hint.enabled = False
            hint.label(text="Select a Mesh to create a template", icon="INFO")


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
    row.operator("sam3d.select_models_folder", text="Models Folder", icon="FILE_FOLDER")
    row.operator("sam3d.download_models", text="Download Models", icon="IMPORT")
    draw_action_button(box, "sam3d.open_preferences", "Preferences", icon="PREFERENCES")
    return False


class SAM3D_PT_source(bpy.types.Panel):
    bl_label = "Reference"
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


class SAM3D_PT_body(bpy.types.Panel):
    """The top-level group for the body workflow.

    It draws nothing itself: the two sub-panels carry the workflow, and the
    parent keeps them together under one sidebar entry.
    """

    bl_label = "SAM 3D Body"
    bl_idname = "SAM3D_PT_body"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "SAM3D"
    bl_order = 1
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        pass


class SAM3D_PT_pose(bpy.types.Panel):
    bl_label = "Pose Estimation"
    bl_idname = "SAM3D_PT_pose"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "SAM3D"
    bl_parent_id = "SAM3D_PT_body"
    bl_order = 0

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
            col.prop(settings, "mask_offscreen")
            col.prop(settings, "apply_root_height")
            col.prop(settings, "flatten_hands_to_floor")
            col.prop(settings, "flatten_feet_to_floor")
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
        if settings.estimate_running:
            res_box, res_open = draw_collapsible_box(
                layout, settings, "pose_results_open", "Last Estimation Result"
            )
            if res_open:
                card = draw_result_card(res_box, "Pose Estimation", "RUNNING")
                if settings.estimate_status:
                    draw_multiline_message(card, context, settings.estimate_status)
        elif cache is not None or settings.estimate_status:
            res_box, res_open = draw_collapsible_box(
                layout, settings, "pose_results_open", "Last Estimation Result"
            )
            if res_open:
                if cache is not None:
                    card = draw_result_card(res_box, "Person Detected", "READY")
                    timing = cache.timing
                    if timing:
                        total_s = timing.get("total", 0.0) / 1000.0
                        backbone_s = timing.get("backbone", 0.0) / 1000.0
                        draw_value_row(card, "Total Time", f"{total_s:.2f} s")
                        draw_value_row(card, "Backbone", f"{backbone_s:.2f} s")
                    provider = cache.output.get("active_provider")
                    if provider:
                        draw_value_row(card, "Provider", provider)
                    draw_value_row(card, "People Found", len(cache.people()))
                else:
                    status_code = "CANCELLED" if settings.estimate_status == "Cancelled" else (
                        "FAILED" if settings.estimate_status in {"Failed", "No person found"} else "INFO"
                    )
                    card = draw_result_card(res_box, "Pose Estimation", status_code)
                    draw_multiline_message(card, context, settings.estimate_status)


class SAM3D_PT_rig(bpy.types.Panel):
    bl_label = "Target Rig"
    bl_idname = "SAM3D_PT_rig"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "SAM3D"
    bl_parent_id = "SAM3D_PT_body"
    bl_order = 1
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
            _draw_map_field(rig_box, context, settings, "bone")

        act_box = layout.box()
        draw_action_button(act_box, "sam3d.apply_pose", "Apply Pose", icon="ARMATURE_DATA")
        draw_action_button(act_box, "sam3d.reset_pose", "Reset Pose", icon="LOOP_BACK")

        if settings.last_result:
            card = draw_result_card(layout, "Pose Application", "APPLIED")
            draw_multiline_message(card, context, settings.last_result)


class SAM3D_PT_face(bpy.types.Panel):
    """The top-level group for the face workflow.

    It draws nothing itself: the estimation sub-panel runs the pipeline while
    the target sub-panel picks the mesh the result is applied to.
    """

    bl_label = "SAM 3D Face"
    bl_idname = "SAM3D_PT_face"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "SAM3D"
    bl_order = 2
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        pass


class SAM3D_PT_face_estimation(bpy.types.Panel):
    bl_label = "Face Estimation"
    bl_idname = "SAM3D_PT_face_estimation"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "SAM3D"
    bl_parent_id = "SAM3D_PT_face"
    bl_order = 0

    def draw(self, context):
        layout = self.layout
        settings = context.scene.sam3d_pose

        opt_box, opt_open = draw_collapsible_box(
            layout, settings, "face_options_open", "Options"
        )
        if opt_open:
            col = opt_box.column()
            col.scale_y = INPUT_SCALE_Y
            col.prop(settings, "face_strength")
            col.prop(settings, "insert_keyframe")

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


class SAM3D_PT_face_target(bpy.types.Panel):
    bl_label = "Face Target"
    bl_idname = "SAM3D_PT_face_target"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "SAM3D"
    bl_parent_id = "SAM3D_PT_face"
    bl_order = 1
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        settings = context.scene.sam3d_pose

        target_box = layout.box()
        target_box.label(text="Face Target")
        col = target_box.column()
        col.scale_y = INPUT_SCALE_Y
        col.prop(settings, "face_mesh", text="Mesh")
        col.separator(factor=0.3)

        map_box, map_open = draw_collapsible_box(
            layout, settings, "face_mapping_open", "Shape Key Map"
        )
        if map_open:
            _draw_map_field(map_box, context, settings, "shape")
            map_box.label(
                text=f"{len(face_applier.BLENDSHAPE_NAMES)} ARKit coefficients",
                icon="INFO",
            )

        warning = operators.face_mode_warning(context, settings)
        if warning:
            warn_box = target_box.box()
            warn_box.alert = True
            warn_box.label(text="Face target mismatch", icon="ERROR")
            draw_multiline_message(warn_box, context, warning, width_offset=64)

        act_box = layout.box()
        draw_action_button(act_box, "sam3d.apply_face", "Apply Face", icon="SHAPEKEY_DATA")
        draw_action_button(act_box, "sam3d.reset_face", "Reset Face", icon="LOOP_BACK")

        face_cache = estimation.get_face()
        if settings.face_estimate_running:
            res_box, res_open = draw_collapsible_box(
                layout, settings, "face_results_open", "Last Face Result"
            )
            if res_open:
                card = draw_result_card(res_box, "Face Estimation", "RUNNING")
                if settings.face_estimate_status:
                    draw_multiline_message(card, context, settings.face_estimate_status)
        elif face_cache is not None or settings.last_face_result or settings.face_estimate_status:
            res_box, res_open = draw_collapsible_box(
                layout, settings, "face_results_open", "Last Face Result"
            )
            if res_open:
                if face_cache is not None:
                    card = draw_result_card(res_box, "Face Detected", "READY")
                    draw_value_row(card, "Faces Found", len(face_cache.faces))
                    if settings.last_face_result:
                        draw_value_row(card, "Applied", settings.last_face_result)
                else:
                    status_code = "CANCELLED" if settings.face_estimate_status == "Cancelled" else (
                        "FAILED" if settings.face_estimate_status in {"Failed", "No face found"} else "INFO"
                    )
                    card = draw_result_card(res_box, "Face Estimation", status_code)
                    if settings.last_face_result:
                        draw_value_row(card, "Applied", settings.last_face_result)
                    if settings.face_estimate_status:
                        draw_multiline_message(card, context, settings.face_estimate_status)


def _draw_model_row(layout, label, target, *, loaded, running, busy) -> None:
    """One resident-model row: name, state, and its Load/Unload button."""
    row = layout.row(align=True)
    row.label(text=label)

    state = row.row(align=True)
    state.alignment = "RIGHT"
    state.label(text="Loaded" if loaded else "Unloaded")

    button = row.row(align=True)
    if loaded:
        button.enabled = running and not busy
        op = button.operator("sam3d.unload_worker", text="Unload", icon="CANCEL")
        op.target = target
    else:
        button.enabled = not busy
        op = button.operator("sam3d.worker_start", text="Load", icon="PLAY")
        op.target = target


class SAM3D_PT_engine(bpy.types.Panel):
    bl_label = "Engine"
    bl_idname = "SAM3D_PT_engine"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "SAM3D"
    bl_order = 3
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        worker_box = layout.box()
        worker_box.label(text="Model Worker Status")

        running = cli.WORKER.running
        busy = cli.WORKER.busy
        draw_value_row(worker_box, "Worker State", cli.WORKER.status())
        idle = cli.WORKER.idle_seconds()
        if idle is not None:
            draw_value_row(worker_box, "Idle Time", f"{idle:.0f}s")

        _draw_model_row(
            worker_box,
            "Body (ViT-H)",
            "BODY",
            loaded=cli.WORKER.body_loaded,
            running=running,
            busy=busy,
        )
        _draw_model_row(
            worker_box,
            "Face",
            "FACE",
            loaded=cli.WORKER.face_loaded,
            running=running,
            busy=busy,
        )

        actions = worker_box.row(align=False)
        actions.scale_y = BUTTON_SCALE_Y
        load_both = actions.row(align=False)
        load_both.enabled = not busy
        load_both.operator(
            "sam3d.worker_start", text="Load Both", icon="PLAY"
        ).target = "BOTH"
        # A small gap so Unload All cannot be hit by mistake next to Load Both.
        actions.separator(factor=0.5)
        unload_all = actions.row(align=False)
        unload_all.enabled = running and not busy
        unload_all.operator(
            "sam3d.unload_worker", text="Unload All", icon="CANCEL"
        ).target = "ALL"

        if running:
            stop_row = worker_box.row()
            stop_row.scale_y = BUTTON_SCALE_Y
            stop_row.enabled = not busy
            stop_row.operator("sam3d.worker_stop", text="Stop Worker", icon="X")

        tools_box = layout.box()
        tools_box.label(text="Configuration")
        draw_action_button(
            tools_box,
            "sam3d.open_preferences",
            "Preferences",
            icon="PREFERENCES",
        )
