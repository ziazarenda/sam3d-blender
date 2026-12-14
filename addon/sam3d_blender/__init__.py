"""SAM 3D Blender extension.

Drives the ``sam3d-cli`` binary in a subprocess and applies the result to the
scene.  Everything that runs at runtime lives inside this package: the pose
applier, the face applier, the rig presets and the UI.

The heavy lifting (ONNX Runtime, CUDA, the model weights) stays in
``sam3d-cli`` so that Blender's own Python interpreter never has to load an
ONNX runtime.
"""

from __future__ import annotations

bl_info = {
    "name": "SAM 3D Blender",
    "author": "ziazarenda",
    "version": (0, 1, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar > SAM3D",
    "description": "Pose and face capture from a reference image using SAM 3D Body",
    "category": "Animation",
}

try:
    import bpy
except ImportError:  # pragma: no cover - the modules are importable outside Blender
    bpy = None

from . import (
    cli,
    estimation,
    face_applier,
    image_conversion,
    operators,
    panels,
    pose_applier,
    preferences,
    previews,
    props,
    rigs,
    ui,
)

_CLASSES = (
    preferences.SAM3D_AP_preferences,
    props.SAM3D_PG_settings,
    operators.SAM3D_OT_detect_repo,
    operators.SAM3D_OT_detect_models,
    operators.SAM3D_OT_select_models_folder,
    operators.SAM3D_OT_open_models_folder,
    operators.SAM3D_OT_download_models,
    operators.SAM3D_OT_open_preferences,
    operators.SAM3D_OT_worker_start,
    operators.SAM3D_OT_unload_worker,
    operators.SAM3D_OT_worker_stop,
    operators.SAM3D_OT_select_image,
    operators.SAM3D_OT_clear_image,
    operators.SAM3D_OT_estimate_pose,
    operators.SAM3D_OT_cancel_estimate,
    operators.SAM3D_OT_apply_pose,
    operators.SAM3D_OT_estimate_face,
    operators.SAM3D_OT_cancel_face_estimate,
    operators.SAM3D_OT_apply_face,
    operators.SAM3D_OT_reset_face,
    operators.SAM3D_OT_select_map_file,
    operators.SAM3D_OT_clear_map,
    operators.SAM3D_OT_open_map_file,
    operators.SAM3D_OT_delete_map_file,
    operators.SAM3D_OT_new_bone_map,
    operators.SAM3D_OT_new_face_map,
    operators.SAM3D_OT_reset_pose,
    panels.SAM3D_PT_source,
    panels.SAM3D_PT_body,
    panels.SAM3D_PT_pose,
    panels.SAM3D_PT_rig,
    panels.SAM3D_PT_face,
    panels.SAM3D_PT_face_estimation,
    panels.SAM3D_PT_face_target,
    panels.SAM3D_PT_engine,
)

_MODULES = (
    cli,
    estimation,
    face_applier,
    image_conversion,
    pose_applier,
    rigs,
    props,
    preferences,
    previews,
    ui,
    operators,
    panels,
)

_IDLE_CHECK_INTERVAL = 10.0


def _worker_idle_tick():
    """Blender timer: unloads the worker once it has been idle long enough."""
    minutes = 0
    try:
        entry = bpy.context.preferences.addons.get(__package__)
        if entry is not None and entry.preferences is not None:
            minutes = entry.preferences.worker_idle_minutes
        cli.WORKER.unload_if_idle(minutes)
    except Exception:  # noqa: BLE001 - a broken timer must not interrupt Blender
        pass
    return _IDLE_CHECK_INTERVAL


def _reload_modules():
    """Reloads the submodules, used while developing the extension."""
    for module in _MODULES:
        import importlib

        importlib.reload(module)


def _on_load_post(*args) -> None:
    """A newly opened .blend file starts without an estimation.

    The cache belongs to the session, not to the file, so the pose of the
    previous scene must not be applied to the new one.  The converted
    copies of the reference images die with it.
    """
    estimation.clear()
    previews.clear_reference()
    previews.clear_estimation()
    previews.clear_face()
    image_conversion.cleanup()


def _init_default_models_root():
    """Populate models_root once on startup if empty and a models folder is detected."""
    try:
        entry = bpy.context.preferences.addons.get(__package__)
        prefs = entry.preferences if entry is not None else None
        if prefs is not None and not (prefs.models_root or "").strip():
            detected = cli.models_dir(prefs)
            if detected:
                prefs.models_root = detected
    except Exception:
        pass
    return None


if bpy is not None:

    def register():
        for cls in _CLASSES:
            bpy.utils.register_class(cls)
        bpy.types.Scene.sam3d_pose = bpy.props.PointerProperty(type=props.SAM3D_PG_settings)
        previews.register()
        # The temporary files of a converted reference image belong to the
        # cached estimation: they go when the cache is cleared.
        estimation.on_clear(image_conversion.cleanup)
        if _on_load_post not in bpy.app.handlers.load_post:
            bpy.app.handlers.load_post.append(_on_load_post)
        if not bpy.app.timers.is_registered(_worker_idle_tick):
            bpy.app.timers.register(_worker_idle_tick, first_interval=_IDLE_CHECK_INTERVAL)
        if not bpy.app.timers.is_registered(_init_default_models_root):
            bpy.app.timers.register(_init_default_models_root, first_interval=0.0)

    def unregister():
        if bpy.app.timers.is_registered(_worker_idle_tick):
            bpy.app.timers.unregister(_worker_idle_tick)
        if bpy.app.timers.is_registered(_init_default_models_root):
            bpy.app.timers.unregister(_init_default_models_root)
        if _on_load_post in bpy.app.handlers.load_post:
            bpy.app.handlers.load_post.remove(_on_load_post)
        operators.cancel_active_estimate()
        operators.cancel_active_face_estimate()
        cli.WORKER.stop()
        estimation.off_clear(image_conversion.cleanup)
        estimation.clear()
        image_conversion.remove_managed_directory()
        previews.unregister()
        if hasattr(bpy.types.Scene, "sam3d_pose"):
            del bpy.types.Scene.sam3d_pose
        for cls in reversed(_CLASSES):
            bpy.utils.unregister_class(cls)
