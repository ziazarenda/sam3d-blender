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
    "author": "Daniel Adrian",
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

from . import cli, face_applier, operators, panels, pose_applier, preferences, props, rigs

_CLASSES = (
    preferences.SAM3D_AP_preferences,
    props.SAM3D_PG_settings,
    operators.SAM3D_OT_detect_repo,
    operators.SAM3D_OT_open_preferences,
    operators.SAM3D_OT_worker_stop,
    operators.SAM3D_OT_estimate_pose,
    operators.SAM3D_OT_estimate_face,
    operators.SAM3D_OT_reset_pose,
    panels.SAM3D_PT_panel,
    panels.SAM3D_PT_face_panel,
)

_MODULES = (cli, face_applier, pose_applier, rigs, props, preferences, operators, panels)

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


if bpy is not None:

    def register():
        for cls in _CLASSES:
            bpy.utils.register_class(cls)
        bpy.types.Scene.sam3d_pose = bpy.props.PointerProperty(type=props.SAM3D_PG_settings)
        if not bpy.app.timers.is_registered(_worker_idle_tick):
            bpy.app.timers.register(_worker_idle_tick, first_interval=_IDLE_CHECK_INTERVAL)

    def unregister():
        if bpy.app.timers.is_registered(_worker_idle_tick):
            bpy.app.timers.unregister(_worker_idle_tick)
        cli.WORKER.stop()
        if hasattr(bpy.types.Scene, "sam3d_pose"):
            del bpy.types.Scene.sam3d_pose
        for cls in reversed(_CLASSES):
            bpy.utils.unregister_class(cls)
