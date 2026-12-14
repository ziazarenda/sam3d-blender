"""The operators that drive sam3d-cli and apply its results."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import time

import bpy

from . import (
    cli,
    estimation,
    face_applier,
    image_conversion,
    pose_applier,
    preferences as preferences_module,
    previews,
    rigs,
)
from .image_formats import IMAGE_FILTER_GLOB


_ACTIVE_JOBS: dict[str, dict | None] = {"pose": None, "face": None}

def _active_job(kind: str) -> dict | None:
    job = _ACTIVE_JOBS.get(kind)
    if job is None:
        return None
    if job["state"].get("done"):
        _ACTIVE_JOBS[kind] = None
        return None
    return job

def _any_active_job() -> bool:
    """True while a pose or face estimate is running in this session.

    Pose and face share the single persistent worker, so a running estimate
    of either kind must block starting the other.
    """
    return any(_active_job(kind) is not None for kind in ("pose", "face"))

# The last ARKit -> shape key lookup, keyed by the mesh and the map identity.
# The face panel asks for it on every redraw, so it is built once per
# (mesh, map) instead of rebuilding the alias table and scanning the blocks
# each frame.
_SHAPE_KEY_LOOKUP_CACHE: dict = {}

def _cancel_job(kind: str) -> None:
    job = _active_job(kind)
    if job is not None:
        try:
            job["cancel"]()
        except Exception:
            pass
    _ACTIVE_JOBS[kind] = None

def cancel_active_estimate() -> None:
    _cancel_job("pose")

def cancel_active_face_estimate() -> None:
    _cancel_job("face")

def _preferences(context):
    """Returns the extension preferences, or None when they are missing.

    Blender keys the add-on entry by the package name, which differs between
    a source checkout ("sam3d_blender") and an installed extension
    ("bl_ext.<repo>.sam3d_blender").  __package__ is correct in both cases.
    """
    entry = context.preferences.addons.get(__package__)
    if entry is not None and entry.preferences is not None:
        return entry.preferences

    # Fall back to any add-on entry whose preferences are ours.  This covers
    # the case where the extension was loaded under a different module name.
    for candidate in context.preferences.addons:
        preferences = getattr(candidate, "preferences", None)
        if preferences is not None and isinstance(
            preferences, preferences_module.SAM3D_AP_preferences
        ):
            return preferences

    return None


def _open_preferences(context):
    """Opens the extension preferences page."""
    try:
        bpy.ops.preferences.addon_show(module=__package__)
        return True
    except (RuntimeError, TypeError):
        return False


def _select_only(context, obj):
    if context.object is not None and context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    for other in context.view_layer.objects:
        other.select_set(False)
    if obj is not None:
        obj.select_set(True)
        context.view_layer.objects.active = obj


class SAM3D_OT_detect_repo(bpy.types.Operator):
    bl_idname = "sam3d.detect_repo"
    bl_label = "Auto-detect repository"
    bl_description = (
        "Search the usual places for the sam3d-blender checkout that holds the "
        "models and the built sam3d-cli binary"
    )
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        prefs = _preferences(context)
        if prefs is None:
            self.report({"ERROR"}, "The extension preferences are not available")
            return {"CANCELLED"}

        root = cli.detect_root()
        if not root:
            self.report(
                {"ERROR"},
                "No sam3d-blender checkout found. Set the repository root by hand",
            )
            return {"CANCELLED"}

        prefs.repo_root = root
        self.report({"INFO"}, "Repository root set to " + root)
        return {"FINISHED"}


def _body_manifest_total() -> int:
    """Bytes a complete model download adds up to (body exact, rest estimated)."""
    try:
        from . import model_download

        data = json.loads(model_download.BODY_MANIFEST.read_text(encoding="utf-8"))
        body = sum(int(entry["bytes"]) for entry in data["graphs"])
        body += sum(int(entry["bytes"]) for entry in data["artifacts"])
    except Exception:  # noqa: BLE001 - fall back to the known size of the bundle
        body = 1_800_000_000
    return body + 45 * 1024 * 1024  # detector (~35 MB) + face models (~7 MB)


def _folder_bytes(path: str) -> int:
    total = 0
    for _root, _dirs, files in os.walk(path, followlinks=True):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(_root, name))
            except OSError:
                pass
    return total


def _download_models_job(dest: str, state: dict) -> None:
    """Downloads every model bundle; `state` is polled by the modal operator."""
    from . import model_download

    try:
        model_download.download_all(
            dest, progress=lambda phase: state.__setitem__("phase", phase)
        )
    except Exception as exc:  # noqa: BLE001 - reported through the operator
        state["error"] = str(exc)
    finally:
        state["done"] = True


def _redraw(context) -> None:
    window_manager = getattr(context, "window_manager", None)
    for window in getattr(window_manager, "windows", ()) or ():
        screen = getattr(window, "screen", None)
        for area in getattr(screen, "areas", ()) or ():
            area.tag_redraw()


class SAM3D_OT_detect_models(bpy.types.Operator):
    bl_idname = "sam3d.detect_models"
    bl_label = "Find models"
    bl_description = (
        "Search the usual places for an existing models folder and select it"
    )
    bl_options = {"REGISTER"}

    def execute(self, context):
        prefs = _preferences(context)
        if prefs is None:
            self.report({"ERROR"}, "The extension preferences are not available")
            return {"CANCELLED"}

        found = cli.detect_models_root()
        if not found:
            self.report(
                {"ERROR"},
                "No models folder found. Press Download Models instead",
            )
            return {"CANCELLED"}

        prefs.models_root = found
        self.report({"INFO"}, "Models folder set to " + found)
        return {"FINISHED"}


class SAM3D_OT_select_models_folder(bpy.types.Operator):
    """Pick the folder that holds the downloaded SAM 3D models."""

    bl_idname = "sam3d.select_models_folder"
    bl_label = "Models Folder"
    bl_description = "Choose the folder containing sam3d-body-vith, detectors, and face-landmarker"
    bl_options = {"REGISTER"}

    directory: bpy.props.StringProperty(subtype="DIR_PATH")
    filter_folder: bpy.props.BoolProperty(default=True, options={"HIDDEN"})

    def invoke(self, context, event):
        prefs = _preferences(context)
        if prefs is not None and not self.directory:
            self.directory = cli.models_dir(prefs) or prefs.models_root or ""
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        prefs = _preferences(context)
        if prefs is None:
            self.report({"ERROR"}, "The extension preferences are not available")
            return {"CANCELLED"}
        path = bpy.path.abspath(self.directory or "")
        if not path or not os.path.isdir(path):
            self.report({"ERROR"}, "Choose an existing folder")
            return {"CANCELLED"}
        prefs.models_root = path
        self.report({"INFO"}, "Models folder set to " + path)
        return {"FINISHED"}


class SAM3D_OT_open_models_folder(bpy.types.Operator):
    bl_idname = "sam3d.open_models_folder"
    bl_label = "Open models folder"
    bl_description = "Open the models folder in the system file browser"
    bl_options = {"REGISTER"}

    def execute(self, context):
        prefs = _preferences(context)
        path = cli.models_dir(prefs) if prefs is not None else ""
        if not path or not os.path.isdir(path):
            self.report({"ERROR"}, "The models folder does not exist yet")
            return {"CANCELLED"}
        try:
            bpy.ops.wm.path_open(filepath=path)
        except (RuntimeError, TypeError) as exc:
            self.report({"ERROR"}, "Cannot open the folder: " + str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class SAM3D_OT_download_models(bpy.types.Operator):
    """Downloads the model bundles without blocking the interface.

    The download runs on a worker thread (the downloaders are standard
    library only) while this operator polls it from a timer, so the artist
    keeps a progress bar and can watch Blender.  Already verified files are
    skipped, so an interrupted download resumes where it stopped.
    """

    bl_idname = "sam3d.download_models"
    bl_label = "Download models"
    bl_description = (
        "Download the SAM 3D Body, person detector and face models "
        "(about 1.8 GB in total) into the models folder"
    )
    bl_options = {"REGISTER"}

    _timer = None
    _state = None

    def invoke(self, context, event):
        prefs = _preferences(context)
        if prefs is None:
            self.report({"ERROR"}, "The extension preferences are not available")
            return {"CANCELLED"}

        dest = cli.models_dir(prefs) or os.path.join(
            os.path.dirname(os.path.realpath(__file__)), "models"
        )
        try:
            os.makedirs(dest, exist_ok=True)
        except OSError as exc:
            self.report(
                {"ERROR"},
                f"Cannot create {dest} ({exc}). Set the Models folder to a "
                "writable location first",
            )
            return {"CANCELLED"}
        if not os.access(dest, os.W_OK):
            self.report(
                {"ERROR"},
                f"The models folder is not writable: {dest}. Set the Models "
                "folder to a writable location first",
            )
            return {"CANCELLED"}

        prefs.models_root = dest
        prefs.models_status = "Starting the download..."

        self._state = {
            "dest": dest,
            "total": _body_manifest_total(),
            "phase": "body",
            "error": "",
            "done": False,
        }
        threading.Thread(
            target=_download_models_job, args=(dest, self._state), daemon=True
        ).start()

        window_manager = context.window_manager
        window_manager.progress_begin(0, 100)
        self._timer = window_manager.event_timer_add(0.5, window=context.window)
        window_manager.modal_handler_add(self)
        self.report({"INFO"}, "Downloading models into " + dest)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        state = self._state or {}
        window_manager = context.window_manager

        if event.type == "ESC":
            # The worker thread cannot be interrupted safely; it keeps going
            # and the operator can simply be started again to finish.
            self._finish(context)
            self.report(
                {"WARNING"},
                "The download keeps running in the background. Press Download "
                "Models again to check on it",
            )
            return {"CANCELLED"}

        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        if state.get("error"):
            prefs = _preferences(context)
            if prefs is not None:
                prefs.models_status = ""
            self._finish(context)
            self.report({"ERROR"}, state["error"])
            return {"CANCELLED"}

        if state.get("done"):
            prefs = _preferences(context)
            if prefs is not None:
                prefs.models_status = ""
            self._finish(context)
            self.report({"INFO"}, "Models are ready in " + state.get("dest", ""))
            _redraw(context)
            return {"FINISHED"}

        percent = 0
        total = int(state.get("total") or 0)
        if total > 0:
            percent = min(99, _folder_bytes(state["dest"]) * 100 // total)
        window_manager.progress_update(percent)

        prefs = _preferences(context)
        if prefs is not None:
            phase = state.get("phase") or "body"
            prefs.models_status = f"Downloading {phase} models... {percent}%"
        _redraw(context)
        return {"PASS_THROUGH"}

    def _finish(self, context) -> None:
        window_manager = context.window_manager
        try:
            window_manager.progress_end()
        except RuntimeError:  # already ended
            pass
        if self._timer is not None:
            window_manager.event_timer_remove(self._timer)
            self._timer = None
        self._state = None


class SAM3D_OT_open_preferences(bpy.types.Operator):
    bl_idname = "sam3d.open_preferences"
    bl_label = "Setup"
    bl_description = "Open the SAM 3D extension preferences"
    bl_options = {"REGISTER"}

    def execute(self, context):
        if not _open_preferences(context):
            self.report({"ERROR"}, "Cannot open the preferences page")
            return {"CANCELLED"}
        return {"FINISHED"}


class SAM3D_OT_worker_start(bpy.types.Operator):
    bl_idname = "sam3d.worker_start"
    bl_label = "Load Models"
    bl_description = (
        "Start the persistent worker and load the chosen models into memory"
    )
    bl_options = {"REGISTER"}

    target: bpy.props.EnumProperty(
        name="Target",
        description="Which models to load into the worker",
        items=(
            ("BODY", "Body", "Load the SAM 3D Body (ViT-H) model"),
            ("FACE", "Face", "Load the face landmarker"),
            ("BOTH", "Both", "Load both models"),
        ),
        default="BOTH",
    )

    _timer = None
    _state = None

    @classmethod
    def poll(cls, context):
        # The worker can load the other model while it is already running, so
        # only a request in flight blocks a load.
        return not cli.WORKER.busy

    def execute(self, context):
        prefs = _preferences(context)
        if prefs is None:
            self.report({"ERROR"}, "The extension preferences are not available")
            return {"CANCELLED"}

        problems = cli.setup_problems(prefs)
        if problems:
            self.report({"ERROR"}, problems[0])
            return {"CANCELLED"}

        scene_settings = getattr(context.scene, "sam3d_pose", None)
        try:
            settings = cli.worker_settings(prefs, scene_settings=scene_settings)
        except Exception as exc:
            self.report({"ERROR"}, "Cannot start the worker: " + str(exc))
            return {"CANCELLED"}

        target = self.target.lower()

        if getattr(context, "window", None) is None:
            try:
                cli.WORKER.load(settings, target=target)
            except Exception as exc:
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
            self.report({"INFO"}, f"{self.target} models loaded into the worker")
            return {"FINISHED"}

        state = {"done": False, "error": ""}
        self._state = state

        def job():
            try:
                cli.WORKER.load(settings, target=target)
            except Exception as exc:
                state["error"] = str(exc)
            finally:
                state["done"] = True

        threading.Thread(target=job, daemon=True).start()
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.2, window=context.window)
        wm.modal_handler_add(self)
        _redraw(context)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        state = self._state or {}
        if not state.get("done"):
            _redraw(context)
            return {"PASS_THROUGH"}
        if self._timer is not None:
            try:
                context.window_manager.event_timer_remove(self._timer)
            except (RuntimeError, ValueError):
                pass
            self._timer = None
        self._state = None
        _redraw(context)
        if state.get("error"):
            self.report({"ERROR"}, state["error"])
            return {"CANCELLED"}
        self.report({"INFO"}, f"{self.target} models loaded into the worker")
        return {"FINISHED"}


class SAM3D_OT_unload_worker(bpy.types.Operator):
    bl_idname = "sam3d.unload_worker"
    bl_label = "Unload Models"
    bl_description = (
        "Free the chosen models from the running worker without stopping it, "
        "releasing their VRAM/RAM immediately"
    )
    bl_options = {"REGISTER"}

    target: bpy.props.EnumProperty(
        name="Target",
        description="Which models to free from the worker",
        items=(
            ("BODY", "Body", "Free the SAM 3D Body (ViT-H) model"),
            ("FACE", "Face", "Free the face landmarker"),
            ("ALL", "All", "Free both models"),
        ),
        default="ALL",
    )

    @classmethod
    def poll(cls, context):
        return cli.WORKER.running and not cli.WORKER.busy

    def execute(self, context):
        try:
            cli.WORKER.unload(self.target.lower())
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"{self.target} models unloaded from the worker")
        return {"FINISHED"}


class SAM3D_OT_worker_stop(bpy.types.Operator):
    bl_idname = "sam3d.worker_stop"
    bl_label = "Stop Worker"
    bl_description = (
        "Stop the persistent worker and release the model memory. "
        "The next run loads the models again"
    )
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return cli.WORKER.running and not cli.WORKER.busy

    def execute(self, context):
        cli.WORKER.stop()
        self.report({"INFO"}, "Worker stopped. The models will reload on the next run")
        return {"FINISHED"}


class SAM3D_OT_clear_image(bpy.types.Operator):
    """Clear the selected reference image."""

    bl_idname = "sam3d.clear_image"
    bl_label = "Clear Image"
    bl_description = "Clear the current reference image and preview"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = getattr(context.scene, "sam3d_pose", None)
        if settings is not None:
            settings.image_path = ""
        return {"FINISHED"}


class SAM3D_OT_select_image(bpy.types.Operator):
    """Picks the reference image with a filtered file browser."""

    bl_idname = "sam3d.select_image"
    bl_label = "Browse"
    bl_description = (
        "Pick a reference image (JPEG, PNG, BMP, Targa, Netpbm, WebP, TIFF, "
        "OpenEXR or Radiance HDR)"
    )
    bl_options = {"REGISTER"}

    filepath: bpy.props.StringProperty(subtype="FILE_PATH")
    filter_glob: bpy.props.StringProperty(
        default=IMAGE_FILTER_GLOB,
        options={"HIDDEN"},
    )
    filter_image: bpy.props.BoolProperty(default=True, options={"HIDDEN"})
    filter_folder: bpy.props.BoolProperty(default=True, options={"HIDDEN"})

    def invoke(self, context, event):
        current = getattr(context.scene.sam3d_pose, "image_path", "") or ""
        if current and not self.filepath:
            self.filepath = current

        params = context.window_manager.fileselect_add(self)
        # The browser keeps its own filter state; set it so that only the
        # formats the engine can decode are shown.
        for name, value in (
            ("use_filter", True),
            ("use_filter_image", True),
            ("use_filter_folder", True),
            ("filter_glob", IMAGE_FILTER_GLOB),
        ):
            try:
                setattr(params, name, value)
            except (AttributeError, TypeError):
                pass
        return {"RUNNING_MODAL"}

    def draw_file_selector(self, context):
        """The extra panel of the file browser."""
        layout = self.layout
        layout.label(text="Reference image")
        layout.prop(self, "filepath", text="")

    def execute(self, context):
        path = bpy.path.abspath(self.filepath or "")
        if not path or not os.path.isfile(path):
            self.report({"ERROR"}, "Choose an existing image")
            return {"CANCELLED"}
        context.scene.sam3d_pose.image_path = path
        return {"FINISHED"}


MAP_FILE_FILTER = "*.json"


def _maps_dir(create: bool = False) -> str:
    folder = os.path.join(os.path.dirname(os.path.realpath(__file__)), "maps")
    if create:
        os.makedirs(folder, exist_ok=True)
    return folder


def _safe_map_filename(prefix: str, obj_name: str) -> str:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in (obj_name or "").strip())
    safe = safe.strip("_")
    return f"{prefix}_{safe}.json" if safe else f"{prefix}.json"


def _resolve_map_text(path: str, fallback: str) -> str:
    resolved = bpy.path.abspath(path or "") if path else ""
    if resolved and os.path.isfile(resolved):
        try:
            with open(resolved, "r", encoding="utf-8") as handle:
                return handle.read()
        except OSError as exc:
            raise ValueError(f"Cannot read map file {resolved}: {exc}") from exc
    return fallback


class SAM3D_OT_clear_map(bpy.types.Operator):
    """Clear the selected custom bone or shape key map."""

    bl_idname = "sam3d.clear_map"
    bl_label = "Clear Map"
    bl_description = "Clear the current custom map"
    bl_options = {"REGISTER", "UNDO"}

    target: bpy.props.EnumProperty(
        name="Map",
        items=(
            ("bone", "Bone map", "The bone map of the target rig"),
            ("shape", "Shape key map", "The shape key map of the face mesh"),
        ),
        default="bone",
    )

    def execute(self, context):
        settings = context.scene.sam3d_pose
        if self.target == "bone":
            settings.custom_bone_map_path = ""
            settings.custom_bone_map = ""
        else:
            settings.custom_face_map_path = ""
            settings.custom_face_map = ""
        return {"FINISHED"}


class SAM3D_OT_open_map_file(bpy.types.Operator):
    """Open the active custom map JSON file in the system editor."""

    bl_idname = "sam3d.open_map_file"
    bl_label = "Edit File"
    bl_description = "Open the JSON map file in your text editor"
    bl_options = {"REGISTER"}

    target: bpy.props.EnumProperty(
        name="Map",
        items=(
            ("bone", "Bone map", "The bone map of the target rig"),
            ("shape", "Shape key map", "The shape key map of the face mesh"),
        ),
        default="bone",
    )

    def execute(self, context):
        settings = context.scene.sam3d_pose
        raw = (
            settings.custom_bone_map_path
            if self.target == "bone"
            else settings.custom_face_map_path
        ) or ""
        path = bpy.path.abspath(raw) if raw else ""
        if not path or not os.path.isfile(path):
            self.report({"ERROR"}, "No map file found on disk. Create a template or open a file first")
            return {"CANCELLED"}
        try:
            bpy.ops.wm.path_open(filepath=path)
        except (RuntimeError, TypeError) as exc:
            self.report({"ERROR"}, "Cannot open the map file: " + str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class SAM3D_OT_delete_map_file(bpy.types.Operator):
    """Permanently delete the active custom map JSON file after confirmation."""

    bl_idname = "sam3d.delete_map_file"
    bl_label = "Delete Map File?"
    bl_description = "Delete the active JSON map file from disk"
    bl_options = {"REGISTER"}

    target: bpy.props.EnumProperty(
        name="Map",
        items=(
            ("bone", "Bone map", "The bone map of the target rig"),
            ("shape", "Shape key map", "The shape key map of the face mesh"),
        ),
        default="bone",
    )

    @classmethod
    def poll(cls, context):
        settings = getattr(context.scene, "sam3d_pose", None)
        if settings is None:
            return False
        for raw in (settings.custom_bone_map_path, settings.custom_face_map_path):
            path = bpy.path.abspath(raw) if raw else ""
            if path and os.path.isfile(path):
                return True
        return False

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def draw(self, context):
        settings = context.scene.sam3d_pose
        raw = (
            settings.custom_bone_map_path
            if self.target == "bone"
            else settings.custom_face_map_path
        ) or ""
        path = bpy.path.abspath(raw) if raw else ""
        name = os.path.basename(path)
        col = self.layout.column()
        col.alert = True
        col.label(text=f"Are you sure you want to delete {name}?", icon="ERROR")
        sub = self.layout.row()
        sub.enabled = False
        sub.label(text="This removes the file from disk.")

    def execute(self, context):
        settings = context.scene.sam3d_pose
        raw = (
            settings.custom_bone_map_path
            if self.target == "bone"
            else settings.custom_face_map_path
        ) or ""
        path = bpy.path.abspath(raw) if raw else ""
        if not path or not os.path.isfile(path):
            self.report({"WARNING"}, "Map file was not found on disk")
            return {"CANCELLED"}
        name = os.path.basename(path)
        try:
            os.unlink(path)
        except OSError as exc:
            self.report({"ERROR"}, f"Could not delete {name}: {exc}")
            return {"CANCELLED"}
        if self.target == "bone":
            settings.custom_bone_map_path = ""
            settings.custom_bone_map = ""
        else:
            settings.custom_face_map_path = ""
            settings.custom_face_map = ""
        self.report({"INFO"}, f"Deleted {name}")
        return {"FINISHED"}


class SAM3D_OT_select_map_file(bpy.types.Operator):
    """Picks a JSON file with a bone map or a shape key map."""

    bl_idname = "sam3d.select_map_file"
    bl_label = "Open Map"
    bl_description = (
        "Pick a JSON file with the map. The file browser only shows JSON files"
    )
    bl_options = {"REGISTER"}

    target: bpy.props.EnumProperty(
        name="Map",
        description="Which map the file is loaded into",
        items=(
            ("bone", "Bone map", "The bone map of the target rig"),
            ("shape", "Shape key map", "The shape key map of the face mesh"),
        ),
        default="bone",
    )

    filepath: bpy.props.StringProperty(subtype="FILE_PATH")
    filter_glob: bpy.props.StringProperty(default=MAP_FILE_FILTER, options={"HIDDEN"})
    filter_folder: bpy.props.BoolProperty(default=True, options={"HIDDEN"})

    def invoke(self, context, event):
        settings = context.scene.sam3d_pose
        current_path = (
            settings.custom_bone_map_path
            if self.target == "bone"
            else settings.custom_face_map_path
        ) or ""
        if not self.filepath:
            if current_path and os.path.isfile(bpy.path.abspath(current_path)):
                self.filepath = bpy.path.abspath(current_path)
            else:
                self.filepath = _maps_dir(create=True) + os.sep

        params = context.window_manager.fileselect_add(self)
        for name, value in (
            ("use_filter", True),
            ("use_filter_image", False),
            ("use_filter_folder", True),
            ("filter_glob", MAP_FILE_FILTER),
        ):
            try:
                setattr(params, name, value)
            except (AttributeError, TypeError):
                pass
        return {"RUNNING_MODAL"}

    def draw_file_selector(self, context):
        """The extra panel of the file browser."""
        layout = self.layout
        layout.label(
            text="Bone map" if self.target == "bone" else "Shape key map"
        )
        layout.prop(self, "filepath", text="")

    def execute(self, context):
        path = bpy.path.abspath(self.filepath or "")
        if not path or not os.path.isfile(path):
            self.report({"ERROR"}, "Choose an existing JSON file")
            return {"CANCELLED"}

        try:
            if os.path.getsize(path) > 5 * 1024 * 1024:
                self.report({"ERROR"}, "Map file is too large (> 5 MB)")
                return {"CANCELLED"}
            with open(path, "r", encoding="utf-8") as handle:
                text = handle.read()
            data = json.loads(text)
        except (OSError, ValueError) as exc:
            self.report({"ERROR"}, f"Cannot read the map file: {exc}")
            return {"CANCELLED"}

        if not isinstance(data, dict):
            self.report({"ERROR"}, "The map file must hold a JSON object")
            return {"CANCELLED"}

        settings = context.scene.sam3d_pose
        if self.target == "bone":
            settings.custom_bone_map_path = path
            settings.custom_bone_map = text
        else:
            settings.custom_face_map_path = path
            settings.custom_face_map = text
        self.report({"INFO"}, "Map loaded from " + path)
        return {"FINISHED"}


def _show_text_block(context, text) -> bool:
    """Shows a text block in the text editor of the current window."""
    window = getattr(context, "window", None)
    screen = getattr(window, "screen", None)
    for area in getattr(screen, "areas", ()) or ():
        if area.type != "TEXT_EDITOR":
            continue
        space = getattr(area, "spaces", None)
        active = getattr(space, "active", None)
        if active is None:
            continue
        active.text = text
        area.tag_redraw()
        return True
    return False


def _write_text_block(name: str, content: str):
    """Creates or replaces a text datablock and returns it."""
    text = bpy.data.texts.get(name)
    if text is None:
        text = bpy.data.texts.new(name)
    text.clear()
    text.write(content)
    return text


def _target_armature(context):
    """The armature the pose is applied to, or None."""
    settings = getattr(context.scene, "sam3d_pose", None)
    armature = getattr(settings, "armature", None) if settings is not None else None
    if armature is not None and getattr(armature, "type", "") == "ARMATURE":
        return armature
    active = getattr(context, "active_object", None)
    if active is not None and getattr(active, "type", "") == "ARMATURE":
        return active
    return None


def _target_mesh(context):
    """The mesh that carries the face shape keys, or None."""
    settings = getattr(context.scene, "sam3d_pose", None)
    if settings is None:
        return None
    mesh = settings.face_mesh
    if mesh is not None and getattr(mesh, "type", "") == "MESH":
        return mesh
    mesh = face_applier.find_mesh(settings.armature)
    if mesh is not None and getattr(mesh, "type", "") == "MESH":
        return mesh
    active = getattr(context, "active_object", None)
    if active is not None and getattr(active, "type", "") == "MESH":
        return active
    return None


def _shape_key_lookup(settings, mesh) -> dict:
    """The ARKit -> shape key lookup of `mesh`, including a custom map.

    The lookup is cached against the mesh name and the map's path, mtime and
    text so that the face panel, which calls this on every redraw, does not
    rebuild the alias table and rescan the shape key blocks each frame.
    """
    if mesh is None or getattr(mesh, "type", "") != "MESH":
        return {}

    map_path = getattr(settings, "custom_face_map_path", "")
    face_map_text = _resolve_map_text(
        map_path,
        getattr(settings, "custom_face_map", ""),
    )

    resolved = bpy.path.abspath(map_path or "") if map_path else ""
    try:
        mtime = (
            os.path.getmtime(resolved)
            if resolved and os.path.isfile(resolved)
            else None
        )
    except OSError:
        mtime = None

    key = (mesh.name, map_path, mtime, face_map_text)
    cached = _SHAPE_KEY_LOOKUP_CACHE.get(key)
    if cached is not None:
        return cached

    lookup = face_applier.build_key_lookup(mesh, face_map_text)
    _SHAPE_KEY_LOOKUP_CACHE.clear()
    _SHAPE_KEY_LOOKUP_CACHE[key] = lookup
    return lookup


def face_mode_warning(context, settings) -> str:
    """A UI warning for a target that cannot receive the face.

    The message is empty when the active target is usable.
    """
    mesh = _target_mesh(context)
    if mesh is None or getattr(mesh, "type", "") != "MESH":
        return "Choose the mesh that carries the ARKit shape keys."

    try:
        lookup = _shape_key_lookup(settings, mesh)
    except ValueError as exc:
        return f"The custom shape key map cannot be read: {exc}"

    if not any(
        lookup.get(name) is not None
        for name in face_applier.BLENDSHAPE_NAMES
        if name != "_neutral"
    ):
        return (
            "The Target Mesh has no matching shape keys. Pick a mesh with "
            "ARKit shape keys."
        )
    return ""


def _apply_face_result(context, settings, face_result: dict) -> dict:
    """Applies one cached face entry to the active mesh and returns the report."""
    scores = face_applier.scores_from_result(face_result or {})
    if not scores:
        raise ValueError("The cached estimation holds no blendshape scores")
    mesh = _target_mesh(context)
    if mesh is None or getattr(mesh, "type", "") != "MESH":
        raise ValueError("Choose the mesh that carries the ARKit shape keys")
    face_map_text = _resolve_map_text(
        settings.custom_face_map_path,
        settings.custom_face_map,
    )
    report = face_applier.apply_blendshapes(
        mesh,
        scores,
        face_map_text,
        keyframe=bool(getattr(settings, "insert_keyframe", False)),
        frame=context.scene.frame_current,
        strength=float(getattr(settings, "face_strength", 1.0)),
    )
    if not report.get("matched"):
        raise ValueError(
            "The Target Mesh has no shape keys that match the ARKit names"
        )
    return report


def _reset_face_target(context, settings) -> int:
    """Clears the active face mesh and returns the number of cleared keys."""
    mesh = _target_mesh(context)
    if mesh is None or getattr(mesh, "type", "") != "MESH":
        raise ValueError("Choose the mesh that carries the ARKit shape keys")
    return face_applier.reset_blendshapes(mesh)


def _sanitize_map_filename(raw: str, fallback: str) -> str:
    name = os.path.basename((raw or "").strip())
    if name.lower().endswith(".json"):
        name = name[:-5]
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name).strip("._")
    if not safe:
        return fallback
    return f"{safe}.json"


def _apply_map_template(
    context,
    operator,
    *,
    prop_name: str,
    path_prop_name: str,
    text_name: str,
    filename: str,
    template: dict,
    label: str,
) -> None:
    content = json.dumps(template, indent=2, sort_keys=False) + chr(10)
    try:
        filepath = os.path.join(_maps_dir(create=True), filename)
        with open(filepath, "w", encoding="utf-8") as handle:
            handle.write(content)
    except OSError as exc:
        operator.report({"ERROR"}, f"Cannot write the {label.lower()} file: {exc}")
        return

    settings = context.scene.sam3d_pose
    setattr(settings, path_prop_name, filepath)
    setattr(settings, prop_name, content)
    text = _write_text_block(text_name, content)
    if _show_text_block(context, text):
        operator.report({"INFO"}, f"{label} template saved to {filename} and opened in text editor")
    else:
        operator.report({"INFO"}, f"{label} template saved to {filepath}")


class SAM3D_OT_new_bone_map(bpy.types.Operator):
    """Creates a bone map template file from the bones of the target rig."""

    bl_idname = "sam3d.new_bone_map"
    bl_label = "New Bone Map Template"
    bl_description = (
        "Create a bone map template JSON file in the addon maps folder"
    )
    bl_options = {"REGISTER"}

    filename: bpy.props.StringProperty(
        name="File Name",
        description="Name of the JSON file to create in the maps folder",
        default="",
    )

    @classmethod
    def poll(cls, context):
        return _target_armature(context) is not None

    def invoke(self, context, event):
        armature = _target_armature(context)
        if armature is None:
            self.report({"ERROR"}, "Choose an armature")
            return {"CANCELLED"}
        self.filename = _safe_map_filename("bone_map", armature.name)
        return context.window_manager.invoke_props_dialog(self)

    def draw(self, context):
        col = self.layout.column()
        col.scale_y = 1.3
        col.prop(self, "filename", text="File Name")
        candidate = _sanitize_map_filename(self.filename, "bone_map.json")
        if os.path.isfile(os.path.join(_maps_dir(create=False), candidate)):
            warn = self.layout.row()
            warn.alert = True
            warn.label(text=f"{candidate} exists and will be overwritten", icon="ERROR")

    def execute(self, context):
        armature = _target_armature(context)
        if armature is None:
            self.report({"ERROR"}, "Choose an armature")
            return {"CANCELLED"}

        settings = context.scene.sam3d_pose
        preset = settings.rig_preset

        default_name = _safe_map_filename("bone_map", armature.name)
        chosen = _sanitize_map_filename(self.filename, default_name)

        target_bones = [bone.name for bone in armature.pose.bones]
        template = rigs.suggest_bone_map(target_bones, preset)
        _apply_map_template(
            context,
            self,
            prop_name="custom_bone_map",
            path_prop_name="custom_bone_map_path",
            text_name="sam3d_bone_map.json",
            filename=chosen,
            template=template,
            label="Bone map",
        )
        return {"FINISHED"}


class SAM3D_OT_new_face_map(bpy.types.Operator):
    """Creates a shape key map template file from the shape keys of the mesh."""

    bl_idname = "sam3d.new_face_map"
    bl_label = "New Shape Key Map Template"
    bl_description = (
        "Create a shape key map template JSON file in the addon maps folder"
    )
    bl_options = {"REGISTER"}

    filename: bpy.props.StringProperty(
        name="File Name",
        description="Name of the JSON file to create in the maps folder",
        default="",
    )

    @classmethod
    def poll(cls, context):
        return _target_mesh(context) is not None

    def invoke(self, context, event):
        mesh = _target_mesh(context)
        if mesh is None:
            self.report({"ERROR"}, "Choose the mesh that carries the face shape keys")
            return {"CANCELLED"}
        self.filename = _safe_map_filename("shape_key_map", mesh.name)
        return context.window_manager.invoke_props_dialog(self)

    def draw(self, context):
        col = self.layout.column()
        col.scale_y = 1.3
        col.prop(self, "filename", text="File Name")
        candidate = _sanitize_map_filename(self.filename, "shape_key_map.json")
        if os.path.isfile(os.path.join(_maps_dir(create=False), candidate)):
            warn = self.layout.row()
            warn.alert = True
            warn.label(text=f"{candidate} exists and will be overwritten", icon="ERROR")

    def execute(self, context):
        mesh = _target_mesh(context)
        if mesh is None:
            self.report({"ERROR"}, "Choose the mesh that carries the face shape keys")
            return {"CANCELLED"}

        default_name = _safe_map_filename("shape_key_map", mesh.name)
        chosen = _sanitize_map_filename(self.filename, default_name)

        _apply_map_template(
            context,
            self,
            prop_name="custom_face_map",
            path_prop_name="custom_face_map_path",
            text_name="sam3d_shape_key_map.json",
            filename=chosen,
            template=face_applier.suggest_shape_key_map(mesh),
            label="Shape key map",
        )
        return {"FINISHED"}


def _timing_text(timing: dict) -> str:
    """The one line timing summary of an engine run."""
    if not timing:
        return ""
    return (
        f"{timing.get('total', 0.0):.0f} ms total "
        f"(backbone {timing.get('backbone', 0.0):.0f} ms)"
    )

def _inference_job(
    *,
    worker_settings,
    runner,
    image,
    bbox,
    bundle,
    manifest,
    detector,
    hands,
    mask_offscreen,
    generation=None,
    det_score=None,
    det_nms=None,
    max_people=None,
):
    """Builds the callable that runs the inference off the main thread.

    The persistent worker is preferred; a binary without ``--worker`` falls
    back to the one-shot command, which writes its JSON into a temporary
    folder that is removed again as soon as the documents were read.

    `image` is the file the engine reads.  It is usually the reference
    image, but a format the engine cannot decode was converted to a PNG on
    the main thread before the thread was started; that temporary file is
    removed as soon as the engine is done with it.
    """

    def job():
        try:
            try:
                response = cli.WORKER.infer(
                    worker_settings,
                    image=image,
                    bbox=bbox,
                    mask_offscreen=mask_offscreen,
                    generation=generation,
                )
            except cli.WorkerUnsupported:
                pass
            else:
                return {
                    "output": response.get("result") or {},
                    "pose": response.get("pose") or {},
                    "timing": response.get("timing_ms") or {},
                }, "worker"

            work_dir = tempfile.mkdtemp(prefix="sam3d_pose_")
            try:
                result = runner.infer(
                    image=image,
                    output_path=os.path.join(work_dir, "output.json"),
                    pose_path=os.path.join(work_dir, "pose.json"),
                    bundle=bundle,
                    manifest=manifest,
                    detector_manifest=detector if bbox is None else "",
                    bbox=bbox,
                    hands=hands,
                    mask_offscreen=mask_offscreen,
                    det_score=det_score,
                    det_nms=det_nms,
                    max_people=max_people,
                )
            finally:
                shutil.rmtree(work_dir, ignore_errors=True)
            return result, "cli"
        finally:
            # The converted PNG is not needed anymore.
            image_conversion.release(image)

    return job


def _run_inference_job(job, state: dict) -> None:
    """Runs the inference and stores the outcome in `state`."""
    try:
        result, source = job()
        state["result"] = result
        state["source"] = source
    except cli.WorkerCancelled:
        state["cancelled"] = True
    except Exception as exc:  # noqa: BLE001 - reported through the operator
        state["error"] = str(exc)
    finally:
        state["done"] = True


class SAM3D_OT_estimate_pose(bpy.types.Operator):
    """Estimates the pose in the reference image without touching the rig.

    The inference runs on a worker thread, so Blender stays responsive while
    the models work; a timer polls the result and the panel offers a cancel
    button.  The outcome is cached - the armature is only touched when the
    artist presses Apply Pose.
    """

    bl_idname = "sam3d.estimate_pose"
    bl_label = "Estimate Pose"
    bl_description = (
        "Run SAM 3D Body on the reference image and cache the result. "
        "The armature is not touched until Apply Pose"
    )
    bl_options = {"REGISTER"}

    _timer = None
    _state = None
    _cancel_requested = False
    _start_time = 0.0

    @classmethod
    def poll(cls, context):
        if _any_active_job() or cli.WORKER.busy:
            return False
        settings = getattr(context.scene, "sam3d_pose", None)
        if settings is None:
            return False
        return bool((settings.image_path or "").strip())

    def invoke(self, context, event):
        return self._start(context)

    def execute(self, context):
        return self._start(context)

    def _start(self, context):
        if getattr(context, "window", None) is None:
            self.report(
                {"ERROR"},
                "The estimation needs a Blender window. It cannot run in the "
                "background",
            )
            return {"CANCELLED"}

        settings = context.scene.sam3d_pose
        prefs = _preferences(context)
        if prefs is None:
            self.report(
                {"ERROR"},
                "The extension preferences are not available. Reopen the "
                "extension in Preferences > Add-ons",
            )
            return {"CANCELLED"}

        image = bpy.path.abspath(settings.image_path or "")
        if not image or not os.path.isfile(image):
            self.report({"ERROR"}, "Choose an existing reference image")
            return {"CANCELLED"}

        runner = cli.Sam3dCli.from_preferences(prefs)
        if not os.path.isfile(runner.executable):
            self.report({"ERROR"}, "Binary not found: " + runner.executable)
            return {"CANCELLED"}

        bundle, manifest, detector, _face_models = cli.model_paths(
            cli.models_dir(prefs)
        )
        if not os.path.isdir(bundle):
            self.report({"ERROR"}, "Model bundle missing: " + bundle)
            return {"CANCELLED"}

        bbox = None
        if settings.use_manual_bbox:
            box = settings.bbox
            if box[2] <= box[0] or box[3] <= box[1]:
                self.report({"ERROR"}, "Manual box needs x2 > x1 and y2 > y1")
                return {"CANCELLED"}
            bbox = tuple(float(v) for v in box)

        try:
            worker_settings = cli.worker_settings(prefs, scene_settings=settings)
        except Exception as exc:  # noqa: BLE001 - report anything the user can fix
            self.report({"ERROR"}, "Cannot start the engine: " + str(exc))
            return {"CANCELLED"}

        # A format the engine cannot decode is converted here, on the main
        # thread: the conversion needs Blender and the worker thread must
        # not touch bpy.  The scene keeps the original file.
        try:
            inference_image = image_conversion.convert_if_needed(image)
        except image_conversion.ConversionError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        state = {
            "done": False,
            "error": "",
            "cancelled": False,
            "result": None,
            "source": "",
            "image": image,
            "inference_image": inference_image,
        }
        self._state = state
        self._cancel_requested = False

        def cancel():
            state["cancelled"] = True
            cli.WORKER.cancel()

        _ACTIVE_JOBS["pose"] = {"state": state, "cancel": cancel}

        # The generation is captured before the thread starts, so a cancel
        # that arrives before the worker even sees the request is not lost.
        generation = cli.WORKER.generation()

        job = _inference_job(
            worker_settings=worker_settings,
            runner=runner,
            image=inference_image,
            bbox=bbox,
            bundle=bundle,
            manifest=manifest,
            detector=detector,
            hands=bool(settings.hands),
            mask_offscreen=bool(settings.mask_offscreen),
            generation=generation,
            det_score=float(settings.det_score),
            det_nms=float(settings.det_nms),
            max_people=int(settings.max_people),
        )
        threading.Thread(
            target=_run_inference_job, args=(job, state), daemon=True
        ).start()

        self._start_time = time.monotonic()
        phase = "Loading models..." if not cli.WORKER.running else "Running inference..."
        settings.estimate_running = True
        settings.estimate_status = f"{phase} (0.0s)"
        window_manager = context.window_manager
        self._timer = window_manager.event_timer_add(0.2, window=context.window)
        window_manager.modal_handler_add(self)
        _redraw(context)
        return {"RUNNING_MODAL"}

    def request_cancel(self) -> None:
        """Stops the running inference and releases the worker."""
        state = self._state or {}
        state["cancelled"] = True
        self._cancel_requested = True
        if (job := _active_job("pose")) is not None:
            job["cancel"]()
        else:
            cli.WORKER.cancel()

    def modal(self, context, event):
        state = self._state or {}
        settings = context.scene.sam3d_pose

        if event.type == "ESC":
            if self._cancel_requested:
                # A second ESC leaves the modal; the thread finishes in the
                # background and its result is discarded.
                self._finish(context)
                settings.estimate_running = False
                settings.estimate_status = "Cancelled"
                _redraw(context)
                self.report({"WARNING"}, "The estimation was cancelled")
                return {"CANCELLED"}
            self.request_cancel()
            settings.estimate_status = "Cancelling..."
            self.report({"INFO"}, "Cancelling the estimation...")
            return {"RUNNING_MODAL"}

        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        if not state.get("done"):
            if not self._cancel_requested:
                elapsed = time.monotonic() - self._start_time
                phase = "Loading models..." if not cli.WORKER.running else "Running inference..."
                settings.estimate_status = f"{phase} ({elapsed:.1f}s)"
                _redraw(context)
            return {"PASS_THROUGH"}

        # The worker thread has finished; its outcome is now final.
        self._finish(context)
        settings.estimate_running = False

        if state.get("cancelled"):
            settings.estimate_status = "Cancelled"
            _redraw(context)
            self.report({"WARNING"}, "The estimation was cancelled")
            return {"CANCELLED"}

        if state.get("error"):
            settings.estimate_status = "Failed"
            _redraw(context)
            self.report({"ERROR"}, state["error"])
            return {"CANCELLED"}

        result = state.get("result") or {}
        image = state.get("image") or ""

        # The artist may have picked another image while the models worked;
        # the result belongs to the old one and must not be cached.
        if bpy.path.abspath(settings.image_path or "") != image:
            settings.estimate_status = "The reference image changed"
            _redraw(context)
            self.report(
                {"WARNING"},
                "The reference image changed while estimating. The result "
                "was discarded",
            )
            return {"CANCELLED"}

        pose = result.get("pose") or {}
        people = pose.get("people") or ([pose] if pose else [])
        if not people:
            settings.estimate_status = "No person found"
            _redraw(context)
            self.report({"ERROR"}, "The engine did not find a person in the image")
            return {"CANCELLED"}

        cache = estimation.store(result, image)
        settings.estimate_source = image
        settings.last_timing = _timing_text(result.get("timing") or {})
        previews.set_estimation(cache, settings.show_overlay)
        settings.estimate_status = "Estimated, now you can Apply Pose"
        _redraw(context)
        self.report({"INFO"}, "The pose was estimated, now you can Apply Pose")
        return {"FINISHED"}

    def _finish(self, context) -> None:
        """Leaves the modal state; the timer is the only thing to release."""
        window_manager = context.window_manager
        if self._timer is not None:
            try:
                window_manager.event_timer_remove(self._timer)
            except (RuntimeError, ValueError):
                pass
            self._timer = None


class SAM3D_OT_cancel_estimate(bpy.types.Operator):
    """Stops an estimation that is still running."""

    bl_idname = "sam3d.cancel_estimate"
    bl_label = "Cancel"
    bl_description = "Stop the running estimation and release the worker"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return _active_job("pose") is not None

    def execute(self, context):
        job = _active_job("pose")
        if job is None:
            self.report({"INFO"}, "Nothing is running")
            return {"CANCELLED"}
        job["cancel"]()
        settings = getattr(context.scene, "sam3d_pose", None)
        if settings is not None:
            settings.estimate_status = "Cancelling..."
        self.report({"INFO"}, "Cancelling the estimation...")
        return {"FINISHED"}


class SAM3D_OT_apply_pose(bpy.types.Operator):
    """Puts the cached estimation on the selected armature.

    The pose is not recomputed: the cached result of the last Estimate Pose
    run is applied, so the artist can try another rig without running the
    model again.
    """

    bl_idname = "sam3d.apply_pose"
    bl_label = "Apply Pose"
    bl_description = "Apply the cached estimation to the selected armature"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return estimation.get() is not None

    def execute(self, context):
        settings = context.scene.sam3d_pose
        cache = estimation.get()
        if cache is None:
            self.report({"ERROR"}, "Estimate the pose first")
            return {"CANCELLED"}

        armature = settings.armature
        if armature is None or armature.type != "ARMATURE":
            self.report({"ERROR"}, "Choose an armature object")
            return {"CANCELLED"}

        person = cache.person()
        if person is None:
            self.report({"ERROR"}, "The cached estimation holds no person")
            return {"CANCELLED"}

        target_bones = [bone.name for bone in armature.pose.bones]
        preset = settings.rig_preset

        try:
            bone_map_text = _resolve_map_text(
                settings.custom_bone_map_path,
                settings.custom_bone_map,
            )
            mapping = rigs.resolve(
                preset,
                rigs.SOURCE_BONES,
                target_bones,
                bone_map_text,
            )
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        if not mapping:
            self.report({"ERROR"}, "No bones could be mapped. Change the rig preset")
            return {"CANCELLED"}

        if preset == "rigify":
            # Rigify drives the limbs with IK by default and ignores the FK
            # controls while the IK is active.
            rigs.enable_fk(armature)

        # The deltas of the retargeter are relative to the rest orientation
        # of the source bones.  A target rig that does not rest in the same
        # pose as the source rig - a Rigify human in the T-pose - uses the
        # source rig's bone directions, while the target rig keeps its own
        # roll convention.  The source data predicts the posed chord of every
        # chain, so a control that stands for several source bones follows the
        # whole chain.  A custom map targets a rig of unknown origin, so it is
        # driven by its own rest pose.
        if preset == "rigify":
            source_rig = rigs.source_rig_data()
        else:
            source_rig = None

        # The applier writes the pose bones directly; it does not need the
        # armature to be active, selected or in POSE mode.  Only edit mode
        # blocks the pose data, and that state is restored afterwards.
        restore_mode = None
        if context.object is armature and context.object.mode == "EDIT":
            try:
                bpy.ops.object.mode_set(mode="OBJECT")
                restore_mode = "EDIT"
            except RuntimeError:
                pass

        try:
            started = time.perf_counter()
            applied = pose_applier.apply_pose(
                armature,
                person,
                mapping,
                settings.apply_root_height,
                source_rig=source_rig,
                flatten_hands_to_floor=settings.flatten_hands_to_floor,
                flatten_feet_to_floor=settings.flatten_feet_to_floor,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            print(
                f"sam3d: apply_pose {elapsed_ms:.2f} ms "
                f"({applied} bones, {armature.name})"
            )
        except Exception as exc:  # noqa: BLE001 - report anything the user can fix
            self.report({"ERROR"}, "Pose application failed: " + str(exc))
            return {"CANCELLED"}
        finally:
            if restore_mode is not None:
                try:
                    bpy.ops.object.mode_set(mode=restore_mode)
                except RuntimeError:
                    pass

        if settings.insert_keyframe:
            frame = context.scene.frame_current
            # A source bone can drive more than one control, so the driven
            # bones are collected first.
            driven = set()
            for targets in mapping.values():
                if isinstance(targets, str):
                    driven.add(targets)
                else:
                    driven.update(targets)
            for pose_bone in armature.pose.bones:
                if pose_bone.name in driven:
                    pose_bone.keyframe_insert("rotation_quaternion", frame=frame)

        provider = cache.output.get("active_provider", "?")
        settings.last_result = f"applied {applied} bones via {provider}"
        self.report({"INFO"}, settings.last_result)
        return {"FINISHED"}


def _face_job(
    worker_settings,
    runner,
    image: str,
    face_models: str,
    generation=None,
):
    """Builds the callable that runs the face pipeline off the main thread.

    The persistent worker is preferred: it loads the face landmarker sessions
    once and keeps them resident across Estimate Face clicks.  A binary that
    predates the ``face`` worker op falls back to the one-shot command, whose
    JSON is written into a temporary folder.  The converted reference image
    is released when either path is done with it.
    """

    def job():
        try:
            try:
                response = cli.WORKER.face(
                    worker_settings,
                    image=image,
                    generation=generation,
                )
            except cli.WorkerUnsupported:
                # Only a binary that predates the ``face`` worker op falls
                # back to the one-shot command, which is the reference
                # implementation.  A genuine worker failure is reported
                # instead of being masked by a second, equally failing run.
                pass
            else:
                data = response.get("result") or {}
                return {"faces": data.get("faces") or []}, "worker"

            work_dir = tempfile.mkdtemp(prefix="sam3d_face_")
            try:
                data = runner.face(image, os.path.join(work_dir, "face.json"), face_models)
                return {"faces": data.get("faces") or []}, "cli"
            finally:
                shutil.rmtree(work_dir, ignore_errors=True)
        finally:
            image_conversion.release(image)

    return job


class SAM3D_OT_estimate_face(bpy.types.Operator):
    """Estimates the face expression in the reference image.

    The pipeline runs on a worker thread, so Blender stays responsive while
    the models work; a timer polls the result and the panel offers a cancel
    button.  The outcome is cached - the mesh is only touched when the
    artist presses Apply Face.
    """

    bl_idname = "sam3d.estimate_face"
    bl_label = "Estimate Face"
    bl_description = (
        "Run the MediaPipe face pipeline on the reference image and cache the "
        "result. The mesh is not touched until Apply Face"
    )
    bl_options = {"REGISTER"}

    _timer = None
    _state = None
    _cancel_requested = False
    _start_time = 0.0
    _runner = None

    @classmethod
    def poll(cls, context):
        if _any_active_job() or cli.WORKER.busy:
            return False
        settings = getattr(context.scene, "sam3d_pose", None)
        if settings is None:
            return False
        return bool((settings.image_path or "").strip())

    def invoke(self, context, event):
        return self._start(context)

    def execute(self, context):
        return self._start(context)

    def _start(self, context):
        if getattr(context, "window", None) is None:
            self.report(
                {"ERROR"},
                "The estimation needs a Blender window. It cannot run in the "
                "background",
            )
            return {"CANCELLED"}

        settings = context.scene.sam3d_pose
        prefs = _preferences(context)
        if prefs is None:
            self.report(
                {"ERROR"},
                "The extension preferences are not available. Reopen the "
                "extension in Preferences > Add-ons",
            )
            return {"CANCELLED"}

        image = bpy.path.abspath(settings.image_path or "")
        if not image or not os.path.isfile(image):
            self.report({"ERROR"}, "Choose an existing reference image")
            return {"CANCELLED"}

        runner = cli.Sam3dCli.from_preferences(prefs)
        if not os.path.isfile(runner.executable):
            self.report({"ERROR"}, "Binary not found: " + runner.executable)
            return {"CANCELLED"}

        _bundle, _manifest, _detector, face_models = cli.model_paths(
            cli.models_dir(prefs)
        )
        if not os.path.isdir(face_models):
            self.report({"ERROR"}, "Face models missing: " + face_models)
            return {"CANCELLED"}

        try:
            worker_settings = cli.worker_settings(prefs, scene_settings=settings)
        except Exception as exc:  # noqa: BLE001 - report anything the user can fix
            self.report({"ERROR"}, "Cannot start the engine: " + str(exc))
            return {"CANCELLED"}

        # A format the engine cannot decode is converted here, on the main
        # thread: the conversion needs Blender and the worker thread must
        # not touch bpy.  The scene keeps the original file.
        try:
            inference_image = image_conversion.convert_if_needed(image)
        except image_conversion.ConversionError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        state = {
            "done": False,
            "error": "",
            "cancelled": False,
            "result": None,
            "source": "",
            "image": image,
            "inference_image": inference_image,
        }
        self._state = state
        self._cancel_requested = False
        self._runner = runner

        def cancel():
            state["cancelled"] = True
            # The worker path and the one-shot fallback each need their own
            # cancellation; stopping both is harmless when only one runs.
            cli.WORKER.cancel()
            runner.cancel()

        _ACTIVE_JOBS["face"] = {"state": state, "cancel": cancel}

        # Capture the generation before the thread starts, so a cancel that
        # arrives before the worker sees the request is not lost.
        generation = cli.WORKER.generation()

        job = _face_job(
            worker_settings,
            runner,
            inference_image,
            face_models,
            generation=generation,
        )
        threading.Thread(
            target=_run_inference_job, args=(job, state), daemon=True
        ).start()

        self._start_time = time.monotonic()
        phase = "Starting worker..." if not cli.WORKER.running else "Running face pipeline..."
        settings.face_estimate_running = True
        settings.face_estimate_status = f"{phase} (0.0s)"
        window_manager = context.window_manager
        self._timer = window_manager.event_timer_add(0.2, window=context.window)
        window_manager.modal_handler_add(self)
        _redraw(context)
        return {"RUNNING_MODAL"}

    def request_cancel(self) -> None:
        """Stops the running face pipeline."""
        state = self._state or {}
        state["cancelled"] = True
        self._cancel_requested = True
        if self._runner is not None:
            self._runner.cancel()

    def modal(self, context, event):
        state = self._state or {}
        settings = context.scene.sam3d_pose

        if event.type == "ESC":
            if self._cancel_requested:
                self._finish(context)
                settings.face_estimate_running = False
                settings.face_estimate_status = "Cancelled"
                _redraw(context)
                self.report({"WARNING"}, "The face estimation was cancelled")
                return {"CANCELLED"}
            self.request_cancel()
            settings.face_estimate_status = "Cancelling..."
            self.report({"INFO"}, "Cancelling the face estimation...")
            return {"RUNNING_MODAL"}

        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        if not state.get("done"):
            if not self._cancel_requested:
                elapsed = time.monotonic() - self._start_time
                phase = (
                    "Starting worker..."
                    if not cli.WORKER.running
                    else "Running face pipeline..."
                )
                settings.face_estimate_status = f"{phase} ({elapsed:.1f}s)"
                _redraw(context)
            return {"PASS_THROUGH"}

        self._finish(context)
        settings.face_estimate_running = False

        if state.get("cancelled"):
            settings.face_estimate_status = "Cancelled"
            _redraw(context)
            self.report({"WARNING"}, "The face estimation was cancelled")
            return {"CANCELLED"}

        if state.get("error"):
            settings.face_estimate_status = "Failed"
            _redraw(context)
            self.report({"ERROR"}, state["error"])
            return {"CANCELLED"}

        result = state.get("result") or {}
        image = state.get("image") or ""

        # The artist may have picked another image while the models worked;
        # the result belongs to the old one and must not be cached.
        if bpy.path.abspath(settings.image_path or "") != image:
            settings.face_estimate_status = "The reference image changed"
            _redraw(context)
            self.report(
                {"WARNING"},
                "The reference image changed while estimating. The result "
                "was discarded",
            )
            return {"CANCELLED"}

        faces = result.get("faces") or []
        if not faces:
            settings.face_estimate_status = "No face found"
            _redraw(context)
            self.report({"WARNING"}, "No face was detected in the reference image")
            return {"CANCELLED"}

        cache = estimation.store_face(result, image)
        settings.face_estimate_source = image
        previews.set_face(cache, settings.show_face_overlay)
        settings.face_estimate_status = "Estimated - press Apply Face"
        _redraw(context)
        self.report({"INFO"}, "The face was estimated. Press Apply Face")
        return {"FINISHED"}

    def _finish(self, context) -> None:
        """Leaves the modal state; the timer is the only thing to release."""
        window_manager = context.window_manager
        if self._timer is not None:
            try:
                window_manager.event_timer_remove(self._timer)
            except (RuntimeError, ValueError):
                pass
            self._timer = None


class SAM3D_OT_cancel_face_estimate(bpy.types.Operator):
    """Stops a face estimation that is still running."""

    bl_idname = "sam3d.cancel_face_estimate"
    bl_label = "Cancel"
    bl_description = "Stop the running face estimation"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return _active_job("face") is not None

    def execute(self, context):
        job = _active_job("face")
        if job is None:
            self.report({"INFO"}, "Nothing is running")
            return {"CANCELLED"}
        job["cancel"]()
        settings = getattr(context.scene, "sam3d_pose", None)
        if settings is not None:
            settings.face_estimate_status = "Cancelling..."
        self.report({"INFO"}, "Cancelling the face estimation...")
        return {"FINISHED"}


class SAM3D_OT_apply_face(bpy.types.Operator):
    """Puts the cached face estimation on the active face mesh.

    The pipeline is not run again: the cached result of the last Estimate
    Face run is applied, so another mesh or another mapping can be tried
    without repeating the inference.
    """

    bl_idname = "sam3d.apply_face"
    bl_label = "Apply Face"
    bl_description = "Apply the cached face estimation to the active face mesh"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return estimation.get_face() is not None

    def execute(self, context):
        settings = context.scene.sam3d_pose
        cache = estimation.get_face()
        if cache is None:
            self.report({"ERROR"}, "Estimate the face first")
            return {"CANCELLED"}

        try:
            report = _apply_face_result(context, settings, cache.face)
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        settings.last_face_result = (
            f"{report['matched']}/{len(face_applier.BLENDSHAPE_NAMES)} shape keys applied"
        )
        self.report({"INFO"}, settings.last_face_result)
        return {"FINISHED"}


class SAM3D_OT_reset_face(bpy.types.Operator):
    """Clears the face expression of the mesh again."""

    bl_idname = "sam3d.reset_face"
    bl_label = "Reset Face"
    bl_description = (
        "Set every shape key that a previous run drove back to zero and return "
        "Face Strength to 1.0. The cached estimation is kept, so Apply Face "
        "can put it back"
    )
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        settings = getattr(context.scene, "sam3d_pose", None)
        if settings is None:
            return False
        # Use the same resolution as Apply Face, so the button is enabled for
        # the active mesh fallback as well.
        mesh = _target_mesh(context)
        return mesh is not None and getattr(mesh, "type", "") == "MESH"

    def execute(self, context):
        settings = context.scene.sam3d_pose
        try:
            cleared = _reset_face_target(context, settings)
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        # A reset also returns the strength multiplier to its neutral value.
        settings.face_strength = 1.0
        settings.last_face_result = f"{cleared} shape keys cleared"
        self.report({"INFO"}, settings.last_face_result)
        return {"FINISHED"}


class SAM3D_OT_reset_pose(bpy.types.Operator):
    bl_idname = "sam3d.reset_pose"
    bl_label = "Reset pose"
    bl_description = (
        "Clear every pose bone back to the rest position. The cached "
        "estimation is kept, so Apply Pose can put it back"
    )
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode in {"OBJECT", "POSE"}

    def execute(self, context):
        settings = context.scene.sam3d_pose
        armature = settings.armature
        if armature is None or armature.type != "ARMATURE":
            self.report({"ERROR"}, "Choose an armature object")
            return {"CANCELLED"}

        _select_only(context, armature)
        pose_applier.reset_pose(armature)
        settings.last_result = "pose reset"
        self.report({"INFO"}, "Pose reset")
        return {"FINISHED"}
