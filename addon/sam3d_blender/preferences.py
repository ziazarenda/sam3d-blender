"""Extension preferences: where the sam3d-cli binary and the models live."""

from __future__ import annotations

import os

import bpy
from bpy.props import BoolProperty, EnumProperty, IntProperty, StringProperty

from . import cli
from .ui import BUTTON_SCALE_Y, INPUT_SCALE_Y, wrapped_labels


class SAM3D_AP_preferences(bpy.types.AddonPreferences):
    # Must be the *package* name, not this module's name: Blender keys the
    # add-on entry by the package ("sam3d_blender" when loaded from the
    # source tree, "bl_ext.<repo>.sam3d_blender" when installed as an
    # extension).  Using __name__ here silently leaves entry.preferences
    # unset, which made every operator report "open the preferences first".
    bl_idname = __package__

    repo_root: StringProperty(
        name="Repository root",
        subtype="DIR_PATH",
        description=(
            "The sam3d-blender folder that holds the models/ directory and the "
            "built sam3d-cli binary.  Use Auto-detect if you are not sure."
        ),
    )
    models_root: StringProperty(
        name="Models folder",
        subtype="DIR_PATH",
        description=(
            "Folder that holds sam3d-body-vith/, detectors/ and face-landmarker/. "
            "Leave empty to use the models/ folder of a detected checkout or the "
            "ones shipped with the extension"
        ),
    )
    executable: EnumProperty(
        name="Binary",
        description="Which build of sam3d-cli to run",
        items=(
            (
                "auto",
                "Automatic",
                "Use the engine bundled with the extension, then the checkout build",
            ),
            ("cuda", "build-cuda", "GPU build (CUDA) from the checkout"),
            ("cpu", "build", "CPU build from the checkout"),
            ("custom", "Custom", "Explicit path to the binary"),
        ),
        default="auto",
    )
    custom_executable: StringProperty(
        name="Custom binary",
        subtype="FILE_PATH",
        description="Path to sam3d-cli when the Binary setting is Custom",
    )
    provider: EnumProperty(
        name="Execution provider",
        description="Which ONNX Runtime execution provider to use",
        items=(
            (
                "auto",
                "Auto",
                "CUDA when the engine supports it and this machine has a GPU",
            ),
            ("cuda", "CUDA", "NVIDIA GPU"),
            ("cpu", "CPU", "Always available"),
            ("directml", "DirectML", "Windows GPU"),
            ("coreml", "CoreML", "Apple"),
            ("rocm", "ROCm", "AMD"),
        ),
        default="auto",
    )
    verify_hashes: BoolProperty(
        name="Verify model hashes on every run",
        description="Hashes the whole model bundle each time. Costs about a second; disable while iterating.",
        default=True,
    )
    timeout: IntProperty(
        name="Timeout (seconds)",
        description="How long a single inference may take",
        default=180,
        min=10,
        max=3600,
    )
    extra_args: StringProperty(
        name="Extra CLI arguments",
        description="Appended to every sam3d-cli invocation",
        default="",
    )
    models_status: StringProperty(
        name="Download status",
        default="",
        options={"HIDDEN"},
    )
    worker_idle_minutes: IntProperty(
        name="Unload worker when idle (minutes)",
        description=(
            "Stop the persistent worker after this many minutes without a "
            "request, releasing the model memory; 0 keeps it loaded"
        ),
        default=0,
        min=0,
        max=1440,
    )
    show_advanced: BoolProperty(
        name="Advanced / Developer",
        description=(
            "Show the settings that are only needed for development: the "
            "checkout, the binary, the timeouts and the extra arguments"
        ),
        default=False,
    )

    def draw(self, context):
        self.draw_into(self.layout, context)

    def draw_into(self, layout, context):
        status = cli.describe_setup(self)
        problems = cli.setup_problems(self)
        source = status.get("binary_source", "checkout")

        layout.label(text="SAM 3D needs the engine and the models.", icon="INFO")

        checks = layout.box()
        checks.label(text="Status", icon="INFO")
        checks.label(
            text=(
                f"Engine ({source}): {status['binary']}"
                if status["binary_ok"]
                else f"Engine missing: {status['binary']}"
            ),
            icon="CHECKMARK" if status["binary_ok"] else "ERROR",
        )
        checks.label(
            text=(
                "Models: " + status["models_root"]
                if status["models_root"]
                else "Models: no folder set"
            ),
            icon="CHECKMARK" if status["bundle_ok"] else "ERROR",
        )
        checks.label(
            text=(
                f"Body bundle: {status['bundle']}"
                if status["bundle_ok"]
                else f"Body bundle missing: {status['bundle']}"
            ),
            icon="CHECKMARK" if status["bundle_ok"] else "ERROR",
        )
        checks.label(
            text=(
                f"Face models: {status['face_models']}"
                if status["face_models_ok"]
                else f"Face models missing: {status['face_models']}"
            ),
            icon="CHECKMARK" if status["face_models_ok"] else "ERROR",
        )

        # The runtime section: everything an artist has to look at.
        models = layout.box()
        models.label(text="Models folder", icon="FILE_FOLDER")
        field = models.row(align=True)
        field.scale_y = INPUT_SCALE_Y
        field.prop(self, "models_root")
        row = models.row(align=True)
        row.scale_y = BUTTON_SCALE_Y
        row.operator("sam3d.detect_models", text="Find Models", icon="FILE_REFRESH")
        row.operator("sam3d.download_models", text="Download Models", icon="IMPORT")
        row.operator(
            "sam3d.open_models_folder", text="", icon="FILE_FOLDER"
        )
        if getattr(self, "models_status", ""):
            models.label(text=self.models_status, icon="TIME")
        else:
            models.label(
                text="Download needs internet and about 1.8 GB of disk space.",
                icon="INFO",
            )

        provider = layout.box()
        provider.label(text="Execution provider", icon="PLAY")
        provider.prop(self, "provider")

        worker = layout.box()
        worker.label(text="Worker", icon="PLAY")
        worker.label(
            text=cli.WORKER.status(),
            icon="CHECKMARK" if cli.WORKER.running else "PAUSE",
        )
        worker.label(
            text="The worker keeps the models loaded between runs.",
            icon="INFO",
        )
        row = worker.row(align=True)
        row.scale_y = BUTTON_SCALE_Y
        row.operator("sam3d.worker_stop", text="Unload Model", icon="CANCEL")

        for problem in problems:
            box = layout.box()
            wrapped_labels(box, problem, icon="ERROR", width=80)

        # Everything that is only needed for development hides behind a
        # disclosure triangle.
        header = layout.row(align=True)
        icon = "DISCLOSURE_TRI_DOWN" if self.show_advanced else "DISCLOSURE_TRI_RIGHT"
        header.prop(
            self,
            "show_advanced",
            text="Advanced / Developer",
            icon=icon,
            emboss=False,
        )

        if self.show_advanced:
            advanced = layout.box()
            advanced.label(text="Developer checkout (optional)", icon="INFO")
            field = advanced.row(align=True)
            field.scale_y = INPUT_SCALE_Y
            field.prop(self, "repo_root")
            row = advanced.row(align=True)
            row.scale_y = BUTTON_SCALE_Y
            row.operator(
                "sam3d.detect_repo", text="Auto-detect", icon="FILE_REFRESH"
            )

            options = layout.box()
            options.label(text="Options")
            options.prop(self, "executable")
            if self.executable == "custom":
                field = options.row(align=True)
                field.scale_y = INPUT_SCALE_Y
                field.prop(self, "custom_executable")
            options.prop(self, "verify_hashes")
            options.prop(self, "timeout")
            options.prop(self, "worker_idle_minutes")
            options.prop(self, "extra_args")
