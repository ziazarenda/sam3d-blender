"""Extension preferences: where the sam3d-cli binary and the models live."""

from __future__ import annotations

import os

import bpy
from bpy.props import BoolProperty, EnumProperty, IntProperty, StringProperty

from . import cli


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
    executable: EnumProperty(
        name="Binary",
        description="Which build of sam3d-cli to run",
        items=(
            ("cuda", "build-cuda", "GPU build (CUDA)"),
            ("cpu", "build", "CPU build"),
            ("custom", "Custom", "Explicit path to the binary"),
        ),
        default="cuda",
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
            ("cuda", "CUDA", "NVIDIA GPU"),
            ("cpu", "CPU", "Always available"),
            ("directml", "DirectML", "Windows GPU"),
            ("coreml", "CoreML", "Apple"),
            ("rocm", "ROCm", "AMD"),
        ),
        default="cuda",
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

    def draw(self, context):
        self.draw_into(self.layout, context)

    def draw_into(self, layout, context):
        layout.label(text="SAM 3D needs the engine checkout and the models.", icon="INFO")
        layout.label(
            text="Point the repository root at the sam3d-blender folder, then press Auto-detect."
        )

        box = layout.box()
        box.prop(self, "repo_root")
        row = box.row()
        row.operator("sam3d.detect_repo", icon="FILE_REFRESH")

        status = cli.describe_setup(self)
        problems = cli.setup_problems(self)

        layout.box().label(text="Status")
        checks = layout.box()
        checks.label(
            text=("Binary: " + status["binary"]) if status["binary_ok"]
            else ("Binary missing: " + status["binary"]),
            icon="CHECKMARK" if status["binary_ok"] else "ERROR",
        )
        checks.label(
            text=("Body models: " + status["bundle"]) if status["bundle_ok"]
            else ("Body models missing: " + status["bundle"]),
            icon="CHECKMARK" if status["bundle_ok"] else "ERROR",
        )
        checks.label(
            text=("Face models: " + status["face_models"]) if status["face_models_ok"]
            else ("Face models missing: " + status["face_models"]),
            icon="CHECKMARK" if status["face_models_ok"] else "ERROR",
        )

        for problem in problems:
            box = layout.box()
            box.label(text=problem, icon="ERROR")

        options = layout.box()
        options.label(text="Options")
        options.prop(self, "executable")
        if self.executable == "custom":
            options.prop(self, "custom_executable")
        options.prop(self, "provider")
        options.prop(self, "verify_hashes")
        options.prop(self, "timeout")
        options.prop(self, "worker_idle_minutes")
        options.prop(self, "extra_args")

        worker = layout.box()
        worker.label(
            text="Worker: " + cli.WORKER.status(),
            icon="CHECKMARK" if cli.WORKER.running else "PAUSE",
        )
        worker.label(
            text="The worker keeps the models loaded between runs.",
            icon="INFO",
        )
        worker.operator("sam3d.worker_stop", text="Unload Model", icon="CANCEL")
