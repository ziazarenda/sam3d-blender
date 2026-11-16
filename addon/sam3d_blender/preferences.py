"""Extension preferences: where the sam3d-cli binary and the models live."""

from __future__ import annotations

import os

import bpy
from bpy.props import BoolProperty, EnumProperty, IntProperty, StringProperty

from . import cli


class SAM3D_AP_preferences(bpy.types.AddonPreferences):
    bl_idname = __name__

    repo_root: StringProperty(
        name="Repository root",
        subtype="DIR_PATH",
        description="The sam3d-blender checkout that holds the models and the built binary",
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
    custom_executable: StringProperty(name="Custom binary", subtype="FILE_PATH")
    provider: EnumProperty(
        name="Execution provider",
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
    timeout: IntProperty(name="Timeout (seconds)", default=180, min=10, max=3600)
    extra_args: StringProperty(
        name="Extra CLI arguments",
        description="Appended to every sam3d-cli invocation",
        default="",
    )

    def draw(self, context):
        self.draw_into(self.layout, context)

    def draw_into(self, layout, context):
        layout.prop(self, "repo_root")
        layout.prop(self, "executable")
        if self.executable == "custom":
            layout.prop(self, "custom_executable")
        layout.prop(self, "provider")
        layout.prop(self, "verify_hashes")
        layout.prop(self, "timeout")
        layout.prop(self, "extra_args")

        binary = cli.find_executable(self, cli.repo_root(self))
        if os.path.isfile(binary):
            layout.label(text="Binary: " + binary, icon="CHECKMARK")
        else:
            layout.label(text="Binary not found", icon="ERROR")
            layout.label(text=binary)
