"""Extension preferences: where the sam3d-cli binary and the models live."""

from __future__ import annotations

import bpy
from bpy.props import BoolProperty, EnumProperty, IntProperty, StringProperty

from . import cli
from .ui import BUTTON_SCALE_Y, INPUT_SCALE_Y


def _draw_model_row(layout, label, target, *, loaded, running, busy) -> None:
    """One resident-model row: name, state, and its Load/Unload button.

    Mirrors the Engine panel of the sidebar so the Runtime box of the
    preferences offers the same per-model controls.
    """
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
        description="Hashes the whole model bundle each time. Costs about a second. Disable while iterating.",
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
            "request, releasing the model memory. 0 keeps it loaded"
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
        from .ui import draw_collapsible_box, draw_multiline_message

        def pref_row(parent, label: str = ""):
            split = parent.split(factor=0.19, align=True)
            split.label(text=label)
            return split.row(align=True)

        status = cli.describe_setup(self)
        problems = cli.setup_problems(self)
        source = status.get("binary_source", "checkout")
        all_models_ok = (
            status["bundle_ok"]
            and status["face_models_ok"]
            and status["detector_ok"]
        )

        # 1. Models & Status
        box = layout.box()
        box.label(text="Models")

        if not status["binary_ok"] or source != "bundled":
            val = pref_row(box, f"Engine ({source}):")
            val.label(
                text="Ready" if status["binary_ok"] else "Missing",
                icon="CHECKMARK" if status["binary_ok"] else "ERROR",
            )

        folder_row = pref_row(box, "Models folder:")
        folder_row.scale_y = INPUT_SCALE_Y
        folder_row.prop(self, "models_root", text="")

        for label, ok in (
            ("Body models:", status["bundle_ok"]),
            ("Face models:", status["face_models_ok"]),
            ("Detector:", status["detector_ok"]),
        ):
            val = pref_row(box, label)
            val.label(
                text="Ready" if ok else "Missing",
                icon="CHECKMARK" if ok else "ERROR",
            )

        if getattr(self, "models_status", ""):
            dl_row = pref_row(box)
            dl_row.label(text=self.models_status, icon="TIME")
        elif not all_models_ok:
            size_hint = (
                "~1.8 GB"
                if not status["bundle_ok"]
                else ("~35 MB" if not status["detector_ok"] else "~7 MB")
            )
            dl_row = box.row()
            dl_row.scale_y = BUTTON_SCALE_Y
            dl_row.operator(
                "sam3d.download_models",
                text=f"Download Missing Models ({size_hint})",
                icon="IMPORT",
            )

        layout.separator(factor=0.8)

        # 2. Runtime
        runtime = layout.box()
        runtime.label(text="Runtime")

        prov_row = pref_row(runtime, "Execution provider:")
        prov_row.scale_y = INPUT_SCALE_Y
        prov_row.prop(self, "provider", text="")

        worker_row = pref_row(runtime, "Worker:")
        worker_split = worker_row.split(factor=0.16, align=True)
        worker_icon = (
            "TIME"
            if cli.WORKER.loading
            else ("CHECKMARK" if cli.WORKER.running else "PAUSE")
        )
        worker_split.label(text=cli.WORKER.status(), icon=worker_icon)
        hint = worker_split.row(align=True)
        hint.enabled = False
        hint.label(text="(keeps models loaded in memory between runs)")

        running = cli.WORKER.running
        busy = cli.WORKER.busy

        runtime.separator(factor=0.4)
        _draw_model_row(
            runtime,
            "Body (ViT-H)",
            "BODY",
            loaded=cli.WORKER.body_loaded,
            running=running,
            busy=busy,
        )
        _draw_model_row(
            runtime,
            "Face",
            "FACE",
            loaded=cli.WORKER.face_loaded,
            running=running,
            busy=busy,
        )

        actions = runtime.row(align=False)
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
            stop_row = runtime.row()
            stop_row.scale_y = BUTTON_SCALE_Y
            stop_row.enabled = not busy
            stop_row.operator("sam3d.worker_stop", text="Stop Worker", icon="X")

        # 3. Problems
        for problem in problems:
            layout.separator(factor=0.5)
            err_box = layout.box()
            err_box.alert = True
            draw_multiline_message(err_box, context, problem, width_offset=60)

        layout.separator(factor=0.8)

        # 4. Advanced / Developer
        adv_box, adv_open = draw_collapsible_box(
            layout, self, "show_advanced", "Advanced / Developer"
        )

        if adv_open:
            checkout = adv_box.box()
            checkout.label(text="Developer Checkout (Optional)")
            repo_row = pref_row(checkout, "Repository root:")
            repo_row.scale_y = INPUT_SCALE_Y
            repo_row.prop(self, "repo_root", text="")

            adv_box.separator(factor=0.5)

            options = adv_box.box()
            options.label(text="Options")

            bin_row = pref_row(options, "Binary:")
            bin_row.scale_y = INPUT_SCALE_Y
            bin_row.prop(self, "executable", text="")

            if self.executable == "custom":
                cbin_row = pref_row(options, "Custom binary:")
                cbin_row.scale_y = INPUT_SCALE_Y
                cbin_row.prop(self, "custom_executable", text="")

            options.separator(factor=0.3)

            hash_row = pref_row(options, "Verify hashes:")
            hash_row.prop(self, "verify_hashes", text="Verify model hashes on every run")

            options.separator(factor=0.3)

            time_row = pref_row(options, "Timeout (seconds):")
            time_row.scale_y = INPUT_SCALE_Y
            time_row.prop(self, "timeout", text="")

            idle_row = pref_row(options, "Idle unload (min):")
            idle_row.scale_y = INPUT_SCALE_Y
            idle_row.prop(self, "worker_idle_minutes", text="")

            args_row = pref_row(options, "Extra CLI args:")
            args_row.scale_y = INPUT_SCALE_Y
            args_row.prop(self, "extra_args", text="")
