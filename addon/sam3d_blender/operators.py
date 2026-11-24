"""The operators that drive sam3d-cli and apply its results."""

from __future__ import annotations

import json
import os
import tempfile

import bpy

from . import cli, face_applier, pose_applier, preferences as preferences_module, rigs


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
                "No sam3d-blender checkout found; set the repository root by hand",
            )
            return {"CANCELLED"}

        prefs.repo_root = root
        self.report({"INFO"}, "Repository root set to " + root)
        return {"FINISHED"}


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


class SAM3D_OT_worker_stop(bpy.types.Operator):
    bl_idname = "sam3d.worker_stop"
    bl_label = "Unload model"
    bl_description = (
        "Stop the persistent worker and release the model memory; "
        "the next run loads the models again"
    )
    bl_options = {"REGISTER"}

    def execute(self, context):
        cli.WORKER.stop()
        self.report({"INFO"}, "Worker stopped; the models will reload on the next run")
        return {"FINISHED"}


class SAM3D_OT_estimate_pose(bpy.types.Operator):
    bl_idname = "sam3d.estimate_pose"
    bl_label = "Estimate pose from image"
    bl_description = (
        "Run SAM 3D Body on the reference image and apply the result to the chosen armature"
    )
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode in {"OBJECT", "POSE"}

    def execute(self, context):
        settings = context.scene.sam3d_pose
        prefs = _preferences(context)
        if prefs is None:
            self.report(
                {"ERROR"},
                "The extension preferences are not available; reopen the "
                "extension in Preferences > Add-ons",
            )
            return {"CANCELLED"}

        image = bpy.path.abspath(settings.image_path or "")
        if not image or not os.path.isfile(image):
            self.report({"ERROR"}, "Choose an existing reference image")
            return {"CANCELLED"}

        armature = settings.armature
        if armature is None or armature.type != "ARMATURE":
            self.report({"ERROR"}, "Choose an armature object")
            return {"CANCELLED"}

        runner = cli.Sam3dCli.from_preferences(prefs)
        if not os.path.isfile(runner.executable):
            self.report({"ERROR"}, "Binary not found: " + runner.executable)
            return {"CANCELLED"}

        root = runner.repo_root
        bundle, manifest, detector, face_models = cli.model_paths(root)
        if not os.path.isdir(bundle):
            self.report({"ERROR"}, "Model bundle missing: " + bundle)
            return {"CANCELLED"}

        target_bones = [bone.name for bone in armature.pose.bones]
        preset = rigs.effective_preset(settings.rig_preset, target_bones)

        try:
            mapping = rigs.resolve(
                preset,
                rigs.MAKEHUMAN_BONES,
                target_bones,
                settings.custom_bone_map,
            )
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        if not mapping:
            self.report({"ERROR"}, "No bones could be mapped; change the rig preset")
            return {"CANCELLED"}

        if preset == "rigify":
            # Rigify drives the limbs with IK by default and ignores the FK
            # controls while the IK is active.
            rigs.enable_fk(armature)

        # The deltas of the retargeter are relative to the rest orientation
        # of the MakeHuman bones.  Rigify and Mixamo rigs do not necessarily
        # rest in the same pose, so the source rig supplies the bone
        # directions while the target rig keeps its own roll convention.
        if preset == "rigify":
            source_rig = rigs.source_rig_data()
        elif preset == "mixamo":
            source_rig = rigs.mixamo_source_rig_data()
        else:
            source_rig = None

        bbox = None
        if settings.use_manual_bbox:
            box = settings.bbox
            if box[2] <= box[0] or box[3] <= box[1]:
                self.report({"ERROR"}, "Manual box needs x2 > x1 and y2 > y1")
                return {"CANCELLED"}
            bbox = tuple(float(v) for v in box)

        try:
            # The persistent worker keeps the models loaded between runs;
            # binaries built without --worker fall back to the one-shot command.
            result = cli.worker_infer(
                prefs, scene_settings=settings, image=image, bbox=bbox
            )
        except cli.WorkerUnsupported:
            work_dir = tempfile.mkdtemp(prefix="sam3d_pose_")
            out_json = os.path.join(work_dir, "output.json")
            pose_json = os.path.join(work_dir, "pose.json")

            try:
                result = runner.infer(
                    image=image,
                    output_path=out_json,
                    pose_path=pose_json,
                    bundle=bundle,
                    manifest=manifest,
                    detector_manifest=detector if bbox is None else "",
                    bbox=bbox,
                    hands=settings.hands,
                    face=settings.face,
                    face_models=face_models,
                    mask_offscreen=settings.mask_offscreen,
                )
            except cli.Sam3dError as exc:
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}

            settings.last_command = " ".join(
                runner.command(["--infer", bundle, manifest, image])
            )
        except cli.Sam3dError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        else:
            settings.last_command = " ".join(runner.command(["--worker"]))

        timing = result.get("timing") or {}
        settings.last_timing = (
            f"{timing.get('total', 0.0):.0f} ms total "
            f"(backbone {timing.get('backbone', 0.0):.0f} ms)"
            if timing
            else ""
        )

        data = result.get("output") or {}
        pose = result.get("pose") or {}

        # The retargeted document holds one entry per detected person; the
        # first one is the person the panel works on.
        people = pose.get("people") or ([pose] if pose else [])
        if not people:
            self.report({"ERROR"}, "The engine did not find a person in the image")
            return {"CANCELLED"}
        person = people[0]

        _select_only(context, armature)

        try:
            applied = pose_applier.apply_pose(
                armature,
                person,
                mapping,
                settings.apply_root_height,
                source_rig=source_rig,
            )
        except Exception as exc:  # noqa: BLE001 - report anything the user can fix
            self.report({"ERROR"}, "Pose application failed: " + str(exc))
            return {"CANCELLED"}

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

        if settings.face and data.get("face"):
            face_result = data["face"][0] if data.get("face") else {}
            scores = face_applier.scores_from_result(face_result)
            mesh = face_applier.find_mesh(armature, settings.face_mesh)
            if mesh is not None and scores:
                report = face_applier.apply_blendshapes(
                    mesh,
                    scores,
                    settings.custom_face_map,
                    keyframe=settings.insert_keyframe,
                    frame=context.scene.frame_current,
                )
                settings.last_face_result = (
                    f"{report['matched']}/{len(face_applier.BLENDSHAPE_NAMES)} shape keys"
                )

        provider = data.get("active_provider", "?")
        settings.last_result = f"applied {applied} bones via {provider}"
        self.report({"INFO"}, settings.last_result)
        return {"FINISHED"}


class SAM3D_OT_estimate_face(bpy.types.Operator):
    bl_idname = "sam3d.estimate_face"
    bl_label = "Estimate face expression"
    bl_description = "Run the MediaPipe face pipeline and apply the 52 ARKit blendshapes"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return True

    def execute(self, context):
        settings = context.scene.sam3d_pose
        prefs = _preferences(context)
        if prefs is None:
            self.report(
                {"ERROR"},
                "The extension preferences are not available; reopen the "
                "extension in Preferences > Add-ons",
            )
            return {"CANCELLED"}

        image = bpy.path.abspath(settings.image_path or "")
        if not image or not os.path.isfile(image):
            self.report({"ERROR"}, "Choose an existing reference image")
            return {"CANCELLED"}

        mesh = settings.face_mesh
        if mesh is None and settings.armature is not None:
            mesh = face_applier.find_mesh(settings.armature)
        if mesh is None or getattr(mesh, "type", "") != "MESH":
            self.report({"ERROR"}, "Choose the mesh that carries the face shape keys")
            return {"CANCELLED"}

        runner = cli.Sam3dCli.from_preferences(prefs)
        if not os.path.isfile(runner.executable):
            self.report({"ERROR"}, "Binary not found: " + runner.executable)
            return {"CANCELLED"}

        root = runner.repo_root
        _bundle, _manifest, _detector, face_models = cli.model_paths(root)
        if not os.path.isdir(face_models):
            self.report({"ERROR"}, "Face models missing: " + face_models)
            return {"CANCELLED"}

        work_dir = tempfile.mkdtemp(prefix="sam3d_face_")
        out_json = os.path.join(work_dir, "face.json")

        try:
            data = runner.face(image, out_json, face_models)
        except cli.Sam3dError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        faces = data.get("faces") or []
        if not faces:
            self.report({"WARNING"}, "No face was detected in the reference image")
            settings.last_face_result = "no face detected"
            return {"CANCELLED"}

        scores = face_applier.scores_from_result(faces[0])
        report = face_applier.apply_blendshapes(
            mesh,
            scores,
            settings.custom_face_map,
            keyframe=settings.insert_keyframe,
            frame=context.scene.frame_current,
        )

        settings.last_face_result = (
            f"{report['matched']}/{len(face_applier.BLENDSHAPE_NAMES)} shape keys applied"
        )
        self.report({"INFO"}, settings.last_face_result)
        return {"FINISHED"}


class SAM3D_OT_reset_pose(bpy.types.Operator):
    bl_idname = "sam3d.reset_pose"
    bl_label = "Reset pose"
    bl_description = "Clear every pose bone back to the rest position"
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
