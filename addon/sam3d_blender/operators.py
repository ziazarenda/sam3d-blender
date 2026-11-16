"""The operators that drive sam3d-cli and apply its results."""

from __future__ import annotations

import json
import os
import tempfile

import bpy

from . import cli, face_applier, pose_applier, rigs


def _preferences(context):
    entry = context.preferences.addons.get(__name__.rsplit(".", 1)[0])
    return entry.preferences if entry else None


def _model_paths(root: str):
    bundle = os.path.join(root, "models", "sam3d-body-vith", "weights")
    manifest = os.path.join(root, "models", "sam3d-body-vith", "metadata", "manifest.json")
    detector = os.path.join(root, "models", "detectors", "manifest.json")
    face_models = os.path.join(root, "models", "face-landmarker")
    return bundle, manifest, detector, face_models


def _select_only(context, obj):
    if context.object is not None and context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    for other in context.view_layer.objects:
        other.select_set(False)
    if obj is not None:
        obj.select_set(True)
        context.view_layer.objects.active = obj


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
            self.report({"ERROR"}, "Open the extension preferences first")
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
        bundle, manifest, detector, face_models = _model_paths(root)
        if not os.path.isdir(bundle):
            self.report({"ERROR"}, "Model bundle missing: " + bundle)
            return {"CANCELLED"}

        try:
            mapping = rigs.resolve(
                settings.rig_preset,
                rigs.MAKEHUMAN_BONES,
                [bone.name for bone in armature.pose.bones],
                settings.custom_bone_map,
            )
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        if not mapping:
            self.report({"ERROR"}, "No bones could be mapped; change the rig preset")
            return {"CANCELLED"}

        bbox = None
        if settings.use_manual_bbox:
            box = settings.bbox
            if box[2] <= box[0] or box[3] <= box[1]:
                self.report({"ERROR"}, "Manual box needs x2 > x1 and y2 > y1")
                return {"CANCELLED"}
            bbox = tuple(float(v) for v in box)

        work_dir = tempfile.mkdtemp(prefix="sam3d_pose_")
        out_json = os.path.join(work_dir, "pose.json")

        try:
            data = runner.infer(
                image=image,
                output_path=out_json,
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

        settings.last_command = " ".join(runner.command(["--infer", bundle, manifest, image]))

        people = data.get("people") or [data]
        person = people[0]

        _select_only(context, armature)

        try:
            applied = pose_applier.apply_pose(
                armature, person, mapping, settings.apply_root_height
            )
        except Exception as exc:  # noqa: BLE001 - report anything the user can fix
            self.report({"ERROR"}, "Pose application failed: " + str(exc))
            return {"CANCELLED"}

        if settings.insert_keyframe:
            frame = context.scene.frame_current
            for pose_bone in armature.pose.bones:
                if pose_bone.name in mapping.values():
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
            self.report({"ERROR"}, "Open the extension preferences first")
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
        _bundle, _manifest, _detector, face_models = _model_paths(root)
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
