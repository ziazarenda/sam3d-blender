#!/usr/bin/env python3
"""Blender integration test for the SAM 3D extension.

Builds a MakeHuman style armature from the pose JSON's own bone hierarchy,
applies the pose with the extension's pose applier and checks the resulting
world rotations against the ones the retargeter produced.  It also applies the
52 ARKit blendshapes to a mesh with shape keys.

Run with:
    blender --background --factory-startup \
        --python addon/tests/test_blender_integration.py -- pose.json face.json
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

import bpy
from mathutils import Matrix, Quaternion, Vector

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "addon"))

import sam3d_blender  # noqa: E402
from sam3d_blender import face_applier, pose_applier, rigs  # noqa: E402

FAILURES: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        FAILURES.append(message)


def build_armature(parents: dict, names: list, roll_step: float = 0.0) -> bpy.types.Object:
    """Creates an armature whose bones follow the given hierarchy.

    `roll_step` rolls every bone by that many radians per level of the
    hierarchy, which gives the bones different rest orientations.
    """
    armature_data = bpy.data.armatures.new("SAM3DTestRig")
    obj = bpy.data.objects.new("SAM3DTestRig", armature_data)
    bpy.context.collection.objects.link(obj)

    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")

    length = 0.25
    depth_of: dict[str, int] = {}

    def depth_of_bone(name: str) -> int:
        if name in depth_of:
            return depth_of[name]
        parent = parents.get(name) or ""
        value = 0 if not parent else depth_of_bone(parent) + 1
        depth_of[name] = value
        return value

    edit_bones = armature_data.edit_bones
    for name in names:
        depth = depth_of_bone(name)
        bone = edit_bones.new(name)
        bone.head = (0.0, depth * length, 0.0)
        bone.tail = (0.0, (depth + 1) * length, 0.0)
        bone.roll = roll_step * depth
        bone.use_connect = False

    for name in names:
        parent = parents.get(name) or ""
        if parent and parent in edit_bones:
            edit_bones[name].parent = edit_bones[parent]

    bpy.ops.object.mode_set(mode="OBJECT")
    return obj


def _world_error(got: Matrix, expected: Matrix) -> float:
    return max(
        abs(got[row][col] - expected[row][col])
        for row in range(3)
        for col in range(3)
    )


def test_pose_application(pose_path: str) -> None:
    with open(pose_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    person = (data.get("people") or [data])[0]
    parents = person.get("bone_parents") or {}
    world_raw = person.get("bone_world_rotations") or {}

    names = [name for name in world_raw if name in rigs.MAKEHUMAN_BONES]
    check(len(names) >= 38, f"expected at least the body skeleton, got {len(names)} bones")

    armature = build_armature(parents, names)

    mapping = rigs.resolve("makehuman", names, [b.name for b in armature.pose.bones], "")
    check(len(mapping) == len(names), "every pose bone must map onto the rig")

    applied = pose_applier.apply_pose(armature, person, mapping)
    check(applied == len(names), f"expected {len(names)} bones to be driven, got {applied}")

    # The applied local rotations must reproduce the world rotations of the
    # retargeter when they are accumulated along the hierarchy.
    accumulated: dict[str, Matrix] = {}
    for pb in pose_applier._hierarchy_order(armature):
        if pb.name not in mapping:
            continue
        local = pb.rotation_quaternion.to_matrix()
        parent = pb.parent
        if parent is not None and parent.name in accumulated:
            world = accumulated[parent.name] @ local
        else:
            world = local
        accumulated[pb.name] = world

        expected = Quaternion(world_raw[mapping[pb.name]]).to_matrix()
        error = _world_error(world, expected)
        check(error < 1e-3, f"world rotation mismatch for {pb.name}: {error:.6f}")

    bpy.data.objects.remove(armature, do_unlink=True)


def test_pose_application_with_rest_orientations(pose_path: str) -> None:
    """A rig whose bones rest in different orientations.

    The delta of the retargeter is a world frame rotation, so it goes on the
    left of the rest orientation: the bone has to end up in
    ``delta * rest`` and not in the delta itself.
    """
    with open(pose_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    person = (data.get("people") or [data])[0]
    parents = person.get("bone_parents") or {}
    world_raw = person.get("bone_world_rotations") or {}

    names = [name for name in world_raw if name in rigs.MAKEHUMAN_BONES]
    armature = build_armature(parents, names, roll_step=0.25)

    mapping = rigs.resolve("makehuman", names, [b.name for b in armature.pose.bones], "")
    pose_applier.apply_pose(armature, person, mapping)
    bpy.context.view_layer.update()

    for pb in pose_applier._hierarchy_order(armature):
        if pb.name not in mapping:
            continue
        delta = Quaternion(world_raw[pb.name]).to_matrix()
        rest = pb.bone.matrix_local.to_3x3()
        expected = delta @ rest
        error = _world_error(pb.matrix.to_3x3(), expected)
        check(error < 1e-3, f"world orientation mismatch for {pb.name}: {error:.6f}")

    bpy.data.objects.remove(armature, do_unlink=True)


def test_pose_application_with_source_rig(pose_path: str) -> None:
    """The source rig supplies direction, but not its axial roll.

    The delta is relative to the rest orientation of the source bone.  The
    target bone follows the source chain's direction, while the roll around
    that direction remains the target rig's convention.  Copying the source
    roll would twist the mesh around joints such as the shoulder.
    """
    with open(pose_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    person = (data.get("people") or [data])[0]
    parents = person.get("bone_parents") or {}
    world_raw = person.get("bone_world_rotations") or {}

    names = [name for name in world_raw if name in rigs.MAKEHUMAN_BONES]
    armature = build_armature(parents, names, roll_step=0.25)

    # A source rig that rests in the same bones, twisted around their own
    # axis.  The twist must not leak into the target rig.
    orientations = {}
    positions = {}
    for bone in armature.data.bones:
        rest = bone.matrix_local.to_3x3()
        axis = rest @ Vector((0.0, 1.0, 0.0))
        orientations[bone.name] = tuple(
            Quaternion(axis, 0.4) @ rest.to_quaternion()
        )
        positions[bone.name] = (
            tuple(bone.head_local),
            tuple(bone.tail_local),
        )

    mapping = rigs.resolve("makehuman", names, [b.name for b in armature.pose.bones], "")
    source_rig = {"orientations": orientations, "positions": positions}

    pose_applier.apply_pose(armature, person, mapping, source_rig=source_rig)
    bpy.context.view_layer.update()

    for pb in pose_applier._hierarchy_order(armature):
        if pb.name not in mapping:
            continue
        delta = Quaternion(world_raw[pb.name]).to_matrix()
        target_rest = pb.bone.matrix_local.to_3x3()
        expected = delta @ target_rest
        error = _world_error(pb.matrix.to_3x3(), expected)
        check(error < 1e-3, f"world orientation mismatch for {pb.name}: {error:.6f}")

    bpy.data.objects.remove(armature, do_unlink=True)


def test_face_application(face_path: str) -> None:
    with open(face_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    faces = data.get("faces") or []
    if not faces:
        check(False, "the face payload contains no faces")
        return

    scores = face_applier.scores_from_result(faces[0])
    check(len(scores) == 52, f"expected 52 blendshape scores, got {len(scores)}")

    mesh_data = bpy.data.meshes.new("SAM3DTestFace")
    mesh = bpy.data.objects.new("SAM3DTestFace", mesh_data)
    bpy.context.collection.objects.link(mesh)

    # Shape keys that use a different naming style than the ARKit names.
    key_names = {
        "jawOpen": "Jaw Open",
        "mouthSmileLeft": "Smile.L",
        "mouthSmileRight": "Smile.R",
        "eyeBlinkLeft": "Blink_L",
    }
    mesh.shape_key_add(name="Basis")
    for name in key_names.values():
        key = mesh.shape_key_add(name=name)
        # Blender 5.x creates shape keys with a value of 1.0.
        key.value = 0.0

    report = face_applier.apply_blendshapes(mesh, scores)
    check(report["matched"] == len(key_names), f"expected {len(key_names)} matches, got {report['matched']}")

    for arkit, key_name in key_names.items():
        block = mesh.data.shape_keys.key_blocks[key_name]
        expected = max(0.0, min(1.0, float(scores.get(arkit, 0.0))))
        check(
            abs(block.value - expected) < 1e-5,
            f"shape key {key_name} is {block.value}, expected {expected}",
        )

    bpy.data.objects.remove(mesh, do_unlink=True)


def _valid_icons() -> set:
    parameter = bpy.types.UILayout.bl_rna.functions["operator"].parameters["icon"]
    return {item.identifier for item in parameter.enum_items}


class _MockLayout:
    """A stand-in for bpy.types.UILayout that validates every call.

    Blender only rejects bad keyword arguments when a panel is drawn, so the
    panel is drawn against this mock to catch them in a headless run.
    """

    def __init__(self, icons: set):
        self.icons = icons
        self.operators = []
        self.properties = []

    def _icon(self, icon):
        if icon is not None:
            check(icon in self.icons, f"unknown UI icon {icon!r}")

    def label(self, text="", icon="NONE", **kwargs):
        self._icon(icon)

    def prop(self, data, prop, **kwargs):
        self._icon(kwargs.get("icon"))
        self.properties.append(prop)

    def operator(self, idname, **kwargs):
        self._icon(kwargs.get("icon"))
        self.operators.append(idname)
        check(
            hasattr(bpy.ops, idname.split(".")[0]),
            f"the panel calls the unknown operator {idname!r}",
        )

    def row(self, **kwargs):
        return self

    def column(self, **kwargs):
        return self

    def column_flow(self, **kwargs):
        return self

    def box(self, **kwargs):
        return self

    def split(self, **kwargs):
        return self

    def separator(self, **kwargs):
        pass

    def menu(self, **kwargs):
        return self

    def use_property_split(self, *args, **kwargs):
        pass

    def template_list(self, *args, **kwargs):
        pass


def test_panel_draw() -> None:
    """Both panels must be able to draw without an invalid argument."""
    icons = _valid_icons()

    scene = bpy.context.scene
    settings = scene.sam3d_pose
    settings.image_path = ""
    settings.last_result = "ok"
    settings.last_face_result = "ok"

    for panel_class in (sam3d_blender.panels.SAM3D_PT_panel, sam3d_blender.panels.SAM3D_PT_face_panel):
        layout = _MockLayout(icons)
        # Blender panel types cannot be instantiated, but draw_into() is a
        # plain method that does not touch self.
        panel_class.draw_into(None, layout, bpy.context)
        check(len(layout.operators) > 0, f"{panel_class.__name__} draws no operator")
        for operator in layout.operators:
            check(
                operator.startswith("sam3d."),
                f"{panel_class.__name__} calls the foreign operator {operator!r}",
            )

    # The preferences page must draw as well.
    class _FakePreferences:
        repo_root = ""
        executable = "cuda"
        custom_executable = ""
        provider = "cuda"
        verify_hashes = True
        timeout = 180
        extra_args = ""

    preferences = sam3d_blender.preferences.SAM3D_AP_preferences
    layout = _MockLayout(icons)
    preferences.draw_into(_FakePreferences(), layout, bpy.context)
    check(len(layout.properties) > 0, "the preferences page draws no property")


def test_icons() -> None:
    """Every icon used by the panels must exist in this Blender version."""
    function = bpy.types.UILayout.bl_rna.functions["operator"]
    parameter = function.parameters["icon"]
    valid = {item.identifier for item in parameter.enum_items}
    check("FACE" not in valid, "the icon FACE unexpectedly exists; FACE_MAPS is the safe choice")

    package = REPO / "addon" / "sam3d_blender"
    pattern = re.compile(r'icon\s*=\s*"([^"]+)"')
    for path in sorted(package.glob("*.py")):
        for icon in pattern.findall(path.read_text(encoding="utf-8")):
            check(icon in valid, f"{path.name} uses the unknown icon {icon!r}")


def test_operators_registered() -> None:
    """Every operator the panels call must exist."""
    for name in (
        "estimate_pose",
        "estimate_face",
        "reset_pose",
        "detect_repo",
        "open_preferences",
        "worker_stop",
    ):
        check(
            hasattr(bpy.types, f"SAM3D_OT_{name}"),
            f"the operator {name} is missing",
        )


def test_preferences_reachable() -> None:
    """Blender must hand the operators the extension preferences.

    This is the regression test for the ``bl_idname = __name__`` bug: with the
    wrong id Blender never binds the AddonPreferences to the add-on entry, so
    ``entry.preferences`` stays None and every operator refuses to run.
    """
    from sam3d_blender import operators

    entry = bpy.context.preferences.addons.get("sam3d_blender")
    check(entry is not None, "the add-on entry was not created")
    if entry is None:
        return

    check(
        entry.preferences is not None,
        "the add-on entry has no preferences; bl_idname does not match the package",
    )
    check(
        sam3d_blender.preferences.SAM3D_AP_preferences.bl_idname
        == sam3d_blender.__package__,
        "bl_idname must be the package name",
    )

    prefs = operators._preferences(bpy.context)
    check(prefs is not None, "_preferences() cannot find the extension preferences")
    if prefs is None:
        return

    # The preferences must carry a usable setup description.
    status = sam3d_blender.cli.describe_setup(prefs)
    check(bool(status["root"]), "the setup status has no repository root")
    check(
        isinstance(sam3d_blender.cli.setup_problems(prefs), list),
        "setup_problems() does not return a list",
    )


def test_detect_repo_operator() -> None:
    """The auto-detect operator must find this checkout."""
    from sam3d_blender import operators

    prefs = operators._preferences(bpy.context)
    if prefs is None:
        check(False, "no preferences to run the auto-detect operator with")
        return

    before = prefs.repo_root
    result = bpy.ops.sam3d.detect_repo()
    check("FINISHED" in result, f"detect_repo returned {result}")
    check(
        sam3d_blender.cli.looks_like_repo(prefs.repo_root),
        f"detect_repo set an invalid repository root: {prefs.repo_root!r}",
    )
    prefs.repo_root = before


def main() -> int:
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    assets = pathlib.Path(__file__).resolve().parent / "assets"
    if len(args) < 2:
        # Fall back to the captured fixtures so the test runs without the
        # SAM 3D Body model bundle.
        args = [str(assets / "pose_fixture.json"), str(assets / "face_fixture.json")]

    # The extension must import and register cleanly inside Blender.
    check(hasattr(sam3d_blender, "register"), "the extension does not expose register()")

    registered = False
    try:
        # Enable it the way Blender does, so that the add-on entry and the
        # preferences object are created exactly like in a real install.
        import addon_utils

        addon_utils.enable("sam3d_blender", default_set=True, persistent=False)
        registered = True
    except Exception as exc:  # noqa: BLE001
        check(False, f"enabling the extension failed: {exc}")

    if not registered:
        try:
            sam3d_blender.register()
            registered = True
        except Exception as exc:  # noqa: BLE001
            check(False, f"register() failed: {exc}")

    test_icons()
    if registered:
        test_operators_registered()
        test_preferences_reachable()
        test_detect_repo_operator()
        test_panel_draw()
    test_pose_application(args[0])
    test_pose_application_with_rest_orientations(args[0])
    test_pose_application_with_source_rig(args[0])
    test_face_application(args[1])

    if FAILURES:
        for message in FAILURES:
            print("FAIL:", message)
        print(f"{len(FAILURES)} check(s) failed")
        return 1

    if registered:
        try:
            import addon_utils

            addon_utils.disable("sam3d_blender", default_set=True)
        except Exception:  # noqa: BLE001
            sam3d_blender.unregister()

    print("Blender integration test passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
