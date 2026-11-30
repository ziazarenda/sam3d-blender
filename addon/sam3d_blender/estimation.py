"""The cached result of an Estimate Pose run.

The estimation lives in memory for the whole session: it holds the complete
engine payload - the retargeted 3D pose, the 2D keypoints, the per-joint
confidence and the face blendshapes.  Keeping it in a scene property would
write megabytes of JSON into every .blend file, so the payload stays here and
the scene only remembers whether an estimation is available.

The workflow is deliberately two-step: *Estimate Pose* fills this cache and
never touches the armature, *Apply Pose* puts the cached pose on the rig.
"""

from __future__ import annotations


class Estimation:
    """One Estimate Pose result and the image it came from."""

    def __init__(self, result: dict, image_path: str):
        self.result = result or {}
        self.image_path = image_path or ""

    @property
    def output(self) -> dict:
        """The raw engine output (keypoints, confidence, face scores)."""
        return self.result.get("output") or {}

    @property
    def pose(self) -> dict:
        """The retargeted MakeHuman / MPFB2 pose document."""
        return self.result.get("pose") or {}

    @property
    def timing(self) -> dict:
        """The engine's per-request timings in milliseconds."""
        return self.result.get("timing") or {}

    @property
    def faces(self) -> list:
        """The face results of the engine output."""
        return self.output.get("face") or []

    def people(self) -> list:
        """One entry per detected person; the first one is the main subject."""
        pose = self.pose
        people = pose.get("people") or ([pose] if pose else [])
        return people

    def person(self):
        """The person the panel works on, or None when there is none."""
        people = self.people()
        return people[0] if people else None


class FaceEstimation:
    """One Estimate Face result and the image it came from."""

    def __init__(self, result: dict, image_path: str):
        self.result = result or {}
        self.image_path = image_path or ""

    @property
    def faces(self) -> list:
        """The face results of the engine output."""
        return self.result.get("faces") or []

    @property
    def face(self) -> dict:
        """The face the panel works on: the first one of the result."""
        faces = self.faces
        return faces[0] if faces else {}


_cache: Estimation | None = None
_face_cache: FaceEstimation | None = None

# Callbacks that run when the cache is cleared, for example to remove the
# temporary files of a converted reference image.  The module stays free of
# any Blender import, so it can be tested without bpy.
_clear_hooks: list = []


def on_clear(hook) -> None:
    """Registers a callback that runs when the cache is cleared."""
    if hook not in _clear_hooks:
        _clear_hooks.append(hook)


def off_clear(hook) -> None:
    """Unregisters a clear callback."""
    while hook in _clear_hooks:
        _clear_hooks.remove(hook)


def store(result: dict, image_path: str) -> Estimation:
    """Keeps a new estimation and returns it."""
    global _cache
    _cache = Estimation(result, image_path)
    return _cache


def get() -> Estimation | None:
    """The cached estimation, or None when nothing was estimated yet."""
    return _cache


def store_face(result: dict, image_path: str) -> FaceEstimation:
    """Keeps a new face estimation and returns it."""
    global _face_cache
    _face_cache = FaceEstimation(result, image_path)
    return _face_cache


def get_face() -> FaceEstimation | None:
    """The cached face estimation, or None when there is none."""
    return _face_cache


def clear_face() -> None:
    """Forgets the cached face estimation (the mesh keeps its shape keys)."""
    global _face_cache
    _face_cache = None


def clear() -> None:
    """Forgets the cached estimation (the rig keeps whatever it has)."""
    global _cache
    _cache = None
    clear_face()
    for hook in list(_clear_hooks):
        try:
            hook()
        except Exception:  # noqa: BLE001 - a broken hook must not block the rest
            pass
