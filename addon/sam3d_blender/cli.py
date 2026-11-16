"""Subprocess bridge to the ``sam3d-cli`` binary.

The CLI is a separate process on purpose: ONNX Runtime, CUDA and the model
weights must never be loaded into Blender's Python interpreter.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from dataclasses import dataclass, field
from typing import Sequence

EXECUTABLE_NAME = "sam3d-cli"

# Markers that identify a sam3d-blender checkout.
REPO_MARKERS = (
    os.path.join("models", "sam3d-body-vith", "metadata", "manifest.json"),
    os.path.join("build", EXECUTABLE_NAME),
    os.path.join("build-cuda", EXECUTABLE_NAME),
)


class Sam3dError(RuntimeError):
    """Raised when the CLI cannot be run or reports a failure."""


@dataclass
class Sam3dResult:
    returncode: int
    stdout: str
    stderr: str

    @property
    def diagnostics(self) -> str:
        lines = (self.stderr or "").strip().splitlines()
        if lines:
            return lines[-1]
        lines = (self.stdout or "").strip().splitlines()
        return lines[-1] if lines else "no diagnostics"


@dataclass
class Sam3dCli:
    """Locates and runs the sam3d-cli binary."""

    executable: str
    repo_root: str
    timeout: int = 180
    extra_args: str = ""
    provider: str = "cuda"
    verify_hashes: bool = True
    _env: dict = field(default_factory=dict, repr=False)

    # -- discovery ---------------------------------------------------------

    @classmethod
    def from_preferences(cls, prefs) -> "Sam3dCli":
        root = repo_root(prefs)
        return cls(
            executable=find_executable(prefs, root),
            repo_root=root,
            timeout=max(10, int(getattr(prefs, "timeout", 180))),
            extra_args=getattr(prefs, "extra_args", "") or "",
            provider=getattr(prefs, "provider", "cuda"),
            verify_hashes=bool(getattr(prefs, "verify_hashes", True)),
        )

    # -- running -----------------------------------------------------------

    def command(self, args: Sequence[str]) -> list:
        cmd = [self.executable, *args]
        if self.extra_args:
            cmd += shlex.split(self.extra_args)
        return cmd

    def run(self, args: Sequence[str]) -> Sam3dResult:
        cmd = self.command(args)
        if not os.path.isfile(self.executable):
            raise Sam3dError("Binary not found: " + self.executable)

        env = dict(os.environ)
        env.update(self._env)

        try:
            completed = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                cwd=self.repo_root if os.path.isdir(self.repo_root) else None,
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            raise Sam3dError(f"Inference timed out after {self.timeout} s") from exc
        except OSError as exc:
            raise Sam3dError(f"Cannot run the binary: {exc}") from exc

        return Sam3dResult(completed.returncode, completed.stdout or "", completed.stderr or "")

    def run_json(self, args: Sequence[str], output_path: str) -> dict:
        """Runs the CLI and loads the JSON document it wrote to `output_path`."""
        result = self.run([*args, "--out", output_path])
        if result.returncode != 0 or not os.path.isfile(output_path):
            raise Sam3dError("Inference failed: " + result.diagnostics)
        with open(output_path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    # -- high level commands ----------------------------------------------

    def infer(
        self,
        image: str,
        output_path: str,
        bundle: str,
        manifest: str,
        detector_manifest: str = "",
        bbox: Sequence[float] | None = None,
        hands: bool = False,
        face: bool = False,
        face_models: str = "",
        mask_offscreen: bool = False,
    ) -> dict:
        args = ["--infer", bundle, manifest, image]

        if bbox is not None:
            args += ["--bbox", *(str(float(v)) for v in bbox)]
        elif detector_manifest and os.path.isfile(detector_manifest):
            args += ["--detect", "--detector", detector_manifest]

        if hands:
            args += ["--hands"]
        if face:
            args += ["--face"]
            if face_models:
                args += ["--face-models", face_models]
        if mask_offscreen:
            args += ["--mask-offscreen"]
        if not self.verify_hashes:
            args += ["--no-verify"]

        args += ["--provider", self.provider]

        return self.run_json(args, output_path)

    def face(self, image: str, output_path: str, face_models: str = "") -> dict:
        args = ["--face", image]
        if face_models:
            args += ["--face-models", face_models]
        args += ["--provider", self.provider]
        return self.run_json(args, output_path)


def looks_like_repo(path: str) -> bool:
    if not path or not os.path.isdir(path):
        return False
    return any(os.path.exists(os.path.join(path, marker)) for marker in REPO_MARKERS)


def repo_root(prefs) -> str:
    """Best effort discovery of the sam3d-blender checkout."""
    configured = getattr(prefs, "repo_root", "") or ""
    if configured and looks_like_repo(configured):
        return os.path.abspath(configured)

    from_env = os.environ.get("SAM3D_BLENDER_ROOT", "")
    if looks_like_repo(from_env):
        return os.path.abspath(from_env)

    probe = os.path.dirname(os.path.realpath(__file__))
    for _ in range(6):
        if looks_like_repo(probe):
            return probe
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent

    return os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), os.pardir, os.pardir))


def find_executable(prefs, root: str) -> str:
    choice = getattr(prefs, "executable", "cuda")
    if choice == "custom":
        custom = getattr(prefs, "custom_executable", "") or ""
        if custom:
            return os.path.abspath(custom)
    folder = "build" if choice == "cpu" else "build-cuda"
    return os.path.join(root, folder, EXECUTABLE_NAME)
