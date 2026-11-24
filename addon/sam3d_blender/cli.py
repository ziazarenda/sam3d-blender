"""Subprocess bridge to the ``sam3d-cli`` binary.

The CLI is a separate process on purpose: ONNX Runtime, CUDA and the model
weights must never be loaded into Blender's Python interpreter.
"""

from __future__ import annotations

import atexit
import glob
import json
import os
import queue
import shlex
import subprocess
import threading
import time
from collections import deque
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

    def run_json(self, args: Sequence[str], output_path: str, extra_args: Sequence[str] = ()) -> dict:
        """Runs the CLI and loads the JSON document it wrote to `output_path`."""
        result = self.run([*args, *extra_args, "--out", output_path])
        if result.returncode != 0 or not os.path.isfile(output_path):
            raise Sam3dError("Inference failed: " + result.diagnostics)
        with open(output_path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    @staticmethod
    def load_json(path: str) -> dict:
        """Loads a JSON document written by the CLI."""
        with open(path, "r", encoding="utf-8") as handle:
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
        pose_path: str = "",
    ) -> dict:
        """Runs the body inference.

        The CLI writes two documents: the raw inference output goes to
        `output_path` and the retargeted MakeHuman / MPFB2 pose goes to
        `pose_path`.  The bone rotations the pose applier needs only exist in
        the second one, so both are returned:

            {"output": <raw document>, "pose": <retargeted document>}
        """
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

        extra = ["--makehuman-out", pose_path] if pose_path else []
        output = self.run_json(args, output_path, extra)

        pose: dict = {}
        if pose_path and os.path.isfile(pose_path):
            pose = self.load_json(pose_path)

        return {"output": output, "pose": pose}

    def face(self, image: str, output_path: str, face_models: str = "") -> dict:
        args = ["--face", image]
        if face_models:
            args += ["--face-models", face_models]
        args += ["--provider", self.provider]
        return self.run_json(args, output_path)


# ---------------------------------------------------------------------------
# Persistent JSON-lines worker
# ---------------------------------------------------------------------------


class WorkerUnsupported(Sam3dError):
    """The binary predates ``--worker``; use the one-shot CLI instead."""


@dataclass(frozen=True)
class WorkerSettings:
    """Startup configuration of a persistent worker process.

    The worker loads its models once, so a change to any of these fields
    restarts it on the next request.
    """

    executable: str
    repo_root: str
    provider: str
    verify_hashes: bool
    extra_args: str
    timeout: int
    hands: bool
    face: bool
    bundle: str
    manifest: str
    detector_manifest: str  # "" when the detector manifest is unavailable
    face_models: str
    det_score: float
    det_nms: float
    max_people: int


class _WorkerFailure(Exception):
    """The worker crashed, hung or broke the JSON-lines protocol."""


class WorkerHandle:
    """Owns one ``sam3d-cli --worker`` process and its JSON-lines protocol.

    The process is started lazily on the first request, restarted when the
    settings change, and restarted once more when a request crashes or
    hangs the worker.  ``command_builder`` exists for tests: it turns the
    CLI argument list into the full command.
    """

    def __init__(self, command_builder=None):
        self._command_builder = command_builder
        self._proc: subprocess.Popen | None = None
        self._settings: WorkerSettings | None = None
        self._lines: queue.Queue | None = None
        self._stderr: deque | None = None
        self._stderr_thread: threading.Thread | None = None
        self._next_id = 0
        self._last_activity = 0.0
        self._cold_load_ms = 0.0
        self._unsupported = False

    # -- state -------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def cold_load_ms(self) -> float:
        """How long the models took to load when the worker started."""
        return self._cold_load_ms

    def status(self) -> str:
        """``"Loaded"`` while the models are resident, ``"Idle"`` otherwise."""
        return "Loaded" if self.running else "Idle"

    def idle_seconds(self):
        """Seconds since the last completed request, or None when stopped."""
        if not self.running:
            return None
        return time.monotonic() - self._last_activity

    def startup_args(self, settings: WorkerSettings) -> list:
        """The sam3d-cli arguments the worker is started with."""
        args = [
            "--worker",
            "--model-dir", settings.bundle,
            "--manifest", settings.manifest,
            "--provider", settings.provider,
        ]
        if not settings.verify_hashes:
            args.append("--no-verify")
        if settings.hands:
            args.append("--hands")
        if settings.face:
            args += ["--face", "--face-models", settings.face_models]
        if settings.detector_manifest:
            args += [
                "--detect",
                "--detector", settings.detector_manifest,
                "--det-score", str(settings.det_score),
                "--det-nms", str(settings.det_nms),
                "--max-people", str(settings.max_people),
            ]
        return args

    # -- lifecycle ---------------------------------------------------------

    def _build_command(self, settings: WorkerSettings, args: list) -> list:
        if self._command_builder is not None:
            return self._command_builder(args)
        if not os.path.isfile(settings.executable):
            raise Sam3dError("Binary not found: " + settings.executable)
        cmd = [settings.executable, *args]
        if settings.extra_args:
            cmd += shlex.split(settings.extra_args)
        return cmd

    def _start(self, settings: WorkerSettings) -> None:
        cmd = self._build_command(settings, self.startup_args(settings))
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                cwd=settings.repo_root if os.path.isdir(settings.repo_root) else None,
                env=dict(os.environ),
            )
        except OSError as exc:
            raise Sam3dError(f"Cannot start the worker: {exc}") from exc

        lines: queue.Queue = queue.Queue()
        stderr_lines: deque = deque(maxlen=64)

        def drain_stdout():
            try:
                for row in proc.stdout:
                    lines.put(row)
            except (ValueError, OSError):
                pass
            lines.put(None)

        def drain_stderr():
            try:
                for row in proc.stderr:
                    stderr_lines.append(row.rstrip())
            except (ValueError, OSError):
                pass

        threading.Thread(target=drain_stdout, daemon=True).start()
        stderr_thread = threading.Thread(target=drain_stderr, daemon=True)
        stderr_thread.start()

        self._proc = proc
        self._settings = settings
        self._lines = lines
        self._stderr = stderr_lines
        self._stderr_thread = stderr_thread

        try:
            self._cold_load_ms = self._wait_ready(settings)
        except BaseException:
            self._kill()
            raise

        self._last_activity = time.monotonic()

    def _wait_ready(self, settings: WorkerSettings) -> float:
        try:
            line = self._next_line(float(settings.timeout), "the ready line")
        except _WorkerFailure as exc:
            raise Sam3dError("the worker did not become ready: " + str(exc)) from exc

        if line is None:
            # EOF before the ready line: a failed startup or an old binary.
            self._stderr_thread.join(timeout=2.0)
            diagnostics = " | ".join(list(self._stderr)[-5:])
            if "Unknown command" in diagnostics:
                self._unsupported = True
                raise WorkerUnsupported(
                    "the sam3d-cli binary does not support --worker; "
                    "rebuild it or fall back to the one-shot CLI"
                )
            raise Sam3dError(
                "the worker exited before it was ready"
                + (": " + diagnostics if diagnostics else "")
            )

        response = self._parse(line, "the ready line")
        if response.get("ok") is True and response.get("op") == "ready":
            return float(response.get("cold_load_ms") or 0.0)
        raise Sam3dError(self._error_text(response, "the worker failed to start"))

    def stop(self) -> None:
        """Shuts the worker down gracefully and frees the model memory."""
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            try:
                proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=5)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
        if proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
        self._forget()

    def _kill(self) -> None:
        """Forces the worker down after a crash or hang."""
        proc = self._proc
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
        self._forget()

    def _forget(self) -> None:
        proc = self._proc
        if proc is not None:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
        self._proc = None
        self._settings = None
        self._lines = None
        self._stderr = None
        self._stderr_thread = None

    def unload_if_idle(self, minutes: float) -> bool:
        """Stops the worker after `minutes` idle (0 or less = keep loaded)."""
        if minutes <= 0 or not self.running:
            return False
        if time.monotonic() - self._last_activity >= minutes * 60.0:
            self.stop()
            return True
        return False

    def _ensure_running(self, settings: WorkerSettings) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                if self._settings == settings:
                    return
                self.stop()  # settings changed: restart with the new config
            else:
                self._kill()  # leftovers of a process that died on its own
        self._start(settings)

    # -- protocol ----------------------------------------------------------

    def _next_line(self, timeout: float, what: str):
        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty:
            raise _WorkerFailure(f"timed out after {timeout:.0f}s waiting for {what}")
        return None if line is None else line

    @staticmethod
    def _parse(line: str, what: str) -> dict:
        try:
            return json.loads(line)
        except ValueError as exc:
            raise _WorkerFailure(f"non-JSON response for {what}: {line[:200]!r}") from exc

    @staticmethod
    def _error_text(response: dict, fallback: str) -> str:
        error = response.get("error")
        if isinstance(error, dict) and error.get("message"):
            type_name = error.get("type")
            return f"{fallback}: {type_name}: {error['message']}" if type_name else (
                f"{fallback}: {error['message']}"
            )
        return fallback

    def _request(self, payload: dict, timeout: int) -> dict:
        self._next_id += 1
        request_id = self._next_id
        payload = dict(payload, id=request_id)

        try:
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()
        except (OSError, ValueError) as exc:
            raise _WorkerFailure(f"cannot write to the worker: {exc}") from exc

        line = self._next_line(float(timeout), "a response")
        if line is None:
            raise _WorkerFailure("the worker closed its output")

        response = self._parse(line, "a response")
        if response.get("id") != request_id:
            raise _WorkerFailure(
                f"response id mismatch: {response.get('id')!r} != {request_id}"
            )
        return response

    def infer(
        self,
        settings: WorkerSettings,
        *,
        image: str,
        bbox: Sequence[float] | None = None,
        mask_offscreen: bool = False,
        makehuman: bool = True,
    ) -> dict:
        """Runs one body inference, restarting the worker at most once."""
        if self._unsupported:
            raise WorkerUnsupported("the sam3d-cli binary does not support --worker")

        options = {"makehuman": bool(makehuman), "mask_offscreen": bool(mask_offscreen)}
        if bbox is not None:
            options["bbox"] = [float(v) for v in bbox]
        payload = {"op": "infer", "image_path": image, "options": options}

        failure: _WorkerFailure | None = None
        for _attempt in range(2):
            try:
                self._ensure_running(settings)
                response = self._request(payload, settings.timeout)
            except _WorkerFailure as exc:
                failure = exc
                self._kill()
                continue

            if response.get("ok") is not True:
                # The worker answered: a bad request is not retried.
                raise Sam3dError(self._error_text(response, "inference failed"))

            self._last_activity = time.monotonic()
            return response

        raise Sam3dError(f"inference failed twice: {failure}")


# The one worker per Blender session; stopped at exit so the model memory
# is released when Blender closes.
WORKER = WorkerHandle()
atexit.register(WORKER.stop)


def model_paths(root: str):
    """The bundle, manifest, detector manifest and face model directory."""
    bundle = os.path.join(root, "models", "sam3d-body-vith", "weights")
    manifest = os.path.join(root, "models", "sam3d-body-vith", "metadata", "manifest.json")
    detector = os.path.join(root, "models", "detectors", "manifest.json")
    face_models = os.path.join(root, "models", "face-landmarker")
    return bundle, manifest, detector, face_models


def worker_settings(prefs, *, scene_settings) -> WorkerSettings:
    """The worker configuration for the current preferences and scene settings."""
    runner = Sam3dCli.from_preferences(prefs)
    bundle, manifest, detector, face_models = model_paths(runner.repo_root)
    return WorkerSettings(
        executable=runner.executable,
        repo_root=runner.repo_root,
        provider=runner.provider,
        verify_hashes=runner.verify_hashes,
        extra_args=runner.extra_args,
        timeout=runner.timeout,
        hands=bool(getattr(scene_settings, "hands", False)),
        face=bool(getattr(scene_settings, "face", False)),
        bundle=bundle,
        manifest=manifest,
        detector_manifest=detector if os.path.isfile(detector) else "",
        face_models=face_models,
        det_score=float(getattr(scene_settings, "det_score", 0.35)),
        det_nms=float(getattr(scene_settings, "det_nms", 0.45)),
        max_people=int(getattr(scene_settings, "max_people", 16)),
    )


def worker_infer(
    prefs,
    *,
    scene_settings,
    image: str,
    bbox: Sequence[float] | None = None,
    handle: WorkerHandle | None = None,
) -> dict:
    """Body inference through the persistent worker.

    Returns the same ``{"output", "pose"}`` documents as
    :meth:`Sam3dCli.infer` plus ``"timing"`` (the engine's per-request
    ``timing_ms``).  Raises :class:`WorkerUnsupported` when the binary
    predates ``--worker`` - run the one-shot command then - and
    :class:`Sam3dError` on any other failure.
    """
    worker = WORKER if handle is None else handle
    settings = worker_settings(prefs, scene_settings=scene_settings)
    response = worker.infer(
        settings,
        image=image,
        bbox=bbox,
        mask_offscreen=bool(getattr(scene_settings, "mask_offscreen", False)),
    )
    return {
        "output": response.get("result") or {},
        "pose": response.get("pose") or {},
        "timing": response.get("timing_ms") or {},
    }


def looks_like_repo(path: str) -> bool:
    if not path or not os.path.isdir(path):
        return False
    return any(os.path.exists(os.path.join(path, marker)) for marker in REPO_MARKERS)


def candidate_roots() -> list:
    """Places a sam3d-blender checkout is likely to live in."""
    candidates = []

    # Written by tools/package_extension.py: the checkout the extension was
    # packaged from.  This is the only hint that survives installation.
    baked = os.path.join(os.path.dirname(os.path.realpath(__file__)), "sam3d_blender.json")
    try:
        with open(baked, "r", encoding="utf-8") as handle:
            root = json.load(handle).get("repo_root", "")
        if root:
            candidates.append(root)
    except (OSError, ValueError):
        pass

    from_env = os.environ.get("SAM3D_BLENDER_ROOT", "")
    if from_env:
        candidates.append(from_env)

    # Walk up from this file: works when the extension is used from a
    # checkout instead of being installed.
    probe = os.path.dirname(os.path.realpath(__file__))
    for _ in range(6):
        candidates.append(probe)
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent

    home = os.path.expanduser("~")
    candidates.append(os.path.join(home, "sam3d-blender"))
    candidates.append(os.path.join(home, "Projects", "cpp", "sam3d-blender"))
    candidates.append(os.path.join(home, "Projects", "sam3d-blender"))
    candidates.append(os.path.join(home, "src", "sam3d-blender"))
    candidates.append(os.path.join(home, "Games", "Projects", "cpp", "sam3d-blender"))

    # Project trees: ~/Projects/<project>/sam3d-blender and the same layout
    # below /run/media/<user>/<volume>/Games/Projects/<project>/.
    patterns = (
        os.path.join(home, "Projects", "*", "sam3d-blender"),
        os.path.join(home, "Games", "Projects", "*", "sam3d-blender"),
        "/run/media/*/*/Games/Projects/*/sam3d-blender",
        "/media/*/*/Games/Projects/*/sam3d-blender",
        "/mnt/*/Games/Projects/*/sam3d-blender",
    )
    for pattern in patterns:
        try:
            candidates.extend(sorted(glob.glob(pattern)))
        except OSError:  # pragma: no cover - unreadable directory
            pass

    return candidates


def detect_root() -> str:
    """Returns the first checkout that looks like a sam3d-blender repo."""
    for candidate in candidate_roots():
        if looks_like_repo(candidate):
            return os.path.abspath(candidate)
    return ""


def repo_root(prefs) -> str:
    """Best effort discovery of the sam3d-blender checkout."""
    configured = getattr(prefs, "repo_root", "") or ""
    if configured and looks_like_repo(configured):
        return os.path.abspath(configured)

    detected = detect_root()
    if detected:
        return detected

    # Fall back to the configured path so the user sees where we looked.
    if configured:
        return os.path.abspath(configured)

    return os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), os.pardir, os.pardir))


def describe_setup(prefs) -> dict:
    """Everything the panel and the preferences page need to show the user."""
    root = repo_root(prefs)
    binary = find_executable(prefs, root)
    bundle, manifest, detector, face_models = model_paths(root)

    return {
        "root": root,
        "binary": binary,
        "binary_ok": os.path.isfile(binary),
        "bundle": bundle,
        "bundle_ok": os.path.isdir(bundle),
        "manifest_ok": os.path.isfile(manifest),
        "detector_ok": os.path.isfile(detector),
        "face_models": face_models,
        "face_models_ok": os.path.isdir(face_models),
    }


def setup_problems(prefs) -> list:
    """Human readable list of what still has to be configured."""
    status = describe_setup(prefs)
    problems = []

    if not status["binary_ok"]:
        problems.append(
            f"The sam3d-cli binary was not found at {status['binary']}. "
            "Build it with `pixi run build` (or `pixi run -e cuda build-cuda`) "
            "or point the Binary setting at an existing executable."
        )
    if not status["bundle_ok"]:
        problems.append(
            f"The SAM 3D Body model bundle is missing at {status['bundle']}. "
            "Download it with `pixi run download-full`."
        )
    if not status["face_models_ok"]:
        problems.append(
            f"The face models are missing at {status['face_models']}. "
            "Download them with `pixi run download-face`."
        )

    return problems


def find_executable(prefs, root: str) -> str:
    choice = getattr(prefs, "executable", "cuda")
    if choice == "custom":
        custom = getattr(prefs, "custom_executable", "") or ""
        if custom:
            return os.path.abspath(custom)
    folder = "build" if choice == "cpu" else "build-cuda"
    return os.path.join(root, folder, EXECUTABLE_NAME)
