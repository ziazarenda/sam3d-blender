"""Subprocess bridge to the ``sam3d-cli`` binary.

The CLI is a separate process on purpose: ONNX Runtime, CUDA and the model
weights must never be loaded into Blender's Python interpreter.
"""

from __future__ import annotations

import atexit
import json
import os
import queue
import shlex
import shutil
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

EXECUTABLE_NAME = "sam3d-cli"

# The packaged extension carries the engine in sam3d_blender/bin/, next to the
# shared libraries it needs; the binary's $ORIGIN RPATH points at them.
BUNDLED_BIN_DIR = "bin"

# The folders a models directory is recognised by.
MODELS_ENTRIES = ("sam3d-body-vith", "detectors", "face-landmarker")

# Markers that identify a sam3d-blender checkout.
REPO_MARKERS = (
    os.path.join("models", "sam3d-body-vith", "metadata", "manifest.json"),
    os.path.join("build", EXECUTABLE_NAME),
    os.path.join("build-cuda", EXECUTABLE_NAME),
)


class Sam3dError(RuntimeError):
    """Raised when the CLI cannot be run or reports a failure."""


def bundled_binary() -> str:
    """Path of the engine shipped inside the extension (it may not exist)."""
    name = EXECUTABLE_NAME + (".exe" if os.name == "nt" else "")
    return os.path.join(os.path.dirname(os.path.realpath(__file__)), BUNDLED_BIN_DIR, name)


def ensure_executable(path: str) -> str:
    """Restores the executable bit that extracting a zip drops (POSIX only)."""
    if os.name == "posix" and os.path.isfile(path):
        try:
            mode = os.stat(path).st_mode
            if mode & 0o111 != 0o111:
                os.chmod(path, mode | 0o755)
        except OSError:
            pass
    return path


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
    _process: subprocess.Popen | None = field(default=None, repr=False)

    # -- discovery ---------------------------------------------------------

    @classmethod
    def from_preferences(cls, prefs) -> "Sam3dCli":
        root = repo_root(prefs)
        return cls(
            executable=find_executable(prefs, root),
            repo_root=root,
            timeout=max(10, int(getattr(prefs, "timeout", 180))),
            extra_args=getattr(prefs, "extra_args", "") or "",
            provider=resolve_provider(prefs),
            verify_hashes=bool(getattr(prefs, "verify_hashes", True)),
        )

    # -- running -----------------------------------------------------------

    def command(self, args: Sequence[str]) -> list:
        cmd = [self.executable, *args]
        if self.extra_args:
            try:
                cmd += shlex.split(self.extra_args)
            except ValueError as exc:
                raise Sam3dError(f"Invalid extra CLI arguments: {exc}") from exc
        return cmd

    def cancel(self) -> None:
        """Kills the command that is currently running.

        The next run starts a fresh process; the models are loaded again, so
        a cancelled run costs the same as the first one.
        """
        proc = self._process
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except OSError:  # pragma: no cover - the process just died
                pass

    def run(self, args: Sequence[str]) -> Sam3dResult:
        cmd = self.command(args)
        if not os.path.isfile(self.executable):
            raise Sam3dError("Binary not found: " + self.executable)

        env = dict(os.environ)
        env.update(self._env)

        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=self.repo_root if os.path.isdir(self.repo_root) else None,
                env=env,
            )
        except OSError as exc:
            raise Sam3dError(f"Cannot run the binary: {exc}") from exc

        self._process = process
        try:
            stdout, stderr = process.communicate(timeout=self.timeout)
        except subprocess.TimeoutExpired as exc:
            process.kill()
            process.communicate()
            raise Sam3dError(f"Inference timed out after {self.timeout} s") from exc
        finally:
            self._process = None

        return Sam3dResult(process.returncode, stdout or "", stderr or "")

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
        det_score: float | None = None,
        det_nms: float | None = None,
        max_people: int | None = None,
    ) -> dict:
        """Runs the body inference.

        The CLI writes two documents: the raw inference output goes to
        `output_path` and the retargeted default rig pose goes to
        `pose_path`.  The bone rotations the pose applier needs only exist in
        the second one, so both are returned:

            {"output": <raw document>, "pose": <retargeted document>}
        """
        args = ["--infer", bundle, manifest, image]

        if bbox is not None:
            args += ["--bbox", *(str(float(v)) for v in bbox)]
        elif detector_manifest and os.path.isfile(detector_manifest):
            args += ["--detect", "--detector", detector_manifest]
            if det_score is not None:
                args += ["--det-score", str(float(det_score))]
            if det_nms is not None:
                args += ["--det-nms", str(float(det_nms))]
            if max_people is not None:
                args += ["--max-people", str(int(max_people))]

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

        extra = ["--pose-out", pose_path] if pose_path else []
        output = self.run_json(args, output_path, extra)

        pose: dict = {}
        if pose_path and os.path.isfile(pose_path):
            pose = self.load_json(pose_path)

        return {"output": output, "pose": pose}

    def face(self, image: str, output_path: str, face_models: str = "") -> dict:
        """Runs the face pipeline and returns its JSON document.

        The landmarks are always requested: the face preview draws them on
        top of the reference image, so the artist can see what the pipeline
        actually found before the blendshapes are applied.

        The engine exits with 2 when it found no face at all; the document
        it wrote is still valid then, so an empty result is reported as an
        empty list of faces instead of as an error.
        """
        args = ["--face", image, "--landmarks"]
        if face_models:
            args += ["--face-models", face_models]
        args += ["--provider", self.provider]

        result = self.run([*args, "--out", output_path])
        if not os.path.isfile(output_path):
            raise Sam3dError("Face inference failed: " + result.diagnostics)

        with open(output_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)

        if result.returncode != 0 and not data.get("faces"):
            raise Sam3dError("Face inference failed: " + result.diagnostics)
        return data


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


class WorkerCancelled(Exception):
    """The request was cancelled while it was running."""


class WorkerHandle:
    """Owns one ``sam3d-cli --worker`` process and its JSON-lines protocol.

    The process is started lazily on the first request, restarted when the
    settings change, and restarted once more when a request crashes or
    hangs the worker.  ``command_builder`` exists for tests: it turns the
    CLI argument list into the full command.
    """

    def __init__(self, command_builder=None):
        self._command_builder = command_builder
        self._lock = threading.RLock()
        # Serializes the write/read of one request.  It is separate from
        # ``_lock`` so that cancel()/kill() can still take ``_lock`` (and the
        # process) while a request thread is blocked waiting for a response.
        self._io_lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._settings: WorkerSettings | None = None
        self._lines: queue.Queue | None = None
        self._stderr: deque | None = None
        self._stderr_thread: threading.Thread | None = None
        self._next_id = 0
        self._in_flight = 0
        self._last_activity = 0.0
        self._cold_load_ms = 0.0
        self._unsupported = False
        self._cancel_generation = 0
        self._loading = False
        # Which models the worker currently keeps resident, as reported by the
        # protocol's ``body_loaded`` / ``face_loaded`` flags.
        self._body_loaded = False
        self._face_loaded = False

    # -- state -------------------------------------------------------------

    @property
    def running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    @property
    def body_loaded(self) -> bool:
        """True while the body (ViT-H) session is resident in the worker."""
        with self._lock:
            return self._body_loaded

    @property
    def face_loaded(self) -> bool:
        """True while the face landmarker sessions are resident in the worker."""
        with self._lock:
            return self._face_loaded

    @property
    def cold_load_ms(self) -> float:
        """How long the last cold model load (or worker startup) took."""
        with self._lock:
            return self._cold_load_ms

    @property
    def loading(self) -> bool:
        with self._lock:
            return self._loading

    @property
    def busy(self) -> bool:
        """True while a load or a request runs on the worker.

        The operator polls read it so that a pose estimate, a face estimate
        and the Engine panel's Load button can never drive the single worker
        at the same time.
        """
        with self._lock:
            return self._loading or self._in_flight > 0

    def status(self) -> str:
        """``"Loaded"`` while the worker runs, ``"Loading..."`` or ``"Unloaded"``."""
        if self.loading:
            return "Loading..."
        return "Loaded" if self.running else "Unloaded"

    def load(self, settings: WorkerSettings, target: str = "body") -> float:
        """Start the worker and preload the chosen models without inference.

        ``target`` is ``"body"``, ``"face"`` or ``"both"``.  Whatever is
        already resident is kept, only the requested models are loaded, and
        the method returns how long the load took for the Engine panel.
        """
        with self._lock:
            if self._loading:
                return self._cold_load_ms
            self._loading = True
        try:
            self._ensure_running(settings)
            try:
                response = self._request(
                    {"op": "preload", "target": target}, settings.timeout
                )
            except _WorkerFailure as exc:
                self._kill()
                raise Sam3dError("model preload failed: " + str(exc)) from exc

            if response.get("ok") is not True:
                message = self._error_text(response, "model preload failed")
                # A binary from before the preload op loaded its models as
                # part of ``--worker`` startup, so starting it was enough.
                if "unknown op" in message:
                    with self._lock:
                        if target in ("body", "both"):
                            self._body_loaded = True
                        if target in ("face", "both") and settings.face:
                            self._face_loaded = True
                    return self._cold_load_ms
                raise Sam3dError(message)

            cold_ms = float(response.get("cold_load_ms") or 0.0)
            with self._lock:
                self._cold_load_ms = cold_ms
                self._last_activity = time.monotonic()
            return cold_ms
        finally:
            with self._lock:
                self._loading = False

    def idle_seconds(self):
        """Seconds since the last completed request, or None when stopped."""
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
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
        if settings.face_models:
            # The worker can serve a face request lazily, so it needs the
            # model directory even when the body workflow did not ask for
            # face data at startup.  The add-on always wants the landmarks
            # for the preview, exactly like the one-shot face command.
            args += ["--face-models", settings.face_models, "--landmarks"]
        if settings.face:
            args.append("--face")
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
            try:
                cmd += shlex.split(settings.extra_args)
            except ValueError as exc:
                raise Sam3dError(f"Invalid extra CLI arguments: {exc}") from exc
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

        with self._lock:
            self._proc = proc
            self._settings = settings
            self._lines = lines
            self._stderr = stderr_lines
            self._stderr_thread = stderr_thread
            self._body_loaded = False
            self._face_loaded = False

        try:
            cold_ms = self._wait_ready(settings, lines, stderr_lines, stderr_thread)
        except BaseException:
            self._kill()
            raise

        with self._lock:
            self._cold_load_ms = cold_ms
            self._last_activity = time.monotonic()

    def _wait_ready(
        self,
        settings: WorkerSettings,
        lines: queue.Queue,
        stderr_lines: deque,
        stderr_thread: threading.Thread,
    ) -> float:
        try:
            line = self._next_line(lines, float(settings.timeout), "the ready line")
        except _WorkerFailure as exc:
            raise Sam3dError("the worker did not become ready: " + str(exc)) from exc

        if line is None:
            stderr_thread.join(timeout=2.0)
            diagnostics = " | ".join(list(stderr_lines)[-5:])
            if "Unknown command" in diagnostics:
                with self._lock:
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
        self._apply_status(response)
        if response.get("ok") is True and response.get("op") == "ready":
            return float(response.get("cold_load_ms") or 0.0)
        raise Sam3dError(self._error_text(response, "the worker failed to start"))

    def stop(self) -> None:
        """Shuts the worker down gracefully and frees the model memory."""
        with self._lock:
            proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            # Only write the shutdown op when no request is in flight, so the
            # two writers cannot interleave on the pipe.  A request that is
            # already running is killed below instead.
            if self._io_lock.acquire(timeout=0.5):
                try:
                    proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
                    proc.stdin.flush()
                except (OSError, ValueError):
                    pass
                finally:
                    self._io_lock.release()
                try:
                    proc.wait(timeout=2)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
            self._reap(proc)
        with self._lock:
            if self._proc is proc:
                self._forget_locked()

    def unload(self, target: str = "all") -> None:
        """Frees the chosen resident models without stopping the worker.

        ``target`` is ``"body"``, ``"face"`` or ``"all"``.  A worker that is
        not running has nothing to free, so its flags are cleared directly.
        A binary that predates the ``unload`` op is stopped instead, which
        releases the memory the old way.
        """
        with self._lock:
            if self._unsupported:
                raise WorkerUnsupported("the sam3d-cli binary does not support --worker")
            proc = self._proc
            settings = self._settings
            if proc is None or proc.poll() is not None or settings is None:
                self._clear_loaded_locked(target)
                return
            self._in_flight += 1
        try:
            try:
                response = self._request(
                    {"op": "unload", "target": target}, settings.timeout
                )
            except _WorkerFailure as exc:
                self._kill()
                raise Sam3dError("model unload failed: " + str(exc)) from exc

            if response.get("ok") is not True:
                message = self._error_text(response, "model unload failed")
                if "unknown op" in message:
                    # A binary without the unload op frees memory only by
                    # exiting; stop it the old way.
                    self.stop()
                    return
                raise Sam3dError(message)

            with self._lock:
                self._last_activity = time.monotonic()
        finally:
            with self._lock:
                self._in_flight -= 1

    def cancel(self) -> None:
        """Drops a running request."""
        with self._lock:
            self._cancel_generation += 1
        self._kill()

    def generation(self) -> int:
        with self._lock:
            return self._cancel_generation

    @staticmethod
    def _reap(proc) -> None:
        """Reaps a freshly killed process without blocking the caller.

        ``proc.wait()`` after ``proc.kill()`` normally returns at once, but a
        child stuck in an uninterruptible state can hold it for seconds.  The
        wait runs on a daemon thread so the Blender main thread never stalls.
        """
        if proc is None:
            return
        try:
            proc.wait(timeout=0)
            return
        except subprocess.TimeoutExpired:
            pass
        except (OSError, ValueError):
            return
        threading.Thread(target=proc.wait, daemon=True).start()

    def _kill(self) -> None:
        with self._lock:
            proc = self._proc
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
                self._reap(proc)
        with self._lock:
            if self._proc is proc:
                self._forget_locked()

    def _forget_locked(self) -> None:
        proc = self._proc
        if proc is not None:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
        thread = self._stderr_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        self._proc = None
        self._settings = None
        self._lines = None
        self._stderr = None
        self._stderr_thread = None
        # A worker that is gone has no models resident.
        self._body_loaded = False
        self._face_loaded = False

    def unload_if_idle(self, minutes: float) -> bool:
        """Stops the worker after `minutes` idle (0 or less = keep loaded)."""
        with self._lock:
            if minutes <= 0 or self._in_flight > 0:
                return False
            if self._proc is None or self._proc.poll() is not None:
                return False
            if time.monotonic() - self._last_activity < minutes * 60.0:
                return False
        self.stop()
        return True

    def _ensure_running(self, settings: WorkerSettings) -> None:
        with self._lock:
            proc = self._proc
            same_settings = self._settings == settings
        if proc is not None:
            if proc.poll() is None:
                if same_settings:
                    return
                self.stop()
            else:
                self._kill()
        self._start(settings)

    @staticmethod
    def _next_line(lines: queue.Queue, timeout: float, what: str):
        try:
            line = lines.get(timeout=timeout)
        except queue.Empty:
            raise _WorkerFailure(f"timed out after {timeout:.0f}s waiting for {what}")
        return None if line is None else line

    @staticmethod
    def _parse(line: str, what: str) -> dict:
        try:
            return json.loads(line)
        except ValueError as exc:
            raise _WorkerFailure(f"non-JSON response for {what}: {line[:200]!r}") from exc

    def _apply_status(self, response: dict) -> None:
        """Syncs the resident-model flags from a worker response."""
        if not isinstance(response, dict):
            return
        with self._lock:
            if "body_loaded" in response:
                self._body_loaded = bool(response["body_loaded"])
            if "face_loaded" in response:
                self._face_loaded = bool(response["face_loaded"])

    def _clear_loaded_locked(self, target: str) -> None:
        """Clears the flags of `target` (`self._lock` must be held)."""
        if target in ("body", "all"):
            self._body_loaded = False
        if target in ("face", "all"):
            self._face_loaded = False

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
        # The id assignment, the stdin write and the matching read must be
        # atomic: two threads that interleaved them would consume each
        # other's responses.  ``_io_lock`` is held across the blocking read,
        # so cancel()/kill() (which only need ``_lock``) stay responsive.
        with self._io_lock:
            with self._lock:
                proc = self._proc
                lines = self._lines
                if proc is None or lines is None:
                    raise _WorkerFailure("the worker is not running")

                self._next_id += 1
                request_id = self._next_id
            payload = dict(payload, id=request_id)

            try:
                proc.stdin.write(json.dumps(payload) + "\n")
                proc.stdin.flush()
            except (OSError, ValueError) as exc:
                raise _WorkerFailure(f"cannot write to the worker: {exc}") from exc

            line = self._next_line(lines, float(timeout), "a response")
            if line is None:
                raise _WorkerFailure("the worker closed its output")

            response = self._parse(line, "a response")
            if response.get("id") != request_id:
                raise _WorkerFailure(
                    f"response id mismatch: {response.get('id')!r} != {request_id}"
                )
            self._apply_status(response)
            return response

    def infer(
        self,
        settings: WorkerSettings,
        *,
        image: str,
        bbox: Sequence[float] | None = None,
        mask_offscreen: bool = False,
        pose: bool = True,
        generation: int | None = None,
    ) -> dict:
        """Runs one body inference, restarting the worker at most once.

        `generation` is the cancellation generation the caller captured when
        it started the request; a cancel that arrives in the meantime ends
        the request instead of letting it restart the worker.
        """
        with self._lock:
            if self._unsupported:
                raise WorkerUnsupported("the sam3d-cli binary does not support --worker")
            if generation is None:
                generation = self._cancel_generation
            self._in_flight += 1

        try:
            options = {"pose": bool(pose), "mask_offscreen": bool(mask_offscreen)}
            if bbox is not None:
                options["bbox"] = [float(v) for v in bbox]
            payload = {"op": "infer", "image_path": image, "options": options}

            failure: _WorkerFailure | None = None
            for _attempt in range(2):
                if self.generation() != generation:
                    raise WorkerCancelled("the request was cancelled")

                try:
                    self._ensure_running(settings)
                    response = self._request(payload, settings.timeout)
                except _WorkerFailure as exc:
                    failure = exc
                    self._kill()
                    if self.generation() != generation:
                        raise WorkerCancelled("the request was cancelled") from exc
                    continue

                if self.generation() != generation:
                    raise WorkerCancelled("the request was cancelled")

                if response.get("ok") is not True:
                    raise Sam3dError(self._error_text(response, "inference failed"))

                with self._lock:
                    self._last_activity = time.monotonic()
                return response

            raise Sam3dError(f"inference failed twice: {failure}")
        finally:
            with self._lock:
                self._in_flight -= 1

    def face(
        self,
        settings: WorkerSettings,
        *,
        image: str,
        generation: int | None = None,
    ) -> dict:
        """Runs one face inference on the worker, restarting at most once.

        The face pipeline is loaded by the worker on the first call and kept
        resident afterwards.  A binary that predates the ``face`` op raises
        :class:`WorkerUnsupported`, so the caller can fall back to the
        one-shot ``--face`` command.
        """
        with self._lock:
            if self._unsupported:
                raise WorkerUnsupported("the sam3d-cli binary does not support --worker")
            if generation is None:
                generation = self._cancel_generation
            self._in_flight += 1

        try:
            payload = {"op": "face", "image_path": image}

            failure: _WorkerFailure | None = None
            for _attempt in range(2):
                if self.generation() != generation:
                    raise WorkerCancelled("the request was cancelled")

                try:
                    self._ensure_running(settings)
                    response = self._request(payload, settings.timeout)
                except _WorkerFailure as exc:
                    failure = exc
                    self._kill()
                    if self.generation() != generation:
                        raise WorkerCancelled("the request was cancelled") from exc
                    continue

                if self.generation() != generation:
                    raise WorkerCancelled("the request was cancelled")

                if response.get("ok") is not True:
                    message = self._error_text(response, "face inference failed")
                    if "unknown op: face" in message:
                        raise WorkerUnsupported(message)
                    raise Sam3dError(message)

                with self._lock:
                    self._last_activity = time.monotonic()
                return response

            raise Sam3dError(f"face inference failed twice: {failure}")
        finally:
            with self._lock:
                self._in_flight -= 1


# The one worker per Blender session; stopped at exit so the model memory
# is released when Blender closes.
WORKER = WorkerHandle()
atexit.register(WORKER.stop)


def model_paths(models_root: str):
    """The bundle, manifest, detector manifest and face model directory.

    `models_root` is the folder that holds ``sam3d-body-vith/``,
    ``detectors/`` and ``face-landmarker/`` - see :func:`models_dir` for how
    it is discovered.  An empty root means "nothing configured": every path
    comes back empty instead of a cwd-relative one that could match by luck.
    """
    if not models_root:
        return "", "", "", ""
    bundle = os.path.join(models_root, "sam3d-body-vith", "weights")
    manifest = os.path.join(models_root, "sam3d-body-vith", "metadata", "manifest.json")
    detector = os.path.join(models_root, "detectors", "manifest.json")
    face_models = os.path.join(models_root, "face-landmarker")
    return bundle, manifest, detector, face_models


def worker_settings(prefs, *, scene_settings) -> WorkerSettings:
    """The worker configuration for the current preferences and scene settings."""
    runner = Sam3dCli.from_preferences(prefs)
    bundle, manifest, detector, face_models = model_paths(models_dir(prefs))
    return WorkerSettings(
        executable=runner.executable,
        repo_root=runner.repo_root,
        provider=runner.provider,
        verify_hashes=runner.verify_hashes,
        extra_args=runner.extra_args,
        timeout=runner.timeout,
        hands=bool(getattr(scene_settings, "hands", False)),
        # Face estimation is a separate pipeline in the Face panel; the pose
        # worker never requests face data.
        face=False,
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


def worker_face(
    prefs,
    *,
    scene_settings,
    image: str,
    handle: WorkerHandle | None = None,
) -> dict:
    """Face inference through the persistent worker.

    Returns the same document as :meth:`Sam3dCli.face` (``image``, ``width``,
    ``height``, ``provider``, ``fell_back_to_cpu`` and ``faces``).  Raises
    :class:`WorkerUnsupported` when the binary predates the ``face`` op.
    """
    worker = WORKER if handle is None else handle
    settings = worker_settings(prefs, scene_settings=scene_settings)
    response = worker.face(settings, image=image)
    return response.get("result") or {}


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


def _abspath(path: str) -> str:
    """Expands Blender's ``//``-relative paths without importing bpy eagerly."""
    if not path:
        return ""
    if path.startswith("//"):
        try:
            import bpy

            return bpy.path.abspath(path)
        except Exception:  # noqa: BLE001 - cli.py also loads outside Blender
            return os.path.abspath(path)
    return os.path.abspath(os.path.expanduser(path))


def _has_models_entries(path: str) -> bool:
    if not path or not os.path.isdir(path):
        return False
    return any(os.path.isdir(os.path.join(path, name)) for name in MODELS_ENTRIES)


def models_dir(prefs) -> str:
    """The folder that holds the model bundles.

    Order: the **Models folder** preference (both the folder itself and a
    checkout picked by mistake are accepted), the ``models/`` directory of a
    detected checkout, then ``sam3d_blender/models/`` shipped with the
    extension.  Returns "" when nothing is configured, so the status line can
    tell the user what to do.
    """
    configured = _abspath(getattr(prefs, "models_root", "") or "")
    if configured:
        if _has_models_entries(configured):
            return configured
        nested = os.path.join(configured, "models")
        if _has_models_entries(nested):
            return nested
        # Keep the user's choice: the status line reports it as missing
        # instead of silently running with somebody else's models.
        return configured

    checkout = os.path.join(repo_root(prefs), "models")
    if _has_models_entries(checkout):
        return checkout

    bundled = os.path.join(os.path.dirname(os.path.realpath(__file__)), "models")
    return bundled if _has_models_entries(bundled) else ""


def detect_models_root() -> str:
    """Searches the usual places for an existing models folder."""
    for candidate in candidate_roots():
        if not candidate:
            continue
        if _has_models_entries(candidate):
            return os.path.abspath(candidate)
        nested = os.path.join(candidate, "models")
        if _has_models_entries(nested):
            return os.path.abspath(nested)

    bundled = os.path.join(os.path.dirname(os.path.realpath(__file__)), "models")
    if _has_models_entries(bundled):
        return bundled
    return ""


def binary_source(prefs, binary: str) -> str:
    """Where the resolved engine comes from: ``bundled``, ``checkout`` or ``custom``."""
    if getattr(prefs, "executable", "") == "custom" or not binary:
        return "custom"
    if os.path.realpath(binary) == os.path.realpath(bundled_binary()):
        return "bundled"
    return "checkout"


_CAPABILITIES: dict = {}
_GPU_PRESENT: list = [None]


def binary_capabilities(binary: str) -> dict:
    """``{"providers": [...]}`` reported by the engine, cached per build.

    Probing spawns the binary, so the result is keyed on its path, mtime and
    size and the panel status can afford to ask for it on every redraw.
    """
    try:
        stat = os.stat(binary)
    except OSError:
        return {"providers": []}
    key = (os.path.realpath(binary), stat.st_mtime_ns, stat.st_size)
    cached = _CAPABILITIES.get(key)
    if cached is not None:
        return cached

    providers: list = []
    try:
        completed = subprocess.run(
            [binary, "--providers"], capture_output=True, text=True, timeout=30
        )
        text = (completed.stdout or "") + (completed.stderr or "")
        providers = [
            line.strip().lstrip("-").strip()
            for line in text.splitlines()
            if line.strip().startswith("-")
        ]
    except (OSError, subprocess.SubprocessError):
        pass

    result = {"providers": providers}
    _CAPABILITIES[key] = result
    return result


def gpu_present() -> bool:
    """Best-effort check for an NVIDIA GPU the CUDA provider could use."""
    if _GPU_PRESENT[0] is not None:
        return _GPU_PRESENT[0]

    found = False
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            found = (
                subprocess.run(
                    [smi, "--query-gpu=name", "--format=csv,noheader"],
                    capture_output=True,
                    timeout=10,
                ).returncode
                == 0
            )
        except (OSError, subprocess.SubprocessError):
            found = False
    if not found and os.name == "posix":
        found = any(
            os.path.exists(path)
            for path in (
                "/usr/lib/libcuda.so.1",
                "/usr/lib64/libcuda.so.1",
                "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            )
        )
    _GPU_PRESENT[0] = found
    return found


def resolve_provider(prefs) -> str:
    """Turns the ``auto`` provider into ``cuda`` or ``cpu``.

    CUDA is only chosen when the binary actually reports the CUDA execution
    provider *and* the machine has an NVIDIA driver, so a CPU build on a GPU
    machine - or a GPU build on a laptop without one - both just work.
    """
    choice = getattr(prefs, "provider", "auto") or "auto"
    if choice != "auto":
        return choice

    providers = binary_capabilities(find_executable(prefs, repo_root(prefs)))["providers"]
    if "CUDAExecutionProvider" in providers and gpu_present():
        return "cuda"
    return "cpu"


def describe_setup(prefs) -> dict:
    """Everything the panel and the preferences page need to show the user."""
    root = repo_root(prefs)
    binary = find_executable(prefs, root)
    models = models_dir(prefs)
    bundle, manifest, detector, face_models = model_paths(models)

    return {
        "root": root,
        "binary": binary,
        "binary_ok": os.path.isfile(binary),
        "binary_source": binary_source(prefs, binary),
        "models_root": models,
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
        if status["binary_source"] == "bundled":
            problems.append(
                "The bundled sam3d-cli engine is missing at "
                f"{status['binary']}. Reinstall the extension with "
                "Edit > Preferences > Add-ons > Install from Disk."
            )
        else:
            problems.append(
                f"The sam3d-cli binary was not found at {status['binary']}. "
                "Build it with `pixi run build-portable` (or `pixi run build`) "
                "or point the Binary setting at an existing executable."
            )
    if not status["bundle_ok"]:
        problems.append(
            f"The SAM 3D Body model bundle is missing at {status['bundle']}. "
            "Press Download Models in the preferences, or point the Models "
            "folder at an existing models/ directory."
        )
    if not status["face_models_ok"]:
        problems.append(
            f"The face models are missing at {status['face_models']}. "
            "Press Download Models in the preferences."
        )

    return problems


def find_executable(prefs, root: str) -> str:
    """The engine to run: a custom path, the bundled one or a checkout build."""
    choice = getattr(prefs, "executable", "auto") or "auto"
    if choice == "custom":
        custom = getattr(prefs, "custom_executable", "") or ""
        if custom:
            return os.path.abspath(custom)

    bundled = bundled_binary()
    if choice == "auto":
        for candidate in (
            bundled,
            os.path.join(root, "build-cuda", EXECUTABLE_NAME) if root else "",
            os.path.join(root, "build", EXECUTABLE_NAME) if root else "",
        ):
            if candidate and os.path.isfile(candidate):
                return ensure_executable(candidate)
        return ensure_executable(bundled)

    folder = "build" if choice == "cpu" else "build-cuda"
    checkout = os.path.join(root, folder, EXECUTABLE_NAME) if root else ""
    if checkout and os.path.isfile(checkout):
        return ensure_executable(checkout)

    # A packaged install has no checkout to build from: use the engine the
    # extension shipped with instead of failing on a path that never exists.
    if os.path.isfile(bundled):
        return ensure_executable(bundled)
    return checkout or bundled
