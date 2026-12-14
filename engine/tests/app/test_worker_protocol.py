#!/usr/bin/env python3
"""End-to-end test for the ``sam3d-cli --worker`` JSON-lines protocol.

Drives the persistent worker over its stdin/stdout pipes:

    ready -> ping -> preload (body) -> infer -> face (cold + warm) ->
    unload (face) -> preload (face, both) -> malformed line -> failing
    infer -> infer (base64 + pose) -> oversized line -> ping ->
    unload (all, body) -> shutdown

and asserts that every request is answered, that failures come back as
error responses instead of killing the worker, that a warm face request
does not reload the landmarker sessions, and that the worker exits
cleanly.  Exit code 77 skips the test when the model bundle is absent.

Usage:
    test_worker_protocol.py <sam3d-cli> <bundle> <manifest> <image> [face_models]
"""

from __future__ import annotations

import base64
import json
import os
import select
import subprocess
import sys
import tempfile
import time

READY_TIMEOUT = 300.0  # ASan cold loads with hash verification are slow
REQUEST_TIMEOUT = 180.0
CONTROL_TIMEOUT = 60.0


class TestFailure(Exception):
    """A protocol assertion failed."""


class LineReader:
    """Reads newline-delimited responses from a raw (unbuffered) pipe.

    select() only guards the wait for the first byte of a line; once the
    worker starts writing a response it flushes complete lines, so the
    remainder arrives without further timeouts.
    """

    def __init__(self, stream):
        self.stream = stream
        self.buffer = b""

    def readline(self, timeout: float):
        deadline = time.monotonic() + timeout
        while b"\n" not in self.buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            ready, _, _ = select.select([self.stream], [], [], remaining)
            if not ready:
                return None
            chunk = self.stream.read(65536)
            if not chunk:
                return b""  # EOF
            self.buffer += chunk
        line, _, self.buffer = self.buffer.partition(b"\n")
        return line


def run_scenario(
    binary: str,
    bundle: str,
    manifest: str,
    image: str,
    face_models: str,
    log,
) -> None:
    with open(image, "rb") as handle:
        image_bytes = handle.read()

    command = [
        binary,
        "--worker",
        "--model-dir", bundle,
        "--manifest", manifest,
    ]
    if os.path.isdir(face_models):
        # The face pipeline is loaded lazily by the first `face` request, so
        # the worker must still be told where its models live.
        command += ["--face-models", face_models, "--landmarks"]

    proc = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=log,
        bufsize=0,  # raw binary pipes on both sides
    )
    reader = LineReader(proc.stdout)

    def send(payload) -> None:
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        data += b"\n"
        view = memoryview(data)
        while view:
            written = proc.stdin.write(view)
            if written is None:  # pragma: no cover - non-blocking pipe
                break
            view = view[written:]
        proc.stdin.flush()

    def exchange(timeout: float, what: str) -> dict:
        line = reader.readline(timeout)
        if line is None:
            raise TestFailure(f"timed out after {timeout:.0f}s waiting for {what}")
        if not line.strip():
            raise TestFailure(f"worker closed stdout while waiting for {what}")
        try:
            return json.loads(line.decode("utf-8"))
        except ValueError as exc:
            raise TestFailure(f"non-JSON response for {what}: {line[:200]!r} ({exc})") from exc

    try:
        # 1. The worker announces readiness immediately; the models load on
        #    the first request that needs them.
        ready = exchange(READY_TIMEOUT, "the ready line")
        if ready.get("ok") is not True or ready.get("op") != "ready":
            raise TestFailure(f"bad ready line: {ready}")
        if not ready.get("provider"):
            raise TestFailure(f"ready line lacks a provider: {ready}")
        if not isinstance(ready.get("cold_load_ms"), (int, float)) or ready["cold_load_ms"] <= 0:
            raise TestFailure(f"ready line lacks cold_load_ms: {ready}")
        if ready.get("body_loaded") is not False or ready.get("face_loaded") is not False:
            raise TestFailure(f"nothing is resident at startup: {ready}")

        # 2. ping
        send({"id": 1, "op": "ping"})
        pong = exchange(CONTROL_TIMEOUT, "ping")
        if pong.get("id") != 1 or pong.get("ok") is not True or pong.get("op") != "pong":
            raise TestFailure(f"bad pong: {pong}")
        if pong.get("body_loaded") is not False or pong.get("face_loaded") is not False:
            raise TestFailure(f"ping before any load must report nothing resident: {pong}")

        # 3. preload: the Engine panel's Body Load button, on-demand body load
        send({"id": 20, "op": "preload", "target": "body"})
        preloaded = exchange(REQUEST_TIMEOUT, "the preload request")
        if preloaded.get("ok") is not True or preloaded.get("op") != "preloaded":
            raise TestFailure(f"preload failed: {preloaded}")
        if preloaded.get("cold_load_ms", 0) <= 0:
            raise TestFailure(f"preload did not report a load time: {preloaded}")
        if not preloaded.get("provider"):
            raise TestFailure(f"preload lacks a provider: {preloaded}")
        if preloaded.get("body_loaded") is not True or preloaded.get("face_loaded") is not False:
            raise TestFailure(f"preload(body) must load only the body: {preloaded}")

        # 4. infer from an image path
        send({"id": 2, "op": "infer", "image_path": image})
        first = exchange(REQUEST_TIMEOUT, "the first infer")
        if first.get("ok") is not True or first.get("id") != 2:
            raise TestFailure(f"infer failed: {first}")
        result = first.get("result") or {}
        if result.get("batch_size") != 1:
            raise TestFailure(f"unexpected batch_size: {result.get('batch_size')}")
        keypoints = result.get("pred_keypoints_3d") or []
        if not keypoints or len(keypoints[0]) != 70:
            raise TestFailure("pred_keypoints_3d is not [B, 70, 3]")
        # The skeleton overlay metadata: static MHR-70 names/links plus the
        # derived per-joint confidence.
        names = result.get("keypoint_names") or []
        if len(names) != 70 or names[0] != "nose" or names[69] != "neck":
            raise TestFailure(f"keypoint_names is not the MHR-70 table: {names[:3]}...")
        pairs = result.get("skeleton_pairs") or []
        if len(pairs) != 65:
            raise TestFailure(f"expected 65 skeleton_pairs, got {len(pairs)}")
        for pair in pairs:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or not all(isinstance(i, int) and 0 <= i < 70 for i in pair)
            ):
                raise TestFailure(f"bad skeleton pair: {pair}")
        confidence = result.get("keypoint_confidence") or []
        if len(confidence) != result["batch_size"] or len(confidence[0]) != 70:
            raise TestFailure("keypoint_confidence is not [B, 70]")
        for row in confidence:
            for value in row:
                if not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
                    raise TestFailure(f"confidence outside [0, 1]: {value}")
        if first.get("pose") is not None:
            raise TestFailure("pose must be null when pose was not requested")
        timing = first.get("timing_ms") or {}
        if "backbone" not in timing or "total" not in timing:
            raise TestFailure(f"timing_ms lacks frame phases: {sorted(timing)}")
        if first.get("body_loaded") is not True:
            raise TestFailure(f"infer must report the body resident: {first}")

        # 5. face inference on the same resident worker, then a warm repeat
        #    that must not reload the landmarker sessions.
        if os.path.isdir(face_models):
            send({"id": 3, "op": "face", "image_path": image})
            face = exchange(REQUEST_TIMEOUT, "the first face request")
            if face.get("ok") is not True or face.get("id") != 3:
                raise TestFailure(f"face failed: {face}")
            document = face.get("result") or {}
            if document.get("image") != image:
                raise TestFailure(f"face document has the wrong image: {document.get('image')}")
            if "provider" not in document or not isinstance(document.get("faces"), list):
                raise TestFailure(f"face document is missing its schema: {sorted(document)}")
            if face.get("timing_ms", {}).get("total", 0) <= 0:
                raise TestFailure("face response lacks timing_ms")
            if face.get("face_loaded") is not True:
                raise TestFailure(f"the face request must report the face resident: {face}")

            send({"id": 4, "op": "face", "image_path": image})
            warm = exchange(REQUEST_TIMEOUT, "the warm face request")
            if warm.get("ok") is not True or warm.get("id") != 4:
                raise TestFailure(f"warm face failed: {warm}")
            if (warm.get("result") or {}) != document:
                raise TestFailure("the warm face document differs from the cold one")
            if (warm.get("timing_ms") or {}).get("pipeline_load") != 0:
                raise TestFailure("the warm face request reloaded the models")

            # 5b. unloading the face frees only the face and keeps the body.
            send({"id": 21, "op": "unload", "target": "face"})
            unloaded_face = exchange(CONTROL_TIMEOUT, "the face unload")
            if unloaded_face.get("ok") is not True or unloaded_face.get("op") != "unloaded":
                raise TestFailure(f"unload(face) failed: {unloaded_face}")
            if (
                unloaded_face.get("face_loaded") is not False
                or unloaded_face.get("body_loaded") is not True
            ):
                raise TestFailure(f"unload(face) must keep the body resident: {unloaded_face}")

            # 5c. preload can reload a single model again.
            send({"id": 22, "op": "preload", "target": "face"})
            face_again = exchange(REQUEST_TIMEOUT, "the face preload")
            if face_again.get("face_loaded") is not True or face_again.get("body_loaded") is not True:
                raise TestFailure(f"preload(face) must restore the face: {face_again}")

            # 5d. preload "both" is idempotent and reports both resident.
            send({"id": 23, "op": "preload", "target": "both"})
            both = exchange(REQUEST_TIMEOUT, "the both preload")
            if both.get("op") != "preloaded" or both.get("target") != "both":
                raise TestFailure(f"preload(both) failed: {both}")
            if both.get("body_loaded") is not True or both.get("face_loaded") is not True:
                raise TestFailure(f"preload(both) must leave both resident: {both}")

        # 6. a malformed line must not kill the worker
        send(b"this is not json")
        malformed = exchange(CONTROL_TIMEOUT, "the malformed-line error")
        if malformed.get("ok") is not False or malformed.get("id") is not None:
            raise TestFailure(f"bad malformed-line response: {malformed}")
        if (malformed.get("error") or {}).get("type") != "ParseError":
            raise TestFailure(f"expected a ParseError: {malformed}")

        # 7. a failing request must not kill the worker either
        send({"id": 5, "op": "infer", "image_path": "/nonexistent/missing-image.png"})
        failed = exchange(REQUEST_TIMEOUT, "the failing infer")
        if failed.get("ok") is not False or failed.get("id") != 5:
            raise TestFailure(f"bad failing-infer response: {failed}")
        if not (failed.get("error") or {}).get("message"):
            raise TestFailure(f"failing infer lacks an error message: {failed}")

        # 8. infer from a base64 payload, requesting the default-rig pose document
        send({
            "id": 6,
            "op": "infer",
            "image_b64": base64.b64encode(image_bytes).decode("ascii"),
            "options": {"pose": True},
        })
        second = exchange(REQUEST_TIMEOUT, "the base64 infer")
        if second.get("ok") is not True or second.get("id") != 6:
            raise TestFailure(f"base64 infer failed: {second}")
        pose = second.get("pose")
        if not isinstance(pose, dict) or not pose.get("people"):
            raise TestFailure(f"pose document missing or empty: {type(pose).__name__}")

        # 8b. an oversized request line is rejected without killing the worker
        send(b"x" * (16 * 1024 * 1024 + 1))
        too_large = exchange(CONTROL_TIMEOUT, "the oversized-line error")
        if too_large.get("ok") is not False or too_large.get("id") is not None:
            raise TestFailure(f"bad oversized-line response: {too_large}")
        if (too_large.get("error") or {}).get("type") != "RequestTooLarge":
            raise TestFailure(f"expected a RequestTooLarge error: {too_large}")

        # 8c. the worker survived the oversized line and still answers
        send({"id": 60, "op": "ping"})
        pong2 = exchange(CONTROL_TIMEOUT, "the post-oversize ping")
        if pong2.get("id") != 60 or pong2.get("ok") is not True or pong2.get("op") != "pong":
            raise TestFailure(f"the worker died after an oversized line: {pong2}")

        # 8d. unloading everything frees both models without stopping the
        #     worker, and the next ping reports both gone.
        send({"id": 61, "op": "unload", "target": "all"})
        unloaded_all = exchange(CONTROL_TIMEOUT, "the unload-all request")
        if unloaded_all.get("op") != "unloaded" or unloaded_all.get("target") != "all":
            raise TestFailure(f"unload(all) failed: {unloaded_all}")
        if unloaded_all.get("body_loaded") is not False or unloaded_all.get("face_loaded") is not False:
            raise TestFailure(f"unload(all) must free both models: {unloaded_all}")

        send({"id": 62, "op": "ping"})
        after_unload = exchange(CONTROL_TIMEOUT, "the ping after unload")
        if after_unload.get("body_loaded") is not False or after_unload.get("face_loaded") is not False:
            raise TestFailure(f"the worker still reports resident models: {after_unload}")

        # 8e. a body-only unload is accepted as well (both are already free).
        send({"id": 63, "op": "unload", "target": "body"})
        unloaded_body = exchange(CONTROL_TIMEOUT, "the body unload")
        if unloaded_body.get("ok") is not True or unloaded_body.get("target") != "body":
            raise TestFailure(f"unload(body) failed: {unloaded_body}")

        # 9. graceful shutdown
        send({"id": 7, "op": "shutdown"})
        bye = exchange(CONTROL_TIMEOUT, "the shutdown ack")
        if bye != {"id": 7, "ok": True, "op": "bye"}:
            raise TestFailure(f"bad shutdown ack: {bye}")

        returncode = proc.wait(timeout=CONTROL_TIMEOUT)
        if returncode != 0:
            raise TestFailure(f"worker exited with {returncode} instead of 0")
    except BaseException:
        proc.kill()
        proc.wait()
        raise


def main(argv) -> int:
    if len(argv) < 5:
        print(
            "usage: test_worker_protocol.py <sam3d-cli> <bundle> <manifest> <image> [face_models]",
            file=sys.stderr,
        )
        return 2

    binary, bundle, manifest, image = argv[1:5]
    if len(argv) >= 6:
        face_models = argv[5]
    else:
        # engine/tests/assets/portrait.jpg -> models/face-landmarker
        repo_root = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(image))))
        )
        face_models = os.path.join(repo_root, "models", "face-landmarker")

    if not os.path.isfile(binary):
        print(f"sam3d-cli not found at {binary}; skipping", file=sys.stderr)
        return 77
    if not os.path.isdir(bundle) or not os.path.isfile(manifest):
        print("model bundle not available; skipping the worker protocol test")
        return 77

    with tempfile.TemporaryFile("w+t", encoding="utf-8", errors="replace") as log:
        try:
            run_scenario(binary, bundle, manifest, image, face_models, log)
        except TestFailure as exc:
            print(f"worker protocol test failed: {exc}", file=sys.stderr)
            log.seek(0)
            stderr_tail = log.read()[-4000:]
            if stderr_tail:
                print("--- worker stderr (tail) ---", file=sys.stderr)
                print(stderr_tail, file=sys.stderr)
            return 1
        except OSError as exc:
            print(f"worker protocol test failed to run the worker: {exc}", file=sys.stderr)
            return 1

    print("worker protocol test passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
