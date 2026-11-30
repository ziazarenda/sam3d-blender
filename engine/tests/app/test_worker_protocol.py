#!/usr/bin/env python3
"""End-to-end test for the ``sam3d-cli --worker`` JSON-lines protocol.

Drives the persistent worker over its stdin/stdout pipes:

    ready -> ping -> infer -> malformed line -> failing infer
          -> infer (base64 + makehuman) -> shutdown

and asserts that every request is answered, that failures come back as
error responses instead of killing the worker, and that the worker exits
cleanly.  Exit code 77 skips the test when the model bundle is absent.

Usage:
    test_worker_protocol.py <sam3d-cli> <bundle> <manifest> <image>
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


def run_scenario(binary: str, bundle: str, manifest: str, image: str, log) -> None:
    with open(image, "rb") as handle:
        image_bytes = handle.read()

    proc = subprocess.Popen(
        [
            binary,
            "--worker",
            "--model-dir", bundle,
            "--manifest", manifest,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=log,
        bufsize=0,  # raw binary pipes on both sides
    )
    reader = LineReader(proc.stdout)

    def send(payload) -> None:
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        proc.stdin.write(data + b"\n")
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
        # 1. The worker announces readiness once the models are loaded.
        ready = exchange(READY_TIMEOUT, "the ready line")
        if ready.get("ok") is not True or ready.get("op") != "ready":
            raise TestFailure(f"bad ready line: {ready}")
        if not ready.get("provider"):
            raise TestFailure(f"ready line lacks a provider: {ready}")
        if not isinstance(ready.get("cold_load_ms"), (int, float)) or ready["cold_load_ms"] <= 0:
            raise TestFailure(f"ready line lacks cold_load_ms: {ready}")

        # 2. ping
        send({"id": 1, "op": "ping"})
        pong = exchange(CONTROL_TIMEOUT, "ping")
        if pong != {"id": 1, "ok": True, "op": "pong"}:
            raise TestFailure(f"bad pong: {pong}")

        # 3. infer from an image path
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
            raise TestFailure("pose must be null when makehuman was not requested")
        timing = first.get("timing_ms") or {}
        if "backbone" not in timing or "total" not in timing:
            raise TestFailure(f"timing_ms lacks frame phases: {sorted(timing)}")

        # 4. a malformed line must not kill the worker
        send(b"this is not json")
        malformed = exchange(CONTROL_TIMEOUT, "the malformed-line error")
        if malformed.get("ok") is not False or malformed.get("id") is not None:
            raise TestFailure(f"bad malformed-line response: {malformed}")
        if (malformed.get("error") or {}).get("type") != "ParseError":
            raise TestFailure(f"expected a ParseError: {malformed}")

        # 5. a failing request must not kill the worker either
        send({"id": 5, "op": "infer", "image_path": "/nonexistent/missing-image.png"})
        failed = exchange(REQUEST_TIMEOUT, "the failing infer")
        if failed.get("ok") is not False or failed.get("id") != 5:
            raise TestFailure(f"bad failing-infer response: {failed}")
        if not (failed.get("error") or {}).get("message"):
            raise TestFailure(f"failing infer lacks an error message: {failed}")

        # 6. infer from a base64 payload, requesting the MPFB2 pose document
        send({
            "id": 6,
            "op": "infer",
            "image_b64": base64.b64encode(image_bytes).decode("ascii"),
            "options": {"makehuman": True},
        })
        second = exchange(REQUEST_TIMEOUT, "the base64 infer")
        if second.get("ok") is not True or second.get("id") != 6:
            raise TestFailure(f"base64 infer failed: {second}")
        pose = second.get("pose")
        if not isinstance(pose, dict) or not pose.get("people"):
            raise TestFailure(f"pose document missing or empty: {type(pose).__name__}")

        # 7. graceful shutdown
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
            "usage: test_worker_protocol.py <sam3d-cli> <bundle> <manifest> <image>",
            file=sys.stderr,
        )
        return 2

    binary, bundle, manifest, image = argv[1:5]
    if not os.path.isfile(binary):
        print(f"sam3d-cli not found at {binary}; skipping", file=sys.stderr)
        return 77
    if not os.path.isdir(bundle) or not os.path.isfile(manifest):
        print("model bundle not available; skipping the worker protocol test")
        return 77

    with tempfile.TemporaryFile("w+t", encoding="utf-8", errors="replace") as log:
        try:
            run_scenario(binary, bundle, manifest, image, log)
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
