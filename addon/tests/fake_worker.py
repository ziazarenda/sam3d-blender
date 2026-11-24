#!/usr/bin/env python3
"""Fake ``sam3d-cli --worker`` used by the extension logic tests.

It speaks the same JSON-lines protocol (ready, ping, infer, shutdown) so
the WorkerHandle can be tested without the model bundle.  Behaviour is
selected with environment variables:

    FAKE_WORKER_MODE    normal | die_once | hang_once | unsupported
    FAKE_WORKER_MARKER  marker file for the *_once modes (crash or hang
                        only on the first start, so the retry succeeds)
    FAKE_WORKER_LOG     append one "start" line per process launch
"""

from __future__ import annotations

import json
import os
import sys
import time

MODE = os.environ.get("FAKE_WORKER_MODE", "normal")
MARKER = os.environ.get("FAKE_WORKER_MARKER", "")
LOG = os.environ.get("FAKE_WORKER_LOG", "")


def _touch_marker() -> None:
    if MARKER:
        with open(MARKER, "w", encoding="utf-8") as handle:
            handle.write("x")


def _has_marker() -> bool:
    return bool(MARKER) and os.path.exists(MARKER)


def _log_start() -> None:
    if LOG:
        with open(LOG, "a", encoding="utf-8") as handle:
            handle.write("start\n")


def _emit(payload: dict) -> None:
    print(json.dumps(payload), flush=True)


def main() -> int:
    if MODE == "unsupported":
        # What a binary built before --worker prints for `--worker`.
        sys.stderr.write("sam3d-cli: Unknown command: --worker\n")
        return 1

    _log_start()
    _emit({"ok": True, "op": "ready", "provider": "CPU", "cold_load_ms": 1.0})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except ValueError:
            continue

        request_id = request.get("id")
        op = request.get("op")

        if op == "ping":
            _emit({"id": request_id, "ok": True, "op": "pong"})
        elif op == "shutdown":
            _emit({"id": request_id, "ok": True, "op": "bye"})
            return 0
        elif op == "infer":
            if MODE == "die_once" and not _has_marker():
                _touch_marker()
                return 3  # die mid-request; the retry sees the marker
            if MODE == "hang_once" and not _has_marker():
                _touch_marker()
                time.sleep(3600)  # hang mid-request; the client must time out
            _emit(
                {
                    "id": request_id,
                    "ok": True,
                    "result": {"batch_size": 1, "active_provider": "CPU"},
                    "pose": {"people": [{"root": []}]},
                    "timing_ms": {"total": 12.5, "backbone": 7.0, "mhr_fwd": 1.0},
                }
            )
        else:
            _emit(
                {
                    "id": request_id,
                    "ok": False,
                    "error": {"type": "RuntimeError", "message": "unknown op"},
                }
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
