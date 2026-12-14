#!/usr/bin/env python3
"""Fake ``sam3d-cli --worker`` used by the extension logic tests.

It speaks the same JSON-lines protocol
(ready, ping, preload, unload, infer, face, shutdown), tracks which models are
resident and reports ``body_loaded`` / ``face_loaded`` like the real worker,
so the WorkerHandle can be tested without the model bundle.  Behaviour is
selected with environment variables:

    FAKE_WORKER_MODE    normal | die_once | hang_once | no_preload | no_face
                        | unsupported | pipeline
    FAKE_WORKER_MARKER  marker file for the *_once modes (crash or hang
                        only on the first start, so the retry succeeds)
    FAKE_WORKER_LOG     append one "start" line per process launch

The ``pipeline`` mode answers every request from its own thread and makes the
first request wait before it answers, so a client that allowed two requests
in flight at once would read the responses out of order.
"""

from __future__ import annotations

import json
import os
import sys
import threading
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


def _run_pipelined() -> int:
    """Reads requests without blocking on their answers.

    Every request is answered from its own thread and the first request
    sleeps before it answers, so two requests that overlapped would come back
    in the wrong order.
    """
    counter = {"value": 0}
    lock = threading.Lock()
    workers: list = []

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except ValueError:
            continue

        request_id = request.get("id")
        if request.get("op") == "shutdown":
            _emit({"id": request_id, "ok": True, "op": "bye"})
            break

        with lock:
            counter["value"] += 1
            index = counter["value"]

        def respond(req=request, idx=index):
            time.sleep(0.8 if idx == 1 else 0.0)
            _emit(
                {
                    "id": req.get("id"),
                    "ok": True,
                    "result": {"batch_size": idx, "active_provider": "CPU"},
                    "pose": {"people": []},
                    "timing_ms": {"total": 1.0},
                }
            )

        worker = threading.Thread(target=respond)
        worker.start()
        workers.append(worker)

    for worker in workers:
        worker.join()
    return 0


def main() -> int:
    if MODE == "unsupported":
        # What a binary built before --worker prints for `--worker`.
        sys.stderr.write("sam3d-cli: Unknown command: --worker\n")
        return 1

    # Which models are resident, mirroring the real worker's tracking.
    loaded = {"body": False, "face": False}

    def status() -> dict:
        return {"body_loaded": loaded["body"], "face_loaded": loaded["face"]}

    def invalid_target(request_id, target: str):
        _emit(
            {
                "id": request_id,
                "ok": False,
                "error": {
                    "type": "RuntimeError",
                    "message": "unknown target: " + target,
                },
            }
        )

    _log_start()
    _emit(
        {
            "ok": True,
            "op": "ready",
            "provider": "CPU",
            "cold_load_ms": 1.0,
            **status(),
        }
    )

    if MODE == "pipeline":
        return _run_pipelined()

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
            _emit({"id": request_id, "ok": True, "op": "pong", **status()})
        elif op == "shutdown":
            _emit({"id": request_id, "ok": True, "op": "bye"})
            return 0
        elif op == "preload":
            if MODE == "no_preload":
                _emit(
                    {
                        "id": request_id,
                        "ok": False,
                        "error": {
                            "type": "RuntimeError",
                            "message": "unknown op: preload",
                        },
                    }
                )
                continue
            target = request.get("target", "body")
            if target not in ("body", "face", "both"):
                invalid_target(request_id, target)
                continue
            if target in ("body", "both"):
                loaded["body"] = True
            if target in ("face", "both"):
                loaded["face"] = True
            _emit(
                {
                    "id": request_id,
                    "ok": True,
                    "op": "preloaded",
                    "target": target,
                    "provider": "CPU",
                    "cold_load_ms": 42.0,
                    **status(),
                }
            )
        elif op == "unload":
            target = request.get("target", "all")
            if target not in ("body", "face", "all"):
                invalid_target(request_id, target)
                continue
            if target in ("body", "all"):
                loaded["body"] = False
            if target in ("face", "all"):
                loaded["face"] = False
            _emit(
                {
                    "id": request_id,
                    "ok": True,
                    "op": "unloaded",
                    "target": target,
                    **status(),
                }
            )
        elif op == "infer":
            if MODE == "die_once" and not _has_marker():
                _touch_marker()
                return 3  # die mid-request; the retry sees the marker
            if MODE == "hang_once" and not _has_marker():
                _touch_marker()
                time.sleep(3600)  # hang mid-request; the client must time out
            loaded["body"] = True
            _emit(
                {
                    "id": request_id,
                    "ok": True,
                    "result": {"batch_size": 1, "active_provider": "CPU"},
                    "pose": {"people": [{"root": []}]},
                    "timing_ms": {"total": 12.5, "backbone": 7.0, "mhr_fwd": 1.0},
                    **status(),
                }
            )
        elif op == "face":
            if MODE == "no_face":
                # What a binary built before the face op answers.
                _emit(
                    {
                        "id": request_id,
                        "ok": False,
                        "error": {
                            "type": "RuntimeError",
                            "message": "unknown op: face",
                        },
                    }
                )
                continue
            loaded["face"] = True
            _emit(
                {
                    "id": request_id,
                    "ok": True,
                    "result": {
                        "image": request.get("image_path", ""),
                        "width": 2,
                        "height": 2,
                        "provider": "CPU",
                        "fell_back_to_cpu": False,
                        "faces": [
                            {
                                "score": 0.9,
                                "presence": 0.8,
                                "bbox": [0.0, 0.0, 2.0, 2.0],
                                "landmarks": [[0.0, 0.0, 0.0]],
                                "blendshapes": {"mouthSmileLeft": 0.5},
                            }
                        ],
                    },
                    "timing_ms": {
                        "image_load": 1.0,
                        "pipeline_load": 0.0,
                        "infer": 2.0,
                        "total": 3.0,
                    },
                    **status(),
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
