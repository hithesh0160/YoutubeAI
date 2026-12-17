"""Local, streaming upload endpoint used by the n8n intake workflow."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit
import unicodedata

from video_processor import MediaProcessingError, make_preview, probe_video, summarize_probe


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_ROOT / "input"
PROCESSING_DIR = PROJECT_ROOT / "processing"
METADATA_DIR = PROJECT_ROOT / "output" / "metadata"
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mpeg", ".mpg", ".ts"}
MAX_CONTEXT_CHARS = 12_000
CHUNK_SIZE = 1024 * 1024
UPLOAD_SLOT = threading.BoundedSemaphore(1)
LOGGER = logging.getLogger("youtubeai.intake")
JOB_ID_PATTERN = re.compile(r"^[0-9]{8}T[0-9]{6}Z_[0-9a-f]{8}$")
PIPELINE_QUEUE: queue.Queue[tuple[str, bool]] = queue.Queue()
PIPELINE_LOCK = threading.Lock()
PIPELINE_STATES: dict[str, str] = {}


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def job_identifier() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]


def safe_filename(original: str) -> str:
    base = Path(original.replace("\\", "/")).name
    extension = Path(base).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Choose a video file with a supported extension (MP4, MOV, MKV, WebM, AVI, M4V, MPEG, MPG, or TS).")
    stem = Path(base).stem
    stem = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode("ascii")
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")[:80] or "video"
    return f"{stem}{extension}"


def parse_context_and_filename(request_target: str) -> tuple[str, str]:
    query = parse_qs(urlsplit(request_target).query, keep_blank_values=True, max_num_fields=4)
    filename_values = query.get("filename")
    if not filename_values or not filename_values[0].strip():
        raise ValueError("The upload filename is missing")
    context = query.get("context", [""])[0]
    if len(context) > MAX_CONTEXT_CHARS:
        raise ValueError(f"Context is too long (maximum {MAX_CONTEXT_CHARS} characters)")
    return filename_values[0], context


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def job_receipt_path(job_id: str) -> Path:
    if not JOB_ID_PATTERN.fullmatch(job_id):
        raise ValueError("Invalid job ID")
    work_dir = (PROCESSING_DIR / job_id).resolve()
    if not work_dir.is_relative_to(PROCESSING_DIR.resolve()):
        raise ValueError("Invalid job ID")
    receipt_path = work_dir / "job.json"
    if not receipt_path.is_file():
        raise FileNotFoundError("Job receipt not found")
    return receipt_path


def read_job_receipt(job_id: str) -> tuple[Path, dict[str, Any]]:
    receipt_path = job_receipt_path(job_id)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if not isinstance(receipt, dict) or receipt.get("job_id") != job_id:
        raise ValueError("Job receipt does not match its job ID")
    return receipt_path, receipt


def save_job_receipt(receipt_path: Path, receipt: dict[str, Any]) -> None:
    job_id = receipt_path.parent.name
    if not JOB_ID_PATTERN.fullmatch(job_id) or receipt.get("job_id") != job_id:
        raise ValueError("Job receipt does not match its job directory")
    write_json_atomic(receipt_path, receipt)
    metadata_path = METADATA_DIR / f"{job_id}.json"
    if metadata_path.is_file():
        write_json_atomic(metadata_path, receipt)


def resolve_contact_sheet_path(receipt: dict[str, Any]) -> Path | None:
    raw_path = receipt.get("contact_sheet_path")
    if not raw_path:
        return None
    candidate = Path(str(raw_path))
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()
    if not resolved.is_relative_to(METADATA_DIR.resolve()) or resolved.suffix.lower() != ".png" or not resolved.is_file():
        return None
    return resolved


def read_publish_summary(receipt: dict[str, Any]) -> dict[str, Any] | None:
    raw_path = receipt.get("publish_metadata_path")
    if not raw_path:
        return None
    candidate = Path(str(raw_path))
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()
    if not resolved.is_relative_to(PROCESSING_DIR.resolve()) or not resolved.is_file():
        return None
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    tags_raw = payload.get("tags", [])
    tags = [str(tag) for tag in tags_raw if isinstance(tag, str)] if isinstance(tags_raw, list) else []
    return {
        "title": str(payload.get("title", "")).strip(),
        "description": str(payload.get("description", "")).strip(),
        "tags": tags,
        "visibility": str(payload.get("visibility", "unlisted")).strip(),
    }


def public_job_status(receipt: dict[str, Any]) -> dict[str, Any]:
    fields = (
        "job_id", "status", "pipeline_status", "created_at", "pipeline_queued_at", "pipeline_started_at",
        "pipeline_finished_at", "completed_stages", "pending_stages", "media",
        "preview_path", "scene_analysis_path", "edit_plan_path", "publish_metadata_path",
        "quality", "render_path", "contact_sheet_path", "contact_sheet_error",
        "pipeline_log_path", "pipeline_error",
    )
    summary = {key: receipt[key] for key in fields if key in receipt}
    if resolve_contact_sheet_path(receipt) is not None and "job_id" in receipt:
        summary["contact_sheet_url"] = f"/api/jobs/{receipt['job_id']}/contact-sheet"
    publish_summary = read_publish_summary(receipt)
    if publish_summary is not None:
        summary["publish_summary"] = publish_summary
    return summary


def recover_interrupted_jobs() -> None:
    """Mark work interrupted by a server restart so it can be explicitly retried."""
    for receipt_path in PROCESSING_DIR.glob("*/job.json"):
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            if receipt.get("status") not in {"queued", "processing"}:
                continue
            receipt.update({
                "status": "failed",
                "pipeline_status": "failed",
                "pipeline_error": "The local service restarted before this job finished. Requeue it with POST /api/process.",
                "pipeline_finished_at": utc_timestamp(),
            })
            save_job_receipt(receipt_path, receipt)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            LOGGER.warning("Could not recover interrupted job receipt %s: %s", receipt_path.name, exc)


def enqueue_pipeline(job_id: str, overwrite: bool = False) -> tuple[dict[str, Any], bool]:
    """Queue one sequential local pipeline run and return its current receipt."""
    with PIPELINE_LOCK:
        receipt_path, receipt = read_job_receipt(job_id)
        if receipt.get("status") == "rendered" and receipt.get("render_path"):
            rendered_path = (PROJECT_ROOT / receipt["render_path"]).resolve()
            if rendered_path.is_relative_to(PROJECT_ROOT.resolve()) and rendered_path.is_file():
                return receipt, False

        if job_id in PIPELINE_STATES:
            return receipt, False

        receipt.update({
            "status": "queued",
            "pipeline_status": "queued",
            "pipeline_queued_at": utc_timestamp(),
            "pipeline_started_at": None,
            "pipeline_finished_at": None,
            "pipeline_error": None,
            "pipeline_log_path": f"processing/{job_id}/pipeline.log",
        })
        save_job_receipt(receipt_path, receipt)
        PIPELINE_STATES[job_id] = "queued"
        PIPELINE_QUEUE.put((job_id, overwrite))
        return receipt, True


def run_pipeline_worker() -> None:
    """Run full editing jobs one at a time to limit GPU memory use."""
    while True:
        job_id, overwrite = PIPELINE_QUEUE.get()
        try:
            with PIPELINE_LOCK:
                PIPELINE_STATES[job_id] = "processing"
                receipt_path, receipt = read_job_receipt(job_id)
                receipt.update({"status": "processing", "pipeline_status": "processing", "pipeline_started_at": utc_timestamp()})
                save_job_receipt(receipt_path, receipt)

            log_path = PROCESSING_DIR / job_id / "pipeline.log"
            command = [sys.executable, str(PROJECT_ROOT / "scripts" / "process_job.py"), "--job-id", job_id]
            if overwrite:
                command.append("--overwrite")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            LOGGER.info("Starting local AI pipeline for %s", job_id)
            with log_path.open("ab") as log_handle:
                log_handle.write(f"\n[{utc_timestamp()}] Starting local AI pipeline\n".encode("utf-8"))
                log_handle.flush()
                result = subprocess.run(command, cwd=PROJECT_ROOT, stdout=log_handle, stderr=subprocess.STDOUT, check=False)

            with PIPELINE_LOCK:
                receipt_path, receipt = read_job_receipt(job_id)
                receipt["pipeline_finished_at"] = utc_timestamp()
                if result.returncode != 0 or receipt.get("status") != "rendered" or "rendering" not in receipt.get("completed_stages", []):
                    receipt.update({
                        "status": "failed",
                        "pipeline_status": "failed",
                        "pipeline_error": "A local processing stage failed or did not produce a validated render. See pipeline.log for details.",
                        "pipeline_exit_code": result.returncode,
                    })
                    LOGGER.error("Local AI pipeline failed or ended without a validated render for %s (exit %s)", job_id, result.returncode)
                else:
                    receipt["pipeline_status"] = "complete"
                    receipt.pop("pipeline_error", None)
                    receipt.pop("pipeline_exit_code", None)
                    LOGGER.info("Local AI pipeline finished for %s with status %s", job_id, receipt.get("status"))
                save_job_receipt(receipt_path, receipt)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            LOGGER.exception("Local AI pipeline could not run for %s", job_id)
            try:
                with PIPELINE_LOCK:
                    receipt_path, receipt = read_job_receipt(job_id)
                    receipt.update({
                        "status": "failed",
                        "pipeline_status": "failed",
                        "pipeline_finished_at": utc_timestamp(),
                        "pipeline_error": "The local processing worker could not complete this job. See the service log.",
                    })
                    save_job_receipt(receipt_path, receipt)
            except (OSError, ValueError, json.JSONDecodeError):
                LOGGER.error("Could not save failure state for %s: %s", job_id, exc)
        finally:
            with PIPELINE_LOCK:
                PIPELINE_STATES.pop(job_id, None)
            PIPELINE_QUEUE.task_done()


def start_pipeline_worker() -> None:
    recover_interrupted_jobs()
    worker = threading.Thread(target=run_pipeline_worker, name="youtubeai-pipeline", daemon=True)
    worker.start()


def process_upload(video_path: Path, original_filename: str, context: str, size_bytes: int, sha256: str) -> dict[str, Any]:
    job_id = video_path.stem.split("__", 1)[0]
    work_dir = PROCESSING_DIR / job_id
    work_dir.mkdir(parents=True, exist_ok=True)
    context_path = work_dir / "context.txt"
    context_path.write_text(context, encoding="utf-8", newline="\n")

    probe = probe_video(video_path)
    media = summarize_probe(probe)
    preview_path = METADATA_DIR / f"{job_id}_preview.jpg"
    preview_error: str | None = None
    try:
        make_preview(video_path, preview_path, media.get("duration_seconds"))
    except MediaProcessingError as exc:
        preview_error = str(exc)
        LOGGER.warning("Preview generation failed for %s: %s", job_id, exc)

    receipt: dict[str, Any] = {
        "job_id": job_id,
        "status": "ingested",
        "pipeline_status": "not_queued",
        "created_at": utc_timestamp(),
        "original_filename": original_filename,
        "input_path": str(video_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "size_bytes": size_bytes,
        "sha256": sha256,
        "context_provided": bool(context.strip()),
        "context_path": str(context_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "media": media,
        "preview_path": str(preview_path.relative_to(PROJECT_ROOT)).replace("\\", "/") if preview_error is None else None,
        "preview_error": preview_error,
        "completed_stages": ["upload_saved", "ffprobe_metadata"],
        "pending_stages": ["transcription", "scene_analysis", "clip_selection", "rendering"],
    }
    if preview_error is None:
        receipt["completed_stages"].append("preview_frame")
    write_json_atomic(work_dir / "job.json", receipt)
    write_json_atomic(METADATA_DIR / f"{job_id}.json", receipt)
    return receipt


class IntakeServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 5

    def __init__(self, address: tuple[str, int], handler: type[BaseHTTPRequestHandler], token: str, max_upload_bytes: int):
        super().__init__(address, handler)
        self.intake_token = token
        self.max_upload_bytes = max_upload_bytes


class IntakeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: IntakeServer

    def log_message(self, format: str, *args: Any) -> None:
        # The context rides in the query string, so never log the raw request target.
        path = urlsplit(self.path).path
        LOGGER.info("%s - %s %s", self.client_address[0], self.command, path)

    def _authorized(self) -> bool:
        expected = self.server.intake_token
        if not expected:
            return self.client_address[0] in {"127.0.0.1", "::1"}
        supplied = self.headers.get("X-Intake-Token", "")
        return hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8"))

    def handle_expect_100(self) -> bool:
        if not self._authorized():
            self._send_json(401, {"error": "Invalid or missing X-Intake-Token"})
            return False
        self.send_response_only(100)
        self.end_headers()
        return True

    def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", body)

    def _handle_contact_sheet(self, job_id: str) -> None:
        try:
            _receipt_path, receipt = read_job_receipt(job_id)
        except ValueError:
            self._send_json(400, {"error": "Invalid job ID"})
            return
        except FileNotFoundError:
            self._send_json(404, {"error": "Job not found"})
            return
        except (OSError, json.JSONDecodeError):
            self._send_json(500, {"error": "Job receipt could not be read"})
            return
        sheet_path = resolve_contact_sheet_path(receipt)
        if sheet_path is None:
            self._send_json(404, {"error": "Contact sheet not found"})
            return
        try:
            data = sheet_path.read_bytes()
        except OSError:
            self._send_json(500, {"error": "Contact sheet could not be read"})
            return
        self._send_bytes(200, "image/png", data)

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/healthz":
            self._send_json(200, {"status": "ok", "service": "youtubeai-intake"})
            return
        if path.startswith("/api/jobs/"):
            if not self._authorized():
                self._send_json(401, {"error": "Invalid or missing X-Intake-Token"})
                return
            tail = path.removeprefix("/api/jobs/")
            if tail.endswith("/contact-sheet"):
                self._handle_contact_sheet(tail.removesuffix("/contact-sheet"))
                return
            job_id = tail
            try:
                _receipt_path, receipt = read_job_receipt(job_id)
            except ValueError:
                self._send_json(400, {"error": "Invalid job ID"})
                return
            except FileNotFoundError:
                self._send_json(404, {"error": "Job not found"})
                return
            except (OSError, json.JSONDecodeError):
                self._send_json(500, {"error": "Job receipt could not be read"})
                return
            self._send_json(200, public_job_status(receipt))
            return
        self._send_json(404, {"error": "Route not found"})

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path == "/api/process":
            self._handle_process()
            return
        if path != "/api/intake":
            self._send_json(404, {"error": "Route not found"})
            return
        self._handle_intake()

    def _handle_process(self) -> None:
        if not self._authorized():
            self._send_json(401, {"error": "Invalid or missing X-Intake-Token"})
            return
        if self.headers.get_content_type().lower() != "application/json":
            self._send_json(415, {"error": "Content-Type must be application/json"})
            return
        try:
            content_length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._send_json(411, {"error": "A valid Content-Length header is required"})
            return
        if content_length <= 0 or content_length > 4096:
            self._send_json(413 if content_length > 4096 else 400, {"error": "The JSON request must be between 1 and 4096 bytes"})
            return
        try:
            payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("JSON body must be an object")
            job_id = str(payload.get("job_id", ""))
            overwrite = payload.get("overwrite", False)
            if not isinstance(overwrite, bool):
                raise ValueError("overwrite must be true or false")
            receipt, queued = enqueue_pipeline(job_id, overwrite)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            self._send_json(400, {"error": str(exc) or "Invalid JSON request"})
            return
        except FileNotFoundError:
            self._send_json(404, {"error": "Job not found"})
            return
        except OSError:
            self._send_json(500, {"error": "Job could not be queued"})
            return
        response = public_job_status(receipt)
        response["queued_now"] = queued
        status = 202 if receipt.get("status") in {"queued", "processing"} else 200
        self._send_json(status, response)

    def _handle_intake(self) -> None:
        if not self._authorized():
            self._send_json(401, {"error": "Invalid or missing X-Intake-Token"})
            return
        if self.headers.get("Transfer-Encoding"):
            self._send_json(411, {"error": "A Content-Length header is required for streamed video uploads"})
            return
        raw_length = self.headers.get("Content-Length")
        try:
            content_length = int(raw_length or "")
        except ValueError:
            self._send_json(411, {"error": "A valid Content-Length header is required"})
            return
        if content_length <= 0:
            self._send_json(400, {"error": "The uploaded video is empty"})
            return
        if content_length > self.server.max_upload_bytes:
            self._send_json(413, {"error": f"Upload exceeds the configured {self.server.max_upload_bytes} byte limit"})
            return
        content_type = self.headers.get_content_type().lower()
        if content_type not in {"application/octet-stream", "application/mp4"} and not content_type.startswith("video/"):
            self._send_json(415, {"error": f"Unsupported video content type: {content_type}"})
            return
        try:
            original_filename, context = parse_context_and_filename(self.path)
            safe_name = safe_filename(original_filename)
        except (ValueError, UnicodeError) as exc:
            self._send_json(400, {"error": str(exc)})
            return

        if not UPLOAD_SLOT.acquire(blocking=False):
            self._send_json(429, {"error": "Another video is being processed; retry after it completes"})
            return

        job_id = job_identifier()
        temporary_path = INPUT_DIR / f".{job_id}.uploading"
        final_path = INPUT_DIR / f"{job_id}__{safe_name}"
        digest = hashlib.sha256()
        bytes_written = 0
        self.connection.settimeout(3600)
        try:
            INPUT_DIR.mkdir(parents=True, exist_ok=True)
            METADATA_DIR.mkdir(parents=True, exist_ok=True)
            with temporary_path.open("xb") as handle:
                remaining = content_length
                while remaining:
                    chunk = self.rfile.read(min(CHUNK_SIZE, remaining))
                    if not chunk:
                        raise ConnectionError("Upload ended before Content-Length bytes arrived")
                    handle.write(chunk)
                    digest.update(chunk)
                    bytes_written += len(chunk)
                    remaining -= len(chunk)
                handle.flush()
                os.fsync(handle.fileno())

            # FFprobe validation is done against the temporary file so invalid media is discarded.
            probe_video(temporary_path)
            os.replace(temporary_path, final_path)
            receipt = process_upload(final_path, original_filename, context, bytes_written, digest.hexdigest())
            self._send_json(201, receipt)
        except MediaProcessingError as exc:
            temporary_path.unlink(missing_ok=True)
            self._send_json(422, {"error": str(exc)})
        except (OSError, ConnectionError, TimeoutError) as exc:
            temporary_path.unlink(missing_ok=True)
            LOGGER.error("Upload failed for %s: %s", job_id, exc)
            self._send_json(500, {"error": "The local upload could not be saved or processed"})
        finally:
            UPLOAD_SLOT.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Receive n8n video uploads and process their local metadata")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address; use 0.0.0.0 when n8n runs in Docker")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--max-upload-gib", type=float, default=100.0, help="Maximum request size in GiB")
    args = parser.parse_args()
    token = os.environ.get("YTAI_INTAKE_TOKEN", "")
    if args.host not in {"127.0.0.1", "localhost", "::1"} and not token:
        parser.error("Set YTAI_INTAKE_TOKEN before binding beyond loopback")
    if args.max_upload_gib <= 0:
        parser.error("--max-upload-gib must be greater than zero")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for folder in (INPUT_DIR, PROCESSING_DIR, METADATA_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    start_pipeline_worker()
    server = IntakeServer((args.host, args.port), IntakeHandler, token, int(args.max_upload_gib * (1024**3)))
    LOGGER.info("Local video intake listening on %s:%s", args.host, args.port)
    LOGGER.info("Files are stored under %s", INPUT_DIR)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        LOGGER.info("Stopping local video intake")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
