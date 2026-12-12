"""Local, streaming upload endpoint used by the n8n intake workflow."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import logging
import os
import re
import shutil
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

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self) -> None:
        if urlsplit(self.path).path == "/healthz":
            self._send_json(200, {"status": "ok", "service": "youtubeai-intake"})
            return
        self._send_json(404, {"error": "Route not found"})

    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/api/intake":
            self._send_json(404, {"error": "Route not found"})
            return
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
