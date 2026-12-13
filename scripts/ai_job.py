"""Project-scoped job helpers for the local AI stages."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSING_DIR = PROJECT_ROOT / "processing"
METADATA_DIR = PROJECT_ROOT / "output" / "metadata"
JOB_ID_PATTERN = re.compile(r"^[0-9]{8}T[0-9]{6}Z_[0-9a-f]{8}$")


class AIJobError(RuntimeError):
    """Raised when a local AI stage cannot safely process a job."""


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_job(job_id: str, *, require_transcript: bool = False, verify_source: bool = False) -> tuple[Path, Path, Path, dict[str, Any]]:
    if not JOB_ID_PATTERN.fullmatch(job_id):
        raise AIJobError("Invalid job ID")
    work_dir = (PROCESSING_DIR / job_id).resolve()
    if not work_dir.is_relative_to(PROCESSING_DIR.resolve()):
        raise AIJobError("Job directory is outside the project")
    receipt_path = work_dir / "job.json"
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AIJobError("The job receipt is missing or unreadable") from exc
    source_path = (PROJECT_ROOT / str(receipt.get("input_path", ""))).resolve()
    if not source_path.is_relative_to(PROJECT_ROOT.resolve()) or not source_path.is_file():
        raise AIJobError("The job's video is missing or outside the project")
    if verify_source:
        expected_hash = str(receipt.get("sha256", "")).lower()
        if expected_hash and sha256_file(source_path).lower() != expected_hash:
            raise AIJobError("The saved video no longer matches the intake SHA-256")
    if require_transcript:
        transcript_path = (PROJECT_ROOT / str(receipt.get("transcript_path", ""))).resolve()
        if not transcript_path.is_relative_to(PROJECT_ROOT.resolve()) or not transcript_path.is_file():
            raise AIJobError("Run local transcription before selecting highlights")
    return receipt_path, work_dir, source_path, receipt


def update_stage(receipt_path: Path, receipt: dict[str, Any], stage: str, *, status: str | None = None, **fields: Any) -> dict[str, Any]:
    completed = list(receipt.get("completed_stages", []))
    if stage not in completed:
        completed.append(stage)
    pending = [item for item in receipt.get("pending_stages", []) if item != stage]
    updated = {**receipt, **fields, "completed_stages": completed, "pending_stages": pending}
    if status is not None:
        updated["status"] = status
    write_json_atomic(receipt_path, updated)
    metadata_copy = METADATA_DIR / f"{receipt.get('job_id', '')}.json"
    if metadata_copy.parent.exists():
        write_json_atomic(metadata_copy, updated)
    return updated
