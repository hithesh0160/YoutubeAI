"""Transcribe an ingested video with a local Faster-Whisper model."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSING_DIR = PROJECT_ROOT / "processing"
METADATA_DIR = PROJECT_ROOT / "output" / "metadata"
JOB_ID_PATTERN = re.compile(r"^[0-9]{8}T[0-9]{6}Z_[0-9a-f]{8}$")
MODEL_ALIASES = {"tiny", "base", "small", "medium", "large-v1", "large-v2", "large-v3", "large-v3-turbo"}


class TranscriptionError(RuntimeError):
    """Raised when a job cannot be transcribed safely."""


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ffmpeg_binary() -> str:
    configured = os.environ.get("YTAI_FFMPEG")
    binary = configured or shutil.which("ffmpeg")
    if not binary:
        raise TranscriptionError("FFmpeg was not found on PATH")
    return binary


def prepare_cuda_dll_search(device: str) -> list[Any]:
    """Register this project's CUDA DLL folder for this process on Windows."""
    if os.name != "nt" or device.lower() == "cpu" or not hasattr(os, "add_dll_directory"):
        return []
    directory = Path(os.environ.get("YTAI_CUDA_LIB_DIR", PROJECT_ROOT / "cuda-libs")).expanduser()
    if not directory.is_dir():
        raise TranscriptionError(f"CUDA DLL directory was not found: {directory}")
    try:
        resolved = str(directory.resolve())
        # Some Windows DLL loaders used by CTranslate2 still consult PATH even
        # when AddDllDirectory has registered the directory. This affects only
        # this Python process, not the user's system or persistent environment.
        path_entries = os.environ.get("PATH", "").split(os.pathsep)
        if os.path.normcase(resolved) not in {os.path.normcase(item) for item in path_entries if item}:
            os.environ["PATH"] = resolved + os.pathsep + os.environ.get("PATH", "")
        return [os.add_dll_directory(resolved)]
    except OSError as exc:
        raise TranscriptionError(f"Could not register the local CUDA DLL directory: {exc}") from exc


def decode_audio(source_path: Path, work_dir: Path, duration_seconds: float) -> Any:
    """Decode with FFmpeg, bypassing PyAV and keeping audio at 16 kHz mono."""
    try:
        import numpy as np
    except ImportError as exc:
        raise TranscriptionError("NumPy is not installed in this Python environment") from exc

    file_descriptor, temporary_name = tempfile.mkstemp(prefix=".whisper-audio-", suffix=".wav", dir=work_dir)
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    command = [
        ffmpeg_binary(),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source_path),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(temporary_path),
    ]
    timeout = max(300.0, min(6 * 60 * 60, duration_seconds * 5 + 60))
    try:
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
        except subprocess.TimeoutExpired as exc:
            raise TranscriptionError("FFmpeg timed out while decoding the audio") from exc
        except OSError as exc:
            raise TranscriptionError(f"Could not start FFmpeg: {exc}") from exc
        if result.returncode != 0 or not temporary_path.is_file() or temporary_path.stat().st_size <= 44:
            detail = result.stderr.strip()[-1500:] or "FFmpeg produced no audio samples"
            raise TranscriptionError(f"FFmpeg could not decode the video's audio: {detail}")
        try:
            with wave.open(str(temporary_path), "rb") as handle:
                if handle.getnchannels() != 1 or handle.getframerate() != 16000 or handle.getsampwidth() != 2:
                    raise TranscriptionError("FFmpeg produced audio with an unexpected format")
                pcm = handle.readframes(handle.getnframes())
        except (OSError, wave.Error) as exc:
            raise TranscriptionError("The temporary FFmpeg audio file could not be read") from exc
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
        samples *= 1.0 / 32768.0
        if samples.size == 0:
            raise TranscriptionError("The video has no decodable audio samples")
        return samples
    finally:
        temporary_path.unlink(missing_ok=True)


def timestamp(seconds: float, vtt: bool = False) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, millis = divmod(remainder, 1000)
    separator = "." if vtt else ","
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}{separator}{millis:03d}"


def make_srt(segments: list[dict[str, Any]]) -> str:
    cues = []
    for segment in segments:
        text = segment["text"].strip()
        if not text:
            continue
        cues.append(
            f"{len(cues) + 1}\n{timestamp(segment['start'])} --> {timestamp(segment['end'])}\n{text}\n"
        )
    return "\n".join(cues)


def make_vtt(segments: list[dict[str, Any]]) -> str:
    cues = []
    for segment in segments:
        text = segment["text"].strip()
        if not text:
            continue
        cues.append(
            f"{timestamp(segment['start'], vtt=True)} --> {timestamp(segment['end'], vtt=True)}\n{text}\n"
        )
    return "WEBVTT\n\n" + "\n".join(cues)


def model_reference(model_name: str) -> str:
    supplied_path = Path(model_name).expanduser()
    if supplied_path.is_dir():
        return str(supplied_path.resolve())
    if model_name in MODEL_ALIASES:
        return f"Systran/faster-whisper-{model_name}"
    return model_name


def job_paths(job_id: str) -> tuple[Path, Path, Path]:
    if not JOB_ID_PATTERN.fullmatch(job_id):
        raise TranscriptionError("Invalid job ID")
    work_dir = (PROCESSING_DIR / job_id).resolve()
    if not work_dir.is_relative_to(PROCESSING_DIR.resolve()):
        raise TranscriptionError("Job directory is outside the project")
    receipt_path = work_dir / "job.json"
    if not receipt_path.is_file():
        raise TranscriptionError(f"Job receipt was not found: {receipt_path.relative_to(PROJECT_ROOT)}")
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TranscriptionError("The job receipt is unreadable") from exc
    source = (PROJECT_ROOT / receipt.get("input_path", "")).resolve()
    if not source.is_relative_to(PROJECT_ROOT.resolve()) or not source.is_file():
        raise TranscriptionError("The job's video path is missing or outside the project")
    return receipt_path, work_dir, source


def main() -> int:
    parser = argparse.ArgumentParser(description="Transcribe one local video intake job")
    parser.add_argument("--job-id", required=True, help="Job ID from the intake receipt")
    parser.add_argument("--model", default=os.environ.get("YTAI_WHISPER_MODEL", "small"), help="Cached Whisper size or local model directory (default: small)")
    parser.add_argument("--language", default=None, help="Language code such as en; auto-detect when omitted")
    parser.add_argument("--device", default="cuda", help="Faster-Whisper device (default: cuda)")
    parser.add_argument("--compute-type", default="float16", help="Model precision (default: float16)")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true", help="Replace existing transcript files")
    args = parser.parse_args()

    if args.beam_size < 1:
        parser.error("--beam-size must be at least 1")
    try:
        receipt_path, work_dir, source_path = job_paths(args.job_id)
        receipt: dict[str, Any] = json.loads(receipt_path.read_text(encoding="utf-8"))
        media = receipt.get("media") or {}
        if not media.get("audio_present"):
            raise TranscriptionError("The video receipt reports no audio stream")
        for key in ("transcript_path", "subtitle_srt_path", "subtitle_vtt_path"):
            output_rel = receipt.get(key)
            if output_rel:
                existing = (PROJECT_ROOT / output_rel).resolve()
                if existing.is_file() and not args.overwrite:
                    raise TranscriptionError("Transcript outputs already exist; pass --overwrite to replace them")

        expected_hash = str(receipt.get("sha256", "")).lower()
        if expected_hash and sha256_file(source_path).lower() != expected_hash:
            raise TranscriptionError("The saved video no longer matches the intake SHA-256")

        audio_samples = decode_audio(source_path, work_dir, float(media.get("duration_seconds") or 0.0))
        _cuda_dll_handles = prepare_cuda_dll_search(args.device)
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise TranscriptionError("faster-whisper is not installed in this Python environment") from exc

        model_name = args.model
        model = WhisperModel(
            model_reference(model_name),
            device=args.device,
            compute_type=args.compute_type,
            num_workers=1,
            local_files_only=True,
        )
        segments_iter, info = model.transcribe(
            audio_samples,
            language=args.language,
            beam_size=args.beam_size,
            word_timestamps=True,
            vad_filter=True,
        )

        segments: list[dict[str, Any]] = []
        word_count = 0
        for segment in segments_iter:
            start = max(0.0, float(segment.start))
            end = max(start, float(segment.end))
            if not math.isfinite(start) or not math.isfinite(end):
                continue
            words = []
            for word in segment.words or []:
                raw_start = float(word.start)
                raw_end = float(word.end)
                if not math.isfinite(raw_start) or not math.isfinite(raw_end):
                    continue
                # Faster-Whisper can attach punctuation or a boundary token to
                # a zero-width interval. Keep the full segment text, but omit
                # that token from the word-timed list instead of inventing time.
                word_start = max(start, 0.0, raw_start)
                word_end = min(end, raw_end)
                if word_end <= word_start:
                    continue
                word_item = {
                    "start": round(word_start, 3),
                    "end": round(word_end, 3),
                    "text": word.word,
                }
                if word.probability is not None:
                    word_item["probability"] = round(float(word.probability), 4)
                words.append(word_item)
            word_count += len(words)
            segments.append({
                "id": len(segments),
                "start": round(start, 3),
                "end": round(end, 3),
                "text": segment.text,
                "words": words,
            })

        language = info.language or args.language or "und"
        detected_probability = float(info.language_probability) if info.language_probability is not None else None
        transcript_rel = f"processing/{args.job_id}/transcript.json"
        srt_rel = f"processing/{args.job_id}/subtitles.srt"
        vtt_rel = f"processing/{args.job_id}/subtitles.vtt"
        transcript = {
            "job_id": args.job_id,
            "source_path": receipt["input_path"],
            "model": model_name,
            "device": args.device,
            "compute_type": args.compute_type,
            "language": language,
            "language_probability": round(detected_probability, 4) if detected_probability is not None else None,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "segments": segments,
        }
        write_json_atomic(PROJECT_ROOT / transcript_rel, transcript)
        write_text_atomic(PROJECT_ROOT / srt_rel, make_srt(segments))
        write_text_atomic(PROJECT_ROOT / vtt_rel, make_vtt(segments))

        completed = list(receipt.get("completed_stages", []))
        if "transcription" not in completed:
            completed.append("transcription")
        pending = [stage for stage in receipt.get("pending_stages", []) if stage != "transcription"]
        receipt.update({
            "status": "transcribed",
            "completed_stages": completed,
            "pending_stages": pending,
            "transcript_path": transcript_rel,
            "subtitle_srt_path": srt_rel,
            "subtitle_vtt_path": vtt_rel,
            "transcription": {
                "model": model_name,
                "device": args.device,
                "compute_type": args.compute_type,
                "language": language,
                "segment_count": len(segments),
                "word_count": word_count,
                "duration_seconds": round(float(info.duration), 3),
            },
        })
        write_json_atomic(receipt_path, receipt)
        metadata_receipt_path = METADATA_DIR / f"{args.job_id}.json"
        if metadata_receipt_path.is_file():
            write_json_atomic(metadata_receipt_path, receipt)
        print(json.dumps({
            "job_id": args.job_id,
            "status": receipt["status"],
            "language": language,
            "segment_count": len(segments),
            "word_count": word_count,
            "transcript_path": transcript_rel,
            "subtitle_srt_path": srt_rel,
            "subtitle_vtt_path": vtt_rel,
            "pending_stages": pending,
        }, ensure_ascii=False))
        return 0
    except (TranscriptionError, OSError, ValueError, RuntimeError) as exc:
        print(f"Transcription failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
