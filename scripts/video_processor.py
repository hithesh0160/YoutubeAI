"""Local media inspection helpers for the YouTube AI editor."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any


class MediaProcessingError(RuntimeError):
    """Raised when FFmpeg cannot inspect or preview an uploaded video."""


def _binary(env_name: str, fallback: str) -> str:
    configured = os.environ.get(env_name)
    if configured:
        return configured
    resolved = shutil.which(fallback)
    if not resolved:
        raise MediaProcessingError(f"{fallback} was not found on PATH")
    return resolved


def probe_video(video_path: Path) -> dict[str, Any]:
    """Read stream and container metadata with FFprobe."""
    ffprobe = _binary("YTAI_FFPROBE", "ffprobe")
    command = [
        ffprobe,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(video_path),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=180, check=False)
    except subprocess.TimeoutExpired as exc:
        raise MediaProcessingError("FFprobe timed out while inspecting the upload") from exc
    except OSError as exc:
        raise MediaProcessingError(f"Could not start FFprobe: {exc}") from exc
    if result.returncode != 0:
        detail = result.stderr.strip()[-2000:] or "unknown FFprobe error"
        raise MediaProcessingError(f"FFprobe rejected the upload: {detail}")
    try:
        metadata = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise MediaProcessingError("FFprobe returned invalid metadata") from exc

    video_streams = [stream for stream in metadata.get("streams", []) if stream.get("codec_type") == "video"]
    if not video_streams:
        raise MediaProcessingError("The uploaded file has no video stream")

    return metadata


def make_preview(video_path: Path, preview_path: Path, duration_seconds: float | None) -> None:
    """Extract one small local preview frame with FFmpeg."""
    ffmpeg = _binary("YTAI_FFMPEG", "ffmpeg")
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    seek_seconds = max(0.0, (duration_seconds or 0.0) / 2.0)
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{seek_seconds:.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-vf",
        "scale='min(960,iw)':-2",
        "-q:v",
        "3",
        str(preview_path),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=180, check=False)
    except subprocess.TimeoutExpired as exc:
        raise MediaProcessingError("FFmpeg timed out while making the preview") from exc
    except OSError as exc:
        raise MediaProcessingError(f"Could not start FFmpeg: {exc}") from exc
    if result.returncode != 0 or not preview_path.is_file() or preview_path.stat().st_size == 0:
        detail = result.stderr.strip()[-2000:] or "FFmpeg did not create a preview image"
        raise MediaProcessingError(detail)


def summarize_probe(metadata: dict[str, Any]) -> dict[str, Any]:
    """Return the useful, compact media facts for a job receipt."""
    format_info = metadata.get("format", {})
    streams = metadata.get("streams", [])
    video_streams = [stream for stream in streams if stream.get("codec_type") == "video"]
    audio_streams = [stream for stream in streams if stream.get("codec_type") == "audio"]
    video = video_streams[0]
    try:
        duration = float(format_info.get("duration") or video.get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    return {
        "duration_seconds": round(duration, 3),
        "width": video.get("width"),
        "height": video.get("height"),
        "video_codec": video.get("codec_name"),
        "frame_rate": video.get("avg_frame_rate") or video.get("r_frame_rate"),
        "audio_present": bool(audio_streams),
        "audio_codec": audio_streams[0].get("codec_name") if audio_streams else None,
        "container": format_info.get("format_name"),
        "bit_rate": format_info.get("bit_rate"),
    }
