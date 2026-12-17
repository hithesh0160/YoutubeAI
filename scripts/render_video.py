"""Render a local edit plan through the pinned ffmpeg-skill project renderer."""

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
from pathlib import Path
from typing import Any

from video_processor import MediaProcessingError, probe_video, summarize_probe


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSING_DIR = PROJECT_ROOT / "processing"
METADATA_DIR = PROJECT_ROOT / "output" / "metadata"
SHORTS_DIR = PROJECT_ROOT / "output" / "shorts"
SKILL_ROOT = PROJECT_ROOT / "vendor" / "ffmpeg-skill"
RENDER_SCRIPT = SKILL_ROOT / "scripts" / "render.py"
LOOK_SCRIPT = SKILL_ROOT / "scripts" / "look.py"
JOB_ID_PATTERN = re.compile(r"^[0-9]{8}T[0-9]{6}Z_[0-9a-f]{8}$")
MAX_CLIPS_PER_RENDER = 20
PINNED_SKILL_VERSION = "4.40.16"
PINNED_SKILL_COMMIT = "041d3f3a8ef97c76a248ea68db72eff2271f3cf9"


class RenderJobError(RuntimeError):
    """Raised when a local render plan is invalid or rendering fails."""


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


def srt_time(seconds: float) -> str:
    millis = max(0, round(seconds * 1000))
    hours, remainder = divmod(millis, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d},{millis:03d}"


def resolve_project_path(value: str | Path, label: str, must_exist: bool = False) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    resolved = path.resolve()
    if not resolved.is_relative_to(PROJECT_ROOT.resolve()):
        raise RenderJobError(f"{label} must stay inside the project directory")
    if must_exist and not resolved.is_file():
        raise RenderJobError(f"{label} was not found: {resolved.relative_to(PROJECT_ROOT)}")
    return resolved


def load_job(job_id: str) -> tuple[Path, dict[str, Any], Path, Path]:
    if not JOB_ID_PATTERN.fullmatch(job_id):
        raise RenderJobError("Invalid job ID")
    work_dir = (PROCESSING_DIR / job_id).resolve()
    if not work_dir.is_relative_to(PROCESSING_DIR.resolve()):
        raise RenderJobError("Job directory is outside the project")
    receipt_path = work_dir / "job.json"
    if not receipt_path.is_file():
        raise RenderJobError(f"Job receipt is missing: {receipt_path.relative_to(PROJECT_ROOT)}")
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RenderJobError("Job receipt is unreadable") from exc
    source_path = resolve_project_path(receipt.get("input_path", ""), "job input", must_exist=True)
    return work_dir, receipt, receipt_path, source_path


def load_plan(path: Path, duration: float) -> tuple[dict[str, Any], list[dict[str, float | str]]]:
    try:
        plan = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RenderJobError(f"Edit plan is unreadable: {path.relative_to(PROJECT_ROOT)}") from exc
    if not isinstance(plan, dict):
        raise RenderJobError("Edit plan must be a JSON object")
    unknown = set(plan) - {"clips", "captions", "fit", "width", "fps"}
    if unknown:
        raise RenderJobError(f"Unsupported edit plan fields: {', '.join(sorted(unknown))}")
    clips = plan.get("clips")
    if not isinstance(clips, list) or not clips:
        raise RenderJobError("Edit plan must contain a non-empty clips array")
    if len(clips) > MAX_CLIPS_PER_RENDER:
        raise RenderJobError(f"An edit plan may contain at most {MAX_CLIPS_PER_RENDER} clips")

    normalized: list[dict[str, float | str]] = []
    for index, item in enumerate(clips, start=1):
        if not isinstance(item, dict) or set(item) - {"start", "end"}:
            raise RenderJobError(f"clips[{index - 1}] must contain only start and end seconds")
        try:
            start = float(item["start"])
            end = float(item["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RenderJobError(f"clips[{index - 1}] needs numeric start and end seconds") from exc
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end - start < 0.25:
            raise RenderJobError(f"clips[{index - 1}] must have finite times and be at least 0.25 seconds long")
        if end > duration:
            raise RenderJobError(f"clips[{index - 1}] ends beyond the {duration:.3f} second source")
        item_out: dict[str, float | str] = {"start": start, "end": end}
        normalized.append(item_out)

    fit = plan.get("fit", "blur")
    if not isinstance(fit, str) or fit not in {"blur", "crop", "pad"}:
        raise RenderJobError("fit must be one of: blur, crop, pad")
    captions = plan.get("captions", True)
    if not isinstance(captions, bool):
        raise RenderJobError("captions must be true or false")
    width = plan.get("width", 1080)
    fps = plan.get("fps", 30)
    if isinstance(width, bool) or not isinstance(width, int) or width < 360 or width > 2160 or width % 2:
        raise RenderJobError("width must be an even integer between 360 and 2160")
    if isinstance(fps, bool) or not isinstance(fps, int) or fps < 1 or fps > 60:
        raise RenderJobError("fps must be an integer between 1 and 60")
    return {**plan, "fit": fit, "width": width, "fps": fps, "captions": captions}, normalized


def captions_for_edit(transcript_path: Path, clips: list[dict[str, float | str]]) -> str:
    try:
        transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RenderJobError("The job transcript is unreadable") from exc
    segments = transcript.get("segments")
    if not isinstance(segments, list):
        raise RenderJobError("The job transcript has no segment list")

    cues: list[str] = []
    timeline_offset = 0.0
    for clip in clips:
        clip_start = float(clip["start"])
        clip_end = float(clip["end"])
        for segment in segments:
            words = segment.get("words") or []
            selected: list[dict[str, Any]] = []
            for word in words:
                try:
                    start = float(word["start"])
                    end = float(word["end"])
                    text = word["text"]
                except (KeyError, TypeError, ValueError):
                    continue
                if not isinstance(text, str) or not text.strip() or end <= start:
                    continue
                if start >= clip_start and end <= clip_end:
                    selected.append({"start": start, "end": end, "text": text})
            if selected:
                cue_text = "".join(word["text"] for word in selected).strip()
                cue_start = timeline_offset + selected[0]["start"] - clip_start
                cue_end = timeline_offset + selected[-1]["end"] - clip_start
            else:
                # Keep a segment caption only when the whole segment lies in the selected range.
                try:
                    start = float(segment["start"])
                    end = float(segment["end"])
                    cue_text = str(segment.get("text", "")).strip()
                except (KeyError, TypeError, ValueError):
                    continue
                if start < clip_start or end > clip_end or not cue_text:
                    continue
                cue_start = timeline_offset + start - clip_start
                cue_end = timeline_offset + end - clip_start
            if cue_end > cue_start:
                cues.append(f"{len(cues) + 1}\n{srt_time(cue_start)} --> {srt_time(cue_end)}\n{cue_text}\n")
        timeline_offset += clip_end - clip_start
    if not cues:
        raise RenderJobError("No transcript captions fall inside these clip ranges; set captions to false or adjust the ranges")
    return "\n".join(cues)


def ffmpeg_binary() -> str:
    configured = os.environ.get("YTAI_FFMPEG")
    binary = configured or shutil.which("ffmpeg")
    if not binary:
        raise RenderJobError("FFmpeg was not found on PATH")
    return binary

def decode_check(output_path: Path, duration: float) -> None:
    command = [ffmpeg_binary(), "-nostdin", "-hide_banner", "-v", "error", "-i", str(output_path), "-f", "null", "-"]
    timeout = max(180, min(6 * 60 * 60, duration * 3 + 60))
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RenderJobError("FFmpeg timed out while decoding the rendered output") from exc
    except OSError as exc:
        raise RenderJobError(f"Could not start FFmpeg to validate the render: {exc}") from exc
    if result.returncode != 0:
        detail = result.stderr.strip()[-1500:] or "FFmpeg could not decode the rendered output"
        raise RenderJobError(detail)


def generate_contact_sheet(
    output_path: Path,
    sheet_path: Path,
    environment: dict[str, str],
    timeout: int = 120,
) -> tuple[str | None, str | None]:
    """Generate a 3x2 vertical Shorts contact sheet with safe-zone overlays via ffmpeg-skill look.py."""
    if not LOOK_SCRIPT.is_file():
        return None, "ffmpeg-skill look.py is missing from the submodule"
    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(LOOK_SCRIPT),
        str(output_path),
        "--tiles", "3x2",
        "--width", "1080",
        "--safe", "shorts",
        "--json-brief",
        "--overwrite",
        "-o", str(sheet_path),
    ]
    try:
        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        sheet_path.unlink(missing_ok=True)
        return None, f"Could not generate contact sheet: {exc}"
    if result.returncode != 0 or not sheet_path.is_file() or sheet_path.stat().st_size == 0:
        sheet_path.unlink(missing_ok=True)
        detail = result.stderr.strip()[-500:] or result.stdout.strip()[-500:] or "look.py failed"
        return None, detail
    return str(sheet_path.relative_to(PROJECT_ROOT)).replace("\\", "/"), None


def load_skill_version() -> str:
    package_path = SKILL_ROOT / "package.json"
    if not package_path.is_file():
        raise RenderJobError("ffmpeg-skill submodule is missing; run: git submodule update --init --recursive")
    try:
        package = json.loads(package_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RenderJobError("ffmpeg-skill package metadata is unreadable") from exc
    version = str(package.get("version", ""))
    if version != PINNED_SKILL_VERSION:
        raise RenderJobError(f"Expected pinned ffmpeg-skill {PINNED_SKILL_VERSION}, found {version or 'unknown'}")
    if not RENDER_SCRIPT.is_file():
        raise RenderJobError("ffmpeg-skill render.py is missing from the submodule")
    git = shutil.which("git")
    if not git:
        raise RenderJobError("Git is required to verify the pinned ffmpeg-skill submodule revision")
    revision = subprocess.run(
        [git, "-C", str(SKILL_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if revision.returncode != 0 or revision.stdout.strip() != PINNED_SKILL_COMMIT:
        actual = revision.stdout.strip() or "unknown"
        raise RenderJobError(f"Expected ffmpeg-skill commit {PINNED_SKILL_COMMIT}, found {actual}")
    return version


def main() -> int:
    parser = argparse.ArgumentParser(description="Render a job edit plan into one captioned YouTube Short")
    parser.add_argument("--job-id", required=True, help="Job ID from the local intake receipt")
    parser.add_argument("--plan", help="Edit plan JSON (default: processing/<job-id>/edit_plan.json)")
    parser.add_argument("--output", help="Output MP4 path inside the project (default: output/shorts/<job-id>_short.mp4)")
    parser.add_argument("--captions", choices=("on", "off"), help="Override plan captions setting")
    parser.add_argument("--dry-run", action="store_true", help="Ask ffmpeg-skill to report its plan without rendering")
    parser.add_argument("--fast", action="store_true", help="Use ffmpeg-skill preview encoding quality")
    parser.add_argument("--overwrite", action="store_true", help="Replace the target MP4 if it already exists")
    parser.add_argument("--timeout", type=int, default=1800, help="Per-FFmpeg-stage timeout in seconds")
    args = parser.parse_args()

    if args.timeout < 1:
        parser.error("--timeout must be positive")
    try:
        skill_version = load_skill_version()
        work_dir, receipt, receipt_path, source_path = load_job(args.job_id)
        media = receipt.get("media") or {}
        duration = float(media.get("duration_seconds") or 0.0)
        if duration <= 0:
            raise RenderJobError("The intake receipt has no valid media duration")
        expected_hash = str(receipt.get("sha256", "")).lower()
        if expected_hash and sha256_file(source_path).lower() != expected_hash:
            raise RenderJobError("The saved video no longer matches the intake SHA-256")

        default_plan = work_dir / "edit_plan.json"
        plan_path = resolve_project_path(args.plan or default_plan, "edit plan", must_exist=True)
        plan, clips = load_plan(plan_path, duration)

        transcript_ref = receipt.get("transcript_path")
        transcript_path = resolve_project_path(transcript_ref, "job transcript", must_exist=True) if transcript_ref else None
        use_captions = bool(plan.get("captions", True)) if args.captions is None else args.captions == "on"
        if use_captions and transcript_path is None:
            raise RenderJobError("Captions were requested, but this job has no transcript")

        SHORTS_DIR.mkdir(parents=True, exist_ok=True)
        output_path = resolve_project_path(args.output or SHORTS_DIR / f"{args.job_id}_short.mp4", "output")
        if output_path.suffix.lower() != ".mp4":
            raise RenderJobError("Short output path must use the .mp4 extension")
        if output_path == source_path:
            raise RenderJobError("Output cannot replace the source video")
        if output_path.exists() and not args.overwrite and not args.dry_run:
            raise RenderJobError("Output already exists; pass --overwrite to replace it")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        captions_path = work_dir / "rendered_captions.srt"
        captions_config: dict[str, Any] | None = None
        if use_captions:
            assert transcript_path is not None
            srt_text = captions_for_edit(transcript_path, clips)
            write_text_atomic(captions_path, srt_text)
            captions_config = {
                "srt": str(captions_path.resolve()),
                "size": 24,
                "position": "bottom",
                "margin": 63,
                "outline": 3,
                "bold": True,
            }

        project: dict[str, Any] = {
            "output": str(output_path),
            "frame": {
                "aspect": "9:16",
                "width": int(plan["width"]),
                "height": int(round(int(plan["width"]) * 16 / 9)),
                "fps": int(plan["fps"]),
                "fit": plan["fit"],
            },
            "clips": [
                {"src": str(source_path), "in": float(clip["start"]), "out": float(clip["end"])}
                for clip in clips
            ],
            "transition": {"type": "none"},
            "captions": captions_config,
            "loudness": {"lufs": -14, "tp": -1.0},
            "export": {"preset": "shorts", "normalize": True},
            "check": {"platform": "shorts"},
        }
        project_path = work_dir / "ffmpeg-skill-project.json"
        write_json_atomic(project_path, project)
        render_work = work_dir / "ffmpeg-skill-work"
        command = [
            sys.executable,
            str(RENDER_SCRIPT),
            str(project_path),
            "--json-brief",
            "--work",
            str(render_work),
            "--timeout",
            str(args.timeout),
        ]
        if args.dry_run:
            command.append("--dry-run")
        if args.fast:
            command.append("--fast")
        # A dry run never writes the target, but the renderer still guards an
        # existing destination unless its overwrite flag is present.
        if args.overwrite or args.dry_run:
            command.append("--overwrite")
        environment = os.environ.copy()
        environment["FFMPEG_SKILL_ROOTS"] = str(PROJECT_ROOT.resolve())
        outer_timeout = max(300, args.timeout * (len(clips) + 4) + 120)
        try:
            result = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                env=environment,
                capture_output=True,
                text=True,
                timeout=outer_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RenderJobError("ffmpeg-skill timed out while rendering this job") from exc
        except OSError as exc:
            raise RenderJobError(f"Could not start ffmpeg-skill render.py: {exc}") from exc
        try:
            render_result = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            detail = result.stderr.strip()[-1500:] or result.stdout.strip()[-1500:] or "no renderer output"
            raise RenderJobError(f"ffmpeg-skill returned invalid JSON: {detail}") from exc
        if result.returncode != 0 or render_result.get("status") == "failed":
            detail = render_result.get("error", {}).get("message") if isinstance(render_result.get("error"), dict) else None
            detail = detail or result.stderr.strip()[-1500:] or "ffmpeg-skill returned a failure"
            raise RenderJobError(detail)

        result_path = work_dir / "ffmpeg-skill-result.json"
        write_json_atomic(result_path, render_result)
        if args.dry_run:
            print(json.dumps({
                "job_id": args.job_id,
                "dry_run": True,
                "skill_version": skill_version,
                "project_path": str(project_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "output_path": str(output_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "renderer_status": render_result.get("status"),
            }))
            return 0
        if render_result.get("verified") is not True:
            raise RenderJobError("ffmpeg-skill did not mark its render verified")
        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RenderJobError("ffmpeg-skill reported success but the MP4 is missing or empty")

        output_probe = probe_video(output_path)
        output_media = summarize_probe(output_probe)
        expected_duration = sum(float(clip["end"]) - float(clip["start"]) for clip in clips)
        output_duration = float(output_media["duration_seconds"])
        if output_media.get("width") != int(plan["width"]) or output_media.get("height") != int(round(int(plan["width"]) * 16 / 9)):
            raise RenderJobError("Rendered output dimensions do not match the requested vertical frame")
        if abs(output_duration - expected_duration) > max(1.0, expected_duration * 0.02):
            raise RenderJobError("Rendered output duration differs too much from the selected clip ranges")
        if output_media.get("video_codec") != "h264":
            raise RenderJobError(f"Rendered output codec is {output_media.get('video_codec')}, expected h264")
        if media.get("audio_present") and not output_media.get("audio_present"):
            raise RenderJobError("The rendered output lost the source audio stream")
        decode_check(output_path, output_duration)
        sheet_path = METADATA_DIR / f"{output_path.stem}_sheet.png"
        contact_sheet_rel, contact_sheet_error = generate_contact_sheet(output_path, sheet_path, environment)

        completed = list(receipt.get("completed_stages", []))
        if "rendering" not in completed:
            completed.append("rendering")
        pending = [stage for stage in receipt.get("pending_stages", []) if stage != "rendering"]
        output_rel = str(output_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        receipt.update({
            "status": "rendered",
            "completed_stages": completed,
            "pending_stages": pending,
            "render_path": output_rel,
            "contact_sheet_path": contact_sheet_rel,
            "render": {
                "backend": "ffmpeg-skill",
                "backend_version": skill_version,
                "backend_revision": PINNED_SKILL_COMMIT,
                "output_path": output_rel,
                "contact_sheet_path": contact_sheet_rel,
                "clip_count": len(clips),
                "captions_burned": use_captions,
                "duration_seconds": output_media["duration_seconds"],
                "width": output_media["width"],
                "height": output_media["height"],
                "video_codec": output_media["video_codec"],
                "audio_present": output_media["audio_present"],
                "verified": True,
                "render_result_path": str(result_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            },
        })
        if contact_sheet_error:
            receipt["contact_sheet_error"] = contact_sheet_error
        else:
            receipt.pop("contact_sheet_error", None)
        write_json_atomic(receipt_path, receipt)
        metadata_receipt = METADATA_DIR / f"{args.job_id}.json"
        if metadata_receipt.is_file():
            write_json_atomic(metadata_receipt, receipt)

        print(json.dumps({
            "job_id": args.job_id,
            "status": receipt["status"],
            "output_path": output_rel,
            "contact_sheet_path": contact_sheet_rel,
            "contact_sheet_error": contact_sheet_error,
            "duration_seconds": output_media["duration_seconds"],
            "width": output_media["width"],
            "height": output_media["height"],
            "video_codec": output_media["video_codec"],
            "captions_burned": use_captions,
            "verified": True,
            "pending_stages": pending,
        }, ensure_ascii=False))
        return 0
    except (RenderJobError, MediaProcessingError, OSError, ValueError, RuntimeError) as exc:
        print(f"Render failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
