"""Local title linting and opening-hook scoring helpers for Shorts metadata."""

from __future__ import annotations

import math
from typing import Any

from yt_tools import hookscore as yt_hookscore
from yt_tools import title as yt_title


def extract_opening_speech(
    transcript: dict[str, Any],
    clips: list[dict[str, Any]],
    window_seconds: float = 15.0,
) -> str:
    """Collect spoken transcript text falling inside the first `window_seconds` of the Short."""
    segments = transcript.get("segments")
    if not isinstance(segments, list) or window_seconds <= 0:
        return ""

    parts: list[str] = []
    timeline_offset = 0.0
    for clip in clips:
        remaining = window_seconds - timeline_offset
        if remaining <= 0:
            break
        try:
            clip_start = float(clip["start"])
            clip_end = float(clip["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(clip_start) or not math.isfinite(clip_end) or clip_end <= clip_start:
            continue

        window_end = min(clip_end, clip_start + remaining)
        for segment in segments:
            if not isinstance(segment, dict):
                continue
            words = segment.get("words") or []
            if isinstance(words, list) and words:
                tokens: list[str] = []
                for word in words:
                    if not isinstance(word, dict):
                        continue
                    try:
                        w_start = float(word["start"])
                        w_end = float(word["end"])
                        w_text = word["text"]
                    except (KeyError, TypeError, ValueError):
                        continue
                    if not isinstance(w_text, str) or not w_text.strip() or w_end <= w_start:
                        continue
                    if w_start >= clip_start and w_end <= window_end:
                        tokens.append(w_text)
                if tokens:
                    parts.append("".join(tokens).strip())
                continue

            try:
                seg_start = float(segment["start"])
                seg_end = float(segment["end"])
            except (KeyError, TypeError, ValueError):
                continue
            seg_text = str(segment.get("text", "")).strip()
            if seg_text and seg_end > clip_start and seg_start < window_end:
                parts.append(seg_text)

        timeline_offset += clip_end - clip_start

    return " ".join(" ".join(parts).split())


def evaluate_short_quality(
    title: str,
    transcript: dict[str, Any],
    clips: list[dict[str, Any]],
    *,
    thumb: str | None = None,
    window_seconds: float = 15.0,
) -> dict[str, Any]:
    """Run local title linting and opening-hook scoring without exposing raw transcript text in summaries."""
    lint = yt_title.check(title, thumb)
    title_lint = {
        "title": lint["title"],
        "chars": lint["chars"],
        "score": lint["score"],
        "issues": [{"kind": kind, "message": message} for kind, message in lint["issues"]],
        "good": list(lint["good"]),
    }

    opening_speech = extract_opening_speech(transcript, clips, window_seconds=window_seconds)
    opening_words = yt_hookscore.words(opening_speech)
    if opening_words:
        properties, verdict, formula, matched = yt_hookscore.score(opening_speech)
        hook_band = yt_hookscore.band(verdict)
        hook_score: dict[str, Any] = {
            "verdict": verdict,
            "band": hook_band,
            "formula": formula,
            "matched_patterns": matched,
            "properties": properties,
            "opening_word_count": len(opening_words),
        }
    else:
        hook_band = "NO_SPEECH"
        formula = "None"
        verdict = None
        hook_score = {
            "verdict": None,
            "band": hook_band,
            "formula": formula,
            "matched_patterns": 0,
            "properties": {},
            "opening_word_count": 0,
        }

    summary = {
        "title_score": lint["score"],
        "title_chars": lint["chars"],
        "title_issues": [f"{kind}: {message}" for kind, message in lint["issues"]],
        "hook_verdict": verdict,
        "hook_band": hook_band,
        "hook_formula": formula,
    }
    return {
        "full": {
            "title_lint": title_lint,
            "hook_score": hook_score,
        },
        "summary": summary,
    }
