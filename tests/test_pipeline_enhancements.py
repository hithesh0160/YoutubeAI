"""Unit and integration checks for quality checks, contact-sheet rendering, intake API, and n8n workflows."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import intake_server  # noqa: E402
import quality_checks  # noqa: E402
import render_video  # noqa: E402


class QualityChecksTests(unittest.TestCase):
    def test_extract_opening_speech_across_clips_and_window(self) -> None:
        transcript = {
            "segments": [
                {
                    "start": 10.0,
                    "end": 18.0,
                    "text": "If you spend 15 minutes on this setup, you avoid breaking every render.",
                    "words": [
                        {"start": 10.0, "end": 10.4, "text": "If"},
                        {"start": 10.4, "end": 10.8, "text": " you"},
                        {"start": 10.8, "end": 11.4, "text": " spend"},
                        {"start": 11.4, "end": 12.0, "text": " 15"},
                        {"start": 12.0, "end": 12.7, "text": " minutes"},
                        {"start": 12.7, "end": 13.0, "text": " on"},
                        {"start": 13.0, "end": 13.4, "text": " this"},
                        {"start": 13.4, "end": 14.0, "text": " setup,"},
                        {"start": 14.0, "end": 14.4, "text": " you"},
                        {"start": 14.4, "end": 15.0, "text": " avoid"},
                        {"start": 15.0, "end": 15.8, "text": " breaking"},
                        {"start": 15.8, "end": 16.4, "text": " every"},
                        {"start": 16.4, "end": 17.2, "text": " render."},
                    ],
                },
                {
                    "start": 30.0,
                    "end": 42.0,
                    "text": "Early second clip text. Late words past fifteen seconds.",
                    "words": [
                        {"start": 30.0, "end": 30.5, "text": "Here"},
                        {"start": 30.5, "end": 30.9, "text": " is"},
                        {"start": 30.9, "end": 31.4, "text": " why."},
                        {"start": 40.0, "end": 41.0, "text": " ignored"},
                    ],
                },
            ]
        }
        clips = [
            {"start": 10.0, "end": 18.0},
            {"start": 30.0, "end": 42.0},
        ]
        opening = quality_checks.extract_opening_speech(transcript, clips, window_seconds=15.0)
        self.assertEqual(
            opening,
            "If you spend 15 minutes on this setup, you avoid breaking every render. Here is why.",
        )

    def test_evaluate_short_quality_handles_speech_and_no_speech(self) -> None:
        transcript = {
            "segments": [
                {
                    "start": 0.0,
                    "end": 4.0,
                    "text": "If you quit before day 30 you lose the compounding effect.",
                }
            ]
        }
        clips = [{"start": 0.0, "end": 4.0}]
        result = quality_checks.evaluate_short_quality("30 Days Without Cloud Video Tools", transcript, clips)
        summary = result["summary"]
        self.assertIsInstance(summary["title_score"], int)
        self.assertGreater(summary["title_score"], 50)
        self.assertIsInstance(summary["hook_verdict"], int)
        self.assertIn(summary["hook_band"], {"STRONG", "WORKABLE", "WEAK"})
        self.assertNotIn("compounding", json.dumps(summary))

        silent = quality_checks.evaluate_short_quality("Quiet Clip", {"segments": []}, clips)
        self.assertIsNone(silent["summary"]["hook_verdict"])
        self.assertEqual(silent["summary"]["hook_band"], "NO_SPEECH")


class IntakeServerEndpointTests(unittest.TestCase):
    def test_job_status_and_contact_sheet_endpoints(self) -> None:
        job_id = "20261217T215500Z_deadbeef"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processing_dir = root / "processing"
            metadata_dir = root / "output" / "metadata"
            job_dir = processing_dir / job_id
            job_dir.mkdir(parents=True)
            metadata_dir.mkdir(parents=True)

            png_bytes = b"\x89PNG\r\n\x1a\nfake-png-content"
            sheet_path = metadata_dir / f"{job_id}_auto_short_sheet.png"
            sheet_path.write_bytes(png_bytes)

            publish_path = job_dir / "publish_metadata.json"
            publish_path.write_text(
                json.dumps({
                    "job_id": job_id,
                    "title": "Local Pipeline In 3 Steps",
                    "description": "Short demo description.",
                    "tags": ["local", "shorts", "n8n"],
                    "visibility": "unlisted",
                    "title_lint": {"score": 92},
                }),
                encoding="utf-8",
            )

            receipt = {
                "job_id": job_id,
                "status": "rendered",
                "pipeline_status": "complete",
                "created_at": "2026-12-17T21:55:00Z",
                "completed_stages": ["upload_saved", "transcription", "clip_selection", "rendering"],
                "pending_stages": [],
                "publish_metadata_path": f"processing/{job_id}/publish_metadata.json",
                "quality": {
                    "title_score": 92,
                    "title_chars": 25,
                    "title_issues": [],
                    "hook_verdict": 76,
                    "hook_band": "STRONG",
                    "hook_formula": "The Clock",
                },
                "render_path": f"output/shorts/{job_id}_auto_short.mp4",
                "contact_sheet_path": f"output/metadata/{job_id}_auto_short_sheet.png",
                "context_path": f"processing/{job_id}/context.txt",
                "transcript_path": f"processing/{job_id}/transcript.json",
            }
            (job_dir / "job.json").write_text(json.dumps(receipt), encoding="utf-8")

            with (
                mock.patch.object(intake_server, "PROJECT_ROOT", root),
                mock.patch.object(intake_server, "PROCESSING_DIR", processing_dir),
                mock.patch.object(intake_server, "METADATA_DIR", metadata_dir),
            ):
                server = intake_server.IntakeServer(("127.0.0.1", 0), intake_server.IntakeHandler, "test-token", 1024 * 1024)
                port = server.server_address[1]
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    # Unauthenticated calls fail with 401
                    with self.assertRaises(HTTPError) as ctx:
                        urlopen(f"http://127.0.0.1:{port}/api/jobs/{job_id}")
                    self.assertEqual(ctx.exception.code, 401)
                    with self.assertRaises(HTTPError) as ctx:
                        urlopen(f"http://127.0.0.1:{port}/api/jobs/{job_id}/contact-sheet")
                    self.assertEqual(ctx.exception.code, 401)

                    # Authenticated status returns summary without private paths/transcripts
                    req = Request(f"http://127.0.0.1:{port}/api/jobs/{job_id}", headers={"X-Intake-Token": "test-token"})
                    with urlopen(req) as resp:
                        self.assertEqual(resp.status, 200)
                        body = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(body["pipeline_status"], "complete")
                    self.assertEqual(body["quality"]["hook_band"], "STRONG")
                    self.assertEqual(body["publish_summary"]["title"], "Local Pipeline In 3 Steps")
                    self.assertEqual(body["contact_sheet_url"], f"/api/jobs/{job_id}/contact-sheet")
                    self.assertNotIn("context_path", body)
                    self.assertNotIn("transcript_path", body)

                    # Authenticated contact sheet returns raw PNG bytes
                    req_png = Request(
                        f"http://127.0.0.1:{port}/api/jobs/{job_id}/contact-sheet",
                        headers={"X-Intake-Token": "test-token"},
                    )
                    with urlopen(req_png) as resp_png:
                        self.assertEqual(resp_png.status, 200)
                        self.assertEqual(resp_png.headers.get("Content-Type"), "image/png")
                        self.assertEqual(resp_png.read(), png_bytes)

                    # Invalid job ID fails with 400
                    bad_req = Request(
                        f"http://127.0.0.1:{port}/api/jobs/not-a-valid-id/contact-sheet",
                        headers={"X-Intake-Token": "test-token"},
                    )
                    with self.assertRaises(HTTPError) as bad_ctx:
                        urlopen(bad_req)
                    self.assertEqual(bad_ctx.exception.code, 400)
                finally:
                    server.shutdown()
                    server.server_close()
                    thread.join(timeout=2)


class ContactSheetTests(unittest.TestCase):
    def test_generate_contact_sheet_with_look_py(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            self.skipTest("ffmpeg not found on PATH")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video_path = root / "sample_short.mp4"
            sheet_path = root / "sample_short_sheet.png"
            cmd = [
                ffmpeg, "-y", "-hide_banner", "-v", "error",
                "-f", "lavfi", "-i", "color=c=navy:s=1080x1920:d=2:r=30",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                str(video_path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                self.skipTest(f"Could not create synthetic test MP4: {res.stderr}")

            env = os.environ.copy()
            env["FFMPEG_SKILL_ROOTS"] = str(root.resolve())
            with mock.patch.object(render_video, "PROJECT_ROOT", root):
                rel, err = render_video.generate_contact_sheet(video_path, sheet_path, env)
            self.assertIsNone(err)
            self.assertEqual(rel, "sample_short_sheet.png")
            self.assertTrue(sheet_path.is_file())
            self.assertGreater(sheet_path.stat().st_size, 1000)


class WorkflowJsonTests(unittest.TestCase):
    def test_n8n_workflows_valid_and_secret_free(self) -> None:
        intake = json.loads((PROJECT_ROOT / "workflows" / "n8n-video-intake.json").read_text(encoding="utf-8"))
        monitor = json.loads((PROJECT_ROOT / "workflows" / "n8n-job-monitor.json").read_text(encoding="utf-8"))

        intake_names = {node["name"] for node in intake["nodes"]}
        self.assertIn("Queue Local AI Processing", intake_names)
        self.assertIn("Notify Job Monitor", intake_names)
        self.assertIn("Job Queued Summary", intake_names)

        monitor_names = {node["name"] for node in monitor["nodes"]}
        self.assertIn("Job Queued Webhook", monitor_names)
        self.assertIn("Poll Job Status", monitor_names)
        self.assertIn("Fetch Contact Sheet", monitor_names)
        self.assertIn("Send Telegram Contact Sheet", monitor_names)
        self.assertIn("Send Telegram Failure Alert", monitor_names)
        self.assertNotIn("shared", intake)
        self.assertNotIn("shared", monitor)

        for node in monitor["nodes"]:
            if node["type"] == "n8n-nodes-base.telegram":
                self.assertEqual(node["parameters"]["chatId"], "")


if __name__ == "__main__":
    unittest.main()
