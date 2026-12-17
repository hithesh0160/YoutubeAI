# Local AI YouTube Video Editor

A Windows-first, local video workflow. n8n accepts the upload and orchestrates the job; Python streams the video to disk, then runs Faster-Whisper, local vision and text models, and FFmpeg. Video, frames, context, and transcripts stay on this PC. The n8n workflow does not send media to an external AI service.

## Current implementation

- The form accepts a video plus optional context. Python writes the video directly to `input/`, validates it with FFprobe, and saves a preview and job receipt.
- The workflow then queues the job through the local Python service. A single background worker runs jobs sequentially to fit the 8 GB GPU.
- The worker transcribes with Faster-Whisper, analyzes sampled frames with local Qwen3-VL, selects transcript-grounded highlights with local Qwen, lints titles and scores opening hooks locally (`scripts/yt_tools/` + `scripts/quality_checks.py`), and renders and validates a vertical Short plus a `3x2` Shorts safe-zone contact sheet (`look.py`).
- An optional companion workflow ([workflows/n8n-job-monitor.json](workflows/n8n-job-monitor.json)) polls the local service for completion and sends the contact sheet + title/hook summary (or failure error) to Telegram.
- The pipeline saves a title, description, tags, and quality checks locally. YouTube upload is not implemented.
- Individual intake, transcription, AI planning, and rendering stages have been exercised locally. The updated n8n queue handoff still needs a live upload check after importing this workflow into n8n.

## Requirements

- Windows 11, Python environment in `.venv`, FFmpeg and FFprobe on `PATH`.
- Faster-Whisper `small` model already cached locally. CUDA 12 and cuDNN 9 DLLs are in `cuda-libs/`.
- Ollama with `qwen3-vl:4b-instruct` and the project's `qwen3-nothink:latest` text model available. Check with `ollama list`; if needed, install the vision model with `ollama pull qwen3-vl:4b-instruct`.
- Docker Desktop with the existing n8n instance and `Local Video Intake Header` credential configured.
- Initialize the pinned renderer submodule after a fresh clone:

  ```powershell
  git submodule update --init --recursive
  ```

The AI pipeline runs one model at a time. Transcription finishes in its own Python process before the Ollama vision and text models are loaded. The local Ollama server is started on `127.0.0.1:11435` when needed and stopped after the job.

## Start the local processing service

Open PowerShell in the repository and run:

```powershell
$tokenLine = Get-Content 'C:\Github\n8n\.env' | Where-Object { $_ -like 'YTAI_INTAKE_TOKEN=*' } | Select-Object -First 1
if (-not $tokenLine) { throw 'YTAI_INTAKE_TOKEN is missing from the existing n8n .env file' }
$env:YTAI_INTAKE_TOKEN = $tokenLine.Substring('YTAI_INTAKE_TOKEN='.Length)
& .\.venv\Scripts\python.exe .\scripts\intake_server.py --host 0.0.0.0
```

Keep this window open while using the form. This reads the existing token without printing it or changing `.env`; the same token must be stored in n8n's **Local Video Intake Header** HTTP Header Auth credential. The service rejects non-loopback access without a token. Docker reaches it at `host.docker.internal:8765`.

Check that the service is available at [http://127.0.0.1:8765/healthz](http://127.0.0.1:8765/healthz). This health endpoint does not include private job details.

## Import and activate the n8n workflow

The repository copy of the workflow is [workflows/n8n-video-intake.json](workflows/n8n-video-intake.json). In n8n, import this file, confirm the existing **Local Video Intake Header** credential is selected on both HTTP Request nodes, then save and activate the workflow. If importing into another n8n instance, create an HTTP Header Auth credential with header name `X-Intake-Token` and the same token from that instance's existing `.env`; do not put the token in workflow expressions or this repository.

The intake workflow has four steps:

1. **Upload-Video** accepts one video and optional context.
2. **Stream to Local Processor** sends the file as binary to Python and sends the filename and context separately. The large video does not go into an n8n JSON field.
3. **Queue Local AI Processing** sends the small job ID JSON to Python. It returns a queued response promptly; Python processes jobs sequentially in the background.
4. **Notify Job Monitor & Job Queued Summary** asynchronously triggers `http://127.0.0.1:5678/webhook/youtubeai-job-status` (`continueRegularOutput` if the monitor workflow is not active yet) and returns the queued `job_id` to the browser immediately.

### Optional job monitor & Telegram notifications

To receive Telegram alerts with the rendered contact sheet when processing finishes or fails:

1. Import [workflows/n8n-job-monitor.json](workflows/n8n-job-monitor.json) in n8n.
2. Confirm the **Local Video Intake Header** credential is selected on **Poll Job Status** and **Fetch Contact Sheet**.
3. Select your **Telegram Bot** credential and enter your Telegram **Chat ID** on **Send Telegram Contact Sheet**, **Send Telegram Text Summary**, and **Send Telegram Failure Alert** (never commit tokens or chat IDs to this repo).
4. Save and activate the workflow. If your n8n version enables SSRF blocking against loopback webhooks (`127.0.0.1:5678`), allow `N8N_SSRF_ALLOWED_IP_RANGES=127.0.0.1/32` in the n8n container environment.

Open the form from the active workflow's **Production URL** in n8n. For the current workflow ID, the expected URL is [http://localhost:5678/form/t9TFuT50bltORvQK/upload-video/local-youtube-video-intake](http://localhost:5678/form/t9TFuT50bltORvQK/upload-video/local-youtube-video-intake). If n8n assigned a new workflow ID during import, use the Production URL shown by n8n instead.

Upload a supported video and optionally describe its subject, tone, people, or moments to prioritize. Leaving context blank tells the local models to analyze the video and transcript independently. After upload, the form response includes the job ID and current status; processing continues after that response.

The existing n8n setup has 1024 MiB form and general payload limits. The Python service defaults to a 100 GiB request limit, so the effective limit is whichever is lowest among n8n, any proxy, available disk, and Python. n8n may keep the upload in its configured local binary storage while the execution runs.

## Check a job

The job receipt updates as stages complete. Inspect it locally at `processing/<job-id>/job.json`. The authenticated status endpoint returns the same stage state plus safe publishing/quality summary fields (`publish_summary`, `quality`, `contact_sheet_url`) without returning the video, context, or transcript contents. Fetch the PNG contact sheet via `GET http://127.0.0.1:8765/api/jobs/<job-id>/contact-sheet` with the same `X-Intake-Token` header.

In a separate PowerShell window, load the existing token and query the job:

```powershell
$tokenLine = Get-Content 'C:\Github\n8n\.env' | Where-Object { $_ -like 'YTAI_INTAKE_TOKEN=*' } | Select-Object -First 1
if (-not $tokenLine) { throw 'YTAI_INTAKE_TOKEN is missing from the existing n8n .env file' }
$headers = @{ 'X-Intake-Token' = $tokenLine.Substring('YTAI_INTAKE_TOKEN='.Length) }
Invoke-RestMethod -Headers $headers -Uri 'http://127.0.0.1:8765/api/jobs/<job-id>'
```

Replace `<job-id>` with the ID returned by the form. Logs for AI processing are in `processing/<job-id>/pipeline.log`. If the service restarts during a job, its receipt is marked failed; submit a retry request to `POST http://127.0.0.1:8765/api/process` with JSON `{"job_id":"<job-id>"}` and the same auth header. Pass `"overwrite":true` to replace partial stage outputs and regenerate the complete result.

## Local output locations

- Source videos: `input/`
- Job context, receipt, transcript, subtitles, sampled frames, and logs: `processing/<job-id>/`
- Preview, contact sheet (`3x2` Shorts safe zones), and compact metadata receipts: `output/metadata/`
- Scene descriptions, highlight candidates, edit plan, and publishing text (including `title_lint` and `hook_score`): `processing/<job-id>/scenes.json`, `highlights.json`, `edit_plan.json`, and `publish_metadata.json`
- Rendered vertical Short: `output/shorts/<job-id>_auto_short.mp4`

The renderer uses the pinned local `vendor/ffmpeg-skill` submodule and FFmpeg/FFprobe. It validates the output MP4, including its vertical dimensions, H.264 video, duration, audio, and a decode pass, then generates a visual contact sheet via `look.py --safe shorts`. No YouTube upload is performed.

## Run the full pipeline manually

The same pipeline can be run without n8n after intake, or directly against an existing job. It automatically transcribes first if needed:

```powershell
& .\.venv\Scripts\python.exe .\scripts\process_job.py --job-id <job-id>
```

Use `--plan-only` to stop after selecting clips and writing the edit plan; use `--overwrite` to rerun completed stages and replace the automatic Short. Individual stage tools remain available: `scripts/transcribe_video.py`, `scripts/analyze_scenes.py`, `scripts/select_highlights.py`, and `scripts/render_video.py`.

For a manual reviewed edit, edit `processing/<job-id>/edit_plan.json` and run `scripts/render_video.py --job-id <job-id>`. Clip times are source-video seconds. A plan can contain multiple ranges joined into a single Short:

```json
{
  "clips": [
    {"start": 42.5, "end": 58.2},
    {"start": 103.0, "end": 116.4}
  ],
  "captions": true,
  "fit": "blur",
  "width": 1080,
  "fps": 30
}
```

The wrapper uses the submodule's local renderer; it does not call its MCP server or download an npm package at runtime. The vendor submodule is pinned to `4.40.16` and is MIT licensed.

## Project memory

Repository instructions in [AGENTS.md](AGENTS.md) describe how to use project-scoped Memorix context. Keep durable verified architecture and decisions there; source files and this README remain authoritative. Never store credentials, `.env` contents, uploaded videos, or raw transcripts in Memorix.
