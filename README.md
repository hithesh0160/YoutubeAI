# Local AI YouTube Video Editor

The project starts with a local upload and media-inspection milestone. Python receives the video as a streamed binary request, saves it under `input/`, runs FFprobe, and extracts one preview frame with FFmpeg. The optional context is stored as text beside a job record. Video bytes never enter an n8n JSON field and no video or prompt is sent to an external AI API.

## Implementation plan

1. **Intake and local receipt (complete):** n8n form, streaming Python endpoint, upload validation, context storage, FFprobe metadata, and a preview frame.
2. **Transcription (local command available):** run Faster-Whisper locally, persist word and segment timestamps plus subtitle files, then exit the process to free GPU memory before loading vision models.
3. **Scene understanding (implemented):** detect scene boundaries, sample at most 24 downscaled frames in one FFmpeg pass, and describe them with the local Qwen3-VL 4B model.
4. **Highlight selection (implemented):** combine timestamped transcript segments, scene descriptions, and optional local context with the local Qwen3 8B model; snap ranges to nearby word timestamps and validate clip limits.
5. **Editing and metadata (implemented):** render a vertical Short from the generated plan through the pinned local ffmpeg-skill renderer, validate the MP4, and save local title, description, and tags.
6. **YouTube upload:** add an explicit opt-in Unlisted upload stage after local review and validation.

AI stages run sequentially with one Ollama model loaded at a time to fit the 8 GB GPU. n8n still handles intake only; start transcription and the local AI pipeline from PowerShell after an upload. The complete editor, including YouTube upload, is not implemented yet.

## Memorix project memory

This repository includes [Codex guidance](AGENTS.md) and a Cursor rule for using project-scoped Memorix context. When Memorix MCP tools are available, start tasks with `memorix_project_context`; use `memorix_session_start` with this repository's absolute `projectRoot` for long-running or HTTP control-plane sessions. Keep memories project-scoped and limited to durable, verified facts. Never store credentials, `.env` contents, videos, or raw transcripts. Repository files remain the source of truth.

If the Memorix MCP is unavailable, check `memorix status` and use the CLI session command with this repository's absolute root. To install Memorix's Codex plugin and hooks on a machine, run `memorix setup --agent codex --global` and restart Codex; this is optional and changes user-level Codex configuration.

## Start the Python intake service

The current workspace has no Python web framework installed, so the intake endpoint uses Python's standard library. FFmpeg and FFprobe must be available on `PATH` (they were present during project inspection).

For a direct host-only smoke test:

```powershell
& .\.venv\Scripts\python.exe .\scripts\intake_server.py
```

The host-only service listens on `127.0.0.1:8765`. To let a Dockerized n8n reach the host, set the same random `YTAI_INTAKE_TOKEN` in the Python process and in n8n, then launch the service on all host interfaces:

```powershell
$tokenLine = Get-Content 'C:\Github\n8n\.env' | Where-Object { $_ -like 'YTAI_INTAKE_TOKEN=*' } | Select-Object -First 1
if (-not $tokenLine) { throw 'YTAI_INTAKE_TOKEN is missing from n8n .env' }
$env:YTAI_INTAKE_TOKEN = $tokenLine.Substring('YTAI_INTAKE_TOKEN='.Length)
& .\.venv\Scripts\python.exe .\scripts\intake_server.py --host 0.0.0.0
```

The server refuses a non-loopback bind without a token. From Docker, the workflow targets `host.docker.internal:8765`.

## Use the n8n upload form

The workflow is imported and published in the local n8n instance. Open its production form at:

`http://localhost:5678/form/t9TFuT50bltORvQK/upload-video/local-youtube-video-intake`

The form accepts one video and optional context. Its HTTP Request node streams the `video` binary directly to Python; context is sent separately as a query field. The workflow uses the n8n credential named **Local Video Intake Header**. n8n stores that header credential encrypted, and its default block on `$env` access inside workflow expressions remains enabled.

The existing n8n Compose service now reads `YTAI_INTAKE_TOKEN` from `C:\Github\n8n\.env`. The Compose edit has a timestamped backup beside the original file. The existing 1024 MiB upload limits and encryption key were preserved. The token is also loaded by the Python service when it starts.

Start the local Python service with the PowerShell command above before submitting a video. The form has been verified with a 40.7 MB video and context, and with an 8-second video while omitting context.

n8n documents defaults of 200 MiB for form-data files and 16 MiB for general payloads in its [endpoint environment variable reference](https://docs.n8n.io/deploy/host-n8n/configure-n8n/basic-configuration/use-environment-variables/endpoints/). This instance already raises both settings to 1024 MiB. Raise them only if you need larger uploads and have enough free disk and n8n memory; n8n stores incoming file binary data using its configured binary-data mode.

The local service default maximum is 100 GiB. The effective upload cap is the lowest of the n8n form limit, any reverse-proxy or browser limit, available n8n storage, and the local service limit.

## Local outputs

- Uploaded source videos: `input/`
- Per-job context and state: `processing/<job-id>/`
- Sampled frames: `processing/<job-id>/frames/`
- Scene descriptions and selected moments: `processing/<job-id>/scenes.json` and `highlights.json`
- Renderer-ready plan and publishing text: `processing/<job-id>/edit_plan.json` and `publish_metadata.json`
- Compact media receipt and preview frame: `output/metadata/`
- Rendered vertical Shorts: `output/shorts/`
- Health check: `http://127.0.0.1:8765/healthz`

At intake, the receipt marks transcription, scene analysis, clip selection, and rendering as pending. The n8n intake workflow currently stops after metadata and preview generation; run the local command below to start transcription before the AI pipeline.

## Transcribe an ingested job

Run the job-based command from PowerShell after an upload. It decodes audio with local FFmpeg, registers this project's `cuda-libs/` directory for this process on Windows, then uses the cached `small` Faster-Whisper model, CUDA FP16, local-only model loading, automatic language detection, and word timestamps by default. Set `YTAI_CUDA_LIB_DIR` only if the CUDA DLLs are stored elsewhere:

```powershell
& .\.venv\Scripts\python.exe .\scripts\transcribe_video.py --job-id <job-id>
```

The model must already be in the Hugging Face cache or supplied as a local model directory; this command does not download weights. It writes `transcript.json`, `subtitles.srt`, and `subtitles.vtt` under `processing/<job-id>/`, then updates both job receipts to mark transcription complete. The transcript remains local. Add `--language en` to set a known language, `--model medium` to choose another cached model, or `--overwrite` to regenerate existing transcript outputs. The Python process exits after the stage, releasing the model's GPU memory.

The Python process exits after transcription, releasing the model's GPU memory before scene analysis.

## Generate highlights and render a Short

The one-time vision model download is:

```powershell
ollama pull qwen3-vl:4b-instruct
```

The local `qwen3-nothink:latest` text model must also be available. The pipeline uses Ollama through `127.0.0.1:11435`, starts a loopback-only Ollama server when needed, allows one loaded model at a time, and unloads models between vision and text work. It does not send video, context, frames, or transcripts to external AI APIs. You can set `YTAI_OLLAMA_BASE_URL` to another loopback Ollama address.

After transcribing an ingested job, run:

```powershell
& .\.venv\Scripts\python.exe .\scripts\process_job.py --job-id <job-id>
```

This detects likely scene cuts, analyzes a bounded set of local frames, selects transcript-grounded moments, writes `scenes.json`, `highlights.json`, `edit_plan.json`, and `publish_metadata.json`, then renders and validates `output/shorts/<job-id>_auto_short.mp4`. `publish_metadata.json` is local text only; no upload is performed. Use `--plan-only` to stop after generating a plan, or `--overwrite` to rerun the stages and replace the automatic output. Without context, both models analyze the source independently. With context, the local context file is provided as background.

You can run individual stages with `scripts/analyze_scenes.py` or `scripts/select_highlights.py` if Ollama is already listening at the configured loopback URL. `process_job.py` manages the loopback server automatically. The selection step requires a transcript and completed scene analysis.

## Render a Shorts edit plan

The renderer is pinned as the `vendor/ffmpeg-skill` Git submodule at version `4.40.16` (commit `041d3f3a8ef97c76a248ea68db72eff2271f3cf9`). Initialize it when cloning this repository:

```powershell
git submodule update --init --recursive
```

The Python wrapper calls the submodule's local `scripts/render.py`; it does not use its MCP server or download an npm package at runtime. ffmpeg-skill is MIT licensed; its license is in the submodule. FFmpeg and FFprobe must be available locally. This project has been verified with FFmpeg 9.1, including its H.264 encoder and subtitle filter.

Create `processing/<job-id>/edit_plan.json` after reviewing the candidate moments. Times are source-video seconds. Multiple ranges are joined in the listed order into one Short:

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

`fit` can be `blur` (keeps the full picture over a blurred background), `crop`, or `pad`. Captions use this job's transcript and are shifted to follow the selected ranges. Run a dry render plan first, then render:

```powershell
& .\.venv\Scripts\python.exe .\scripts\render_video.py --job-id <job-id> --dry-run --fast
& .\.venv\Scripts\python.exe .\scripts\render_video.py --job-id <job-id>
```

The default plan path is `processing/<job-id>/edit_plan.json`; pass `--plan <path>` to use another project-local plan. The output is `output/shorts/<job-id>_short.mp4`. The wrapper checks the renderer result, probes the MP4, confirms vertical dimensions, H.264, duration and audio, and decodes the finished file before updating the job receipt. It refuses an existing output unless `--overwrite` is passed.

The direct render command remains available for reviewed plans. The automatic pipeline writes to a separate `_auto_short.mp4` file so an earlier manual render is preserved. The current n8n workflow still stops at intake.
