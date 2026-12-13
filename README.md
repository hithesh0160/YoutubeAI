# Local AI YouTube Video Editor

The project starts with a local upload and media-inspection milestone. Python receives the video as a streamed binary request, saves it under `input/`, runs FFprobe, and extracts one preview frame with FFmpeg. The optional context is stored as text beside a job record. Video bytes never enter an n8n JSON field and no video or prompt is sent to an external AI API.

## Implementation plan

1. **Intake and local receipt (complete):** n8n form, streaming Python endpoint, upload validation, context storage, FFprobe metadata, and a preview frame.
2. **Transcription (local command available):** run Faster-Whisper locally, persist word and segment timestamps plus subtitle files, then exit the process to free GPU memory before loading vision models.
3. **Scene understanding:** detect scene boundaries, sample frames, and run a quantized local vision-language model in short batches that fit the 8 GB GPU.
4. **Highlight selection:** send compact transcript and scene summaries to local Ollama, validate its clip ranges against media duration, then rank and merge candidates.
5. **Editing and metadata:** render landscape clips and vertical Shorts with FFmpeg, produce subtitles and YouTube title/description/tags, and verify codecs, duration, dimensions, and decodability.
6. **YouTube upload:** add an explicit opt-in Unlisted upload stage after local review and validation.

Each stage will be added and verified separately. The complete editor is not implemented yet.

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
- Compact media receipt and preview frame: `output/metadata/`
- Health check: `http://127.0.0.1:8765/healthz`

At intake, the receipt marks transcription, scene analysis, clip selection, and rendering as pending. The n8n intake workflow currently stops after metadata and preview generation; run the local command below to start transcription.

## Transcribe an ingested job

Run the job-based command from PowerShell after an upload. It decodes audio with local FFmpeg, registers this project's `cuda-libs/` directory for this process on Windows, then uses the cached `small` Faster-Whisper model, CUDA FP16, local-only model loading, automatic language detection, and word timestamps by default. Set `YTAI_CUDA_LIB_DIR` only if the CUDA DLLs are stored elsewhere:

```powershell
& .\.venv\Scripts\python.exe .\scripts\transcribe_video.py --job-id 20261212T140129Z_2645a06a
```

The model must already be in the Hugging Face cache or supplied as a local model directory; this command does not download weights. It writes `transcript.json`, `subtitles.srt`, and `subtitles.vtt` under `processing/<job-id>/`, then updates both job receipts to mark transcription complete. The transcript remains local. Add `--language en` to set a known language, `--model medium` to choose another cached model, or `--overwrite` to regenerate existing transcript outputs. The Python process exits after the stage, releasing the model's GPU memory.

This command is the first processing stage; scene analysis, clip selection, and rendering remain pending and are not triggered automatically yet.
