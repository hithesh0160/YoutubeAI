"""Run local transcription, scene analysis, highlight selection, and rendering sequentially."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

from ai_job import AIJobError, load_job
from local_ollama import OllamaClient, OllamaError, normalize_base_url


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"


class PipelineError(RuntimeError):
    """Raised when a local job pipeline stage fails."""


def locate_ollama() -> str:
    configured = os.environ.get("YTAI_OLLAMA_BIN")
    if configured and Path(configured).is_file():
        return str(Path(configured).resolve())
    binary = shutil.which("ollama")
    if binary:
        return binary
    if os.name == "nt":
        roots = [os.environ.get("LOCALAPPDATA", ""), os.environ.get("USERPROFILE", "")]
        for root in roots:
            if root:
                usual = Path(root) / "Programs" / "Ollama" / "ollama.exe" if root == roots[0] else Path(root) / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe"
                if usual.is_file():
                    return str(usual)
    raise PipelineError("Ollama was not found on PATH")


def ollama_host(base_url: str) -> str:
    parsed = urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    if ":" in host:
        host = f"[{host}]"
    return f"{host}:{parsed.port or 11434}"


def start_local_server(base_url: str) -> tuple[subprocess.Popen[Any] | None, OllamaClient]:
    client = OllamaClient(base_url, timeout=15)
    try:
        client.tags()
        return None, client
    except OllamaError:
        pass
    env = os.environ.copy()
    env["OLLAMA_HOST"] = ollama_host(base_url)
    env["OLLAMA_MAX_LOADED_MODELS"] = "1"
    env["OLLAMA_NUM_PARALLEL"] = "1"
    env["OLLAMA_KEEP_ALIVE"] = "0"
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    try:
        server = subprocess.Popen(
            [locate_ollama(), "serve"],
            cwd=str(PROJECT_ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
    except (OSError, PipelineError) as exc:
        raise PipelineError(f"Could not start a private loopback Ollama server: {exc}") from exc
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise PipelineError("The local Ollama server exited during startup; check whether its port is already in use")
        try:
            client.tags()
            return server, client
        except OllamaError:
            time.sleep(1)
    server.terminate()
    try:
        server.wait(timeout=5)
    except subprocess.TimeoutExpired:
        server.kill()
    raise PipelineError("The local Ollama server did not become ready within 45 seconds")


def stop_local_server(server: subprocess.Popen[Any] | None) -> None:
    if server is None or server.poll() is not None:
        return
    server.terminate()
    try:
        server.wait(timeout=10)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait(timeout=5)


def run_stage(python: str, script: str, job_id: str, model: str | None, base_url: str | None, overwrite: bool) -> None:
    command = [python, str(SCRIPTS_DIR / script), "--job-id", job_id]
    if base_url:
        command.extend(["--ollama-url", base_url])
    if model:
        command.extend(["--model", model])
    if overwrite:
        command.append("--overwrite")
    result = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
    if result.returncode != 0:
        raise PipelineError(f"Pipeline stage {script} failed with exit code {result.returncode}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Transcribe, analyze, select highlights, and render a local intake job")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--vision-model", default=os.environ.get("YTAI_VISION_MODEL", "qwen3-vl:4b-instruct"))
    parser.add_argument("--text-model", default=os.environ.get("YTAI_TEXT_MODEL", "qwen3-nothink:latest"))
    parser.add_argument("--ollama-url", default=os.environ.get("YTAI_OLLAMA_BASE_URL", "http://127.0.0.1:11435"))
    parser.add_argument("--plan-only", action="store_true", help="Stop after writing the edit plan; do not render")
    parser.add_argument("--overwrite", action="store_true", help="Replace scene, highlight, plan, and output files")
    args = parser.parse_args()
    server: subprocess.Popen[Any] | None = None
    try:
        receipt_path, work_dir, _source, receipt = load_job(args.job_id)
        transcript_relative = receipt.get("transcript_path")
        transcript_path = (PROJECT_ROOT / str(transcript_relative)).resolve() if transcript_relative else None
        transcript_valid = (
            transcript_path is not None
            and transcript_path.is_relative_to(PROJECT_ROOT.resolve())
            and transcript_path.is_file()
        )
        if "transcription" not in set(receipt.get("completed_stages", [])) or not transcript_valid or args.overwrite:
            print("Starting local transcription…", flush=True)
            run_stage(sys.executable, "transcribe_video.py", args.job_id, None, None, args.overwrite)
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        # Revalidate the receipt path and transcript before starting Ollama or loading vision weights.
        receipt_path, work_dir, _source, receipt = load_job(args.job_id, require_transcript=True)
        base_url = normalize_base_url(args.ollama_url)
        server, client = start_local_server(base_url)
        completed = set(receipt.get("completed_stages", []))
        selection_generated = False
        if "scene_analysis" not in completed or not (work_dir / "scenes.json").is_file() or args.overwrite:
            client.require_model(args.vision_model)
            print("Starting local scene analysis…", flush=True)
            run_stage(sys.executable, "analyze_scenes.py", args.job_id, args.vision_model, base_url, args.overwrite)
        else:
            print("Scene analysis is already complete; reusing it.", flush=True)
        # Refresh receipt after the prior stage; models are invoked sequentially to fit the GPU.
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        completed = set(receipt.get("completed_stages", []))
        if "clip_selection" not in completed or not (work_dir / "edit_plan.json").is_file() or args.overwrite:
            client.require_model(args.text_model)
            print("Starting local highlight selection…", flush=True)
            run_stage(sys.executable, "select_highlights.py", args.job_id, args.text_model, base_url, args.overwrite)
            selection_generated = True
        else:
            print("Highlight selection is already complete; reusing its edit plan.", flush=True)
        if not args.plan_only:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            rendered = receipt.get("render_path")
            rendered_path = (PROJECT_ROOT / rendered).resolve() if rendered else None
            automatic_output = PROJECT_ROOT / "output" / "shorts" / f"{args.job_id}_auto_short.mp4"
            automatic_output_rel = str(automatic_output.relative_to(PROJECT_ROOT)).replace("\\", "/")
            if selection_generated or "rendering" not in set(receipt.get("completed_stages", [])) or rendered_path != automatic_output or not automatic_output.is_file() or args.overwrite:
                command = [sys.executable, str(SCRIPTS_DIR / "render_video.py"), "--job-id", args.job_id, "--output", automatic_output_rel]
                if args.overwrite:
                    command.append("--overwrite")
                print("Rendering and validating the generated Short…", flush=True)
                result = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
                if result.returncode != 0:
                    raise PipelineError(f"Pipeline stage render_video.py failed with exit code {result.returncode}")
            else:
                print("Render is already complete; reusing the validated output.", flush=True)
        final_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        print(json.dumps({
            "job_id": args.job_id,
            "status": final_receipt.get("status"),
            "completed_stages": final_receipt.get("completed_stages", []),
            "pending_stages": final_receipt.get("pending_stages", []),
            "scene_analysis_path": final_receipt.get("scene_analysis_path"),
            "edit_plan_path": final_receipt.get("edit_plan_path"),
            "publish_metadata_path": final_receipt.get("publish_metadata_path"),
            "quality": final_receipt.get("quality"),
            "render_path": final_receipt.get("render_path"),
            "contact_sheet_path": final_receipt.get("contact_sheet_path"),
        }, indent=2))
        return 0
    except (AIJobError, OllamaError, PipelineError, OSError, json.JSONDecodeError) as exc:
        print(f"Local AI pipeline failed: {exc}", file=sys.stderr)
        return 1
    finally:
        stop_local_server(server)


if __name__ == "__main__":
    raise SystemExit(main())
