"""ASR engine implementations: whisper-gpu, standard whisper, faster-whisper Python, and Cloud API."""

from __future__ import annotations

import ctypes
import importlib.util
import json
import os
import shutil
import tempfile
import urllib.error
import urllib.request
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Iterator

from ..errors import ConfigOrAuthError, FallbackError, TransientError
from ..models import TranscriptDoc, TranscriptSegment
from ..retry import RetryPolicy, run_with_retry
from ..shell import run_cmd
from ..subtitles.parsers import parse_srt_or_vtt
from .base import ASREngine, OPENAI_WHISPER_MODEL_FALLBACKS, TranscribeOptions

_DLL_DIR_HANDLES: list[Any] = []
_REGISTERED_DLL_DIRS: set[str] = set()


def is_pid_alive(pid: int) -> bool:
    """Cross-platform check whether a process with ``pid`` is still running."""
    if pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        ERROR_ACCESS_DENIED = 5
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return ctypes.get_last_error() == ERROR_ACCESS_DENIED
        try:
            exit_code = ctypes.c_ulong(0)
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return exit_code.value == STILL_ACTIVE
            return True
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def gpu_lock_path() -> Path:
    """Canonical cross-process GPU transcription lock file path."""
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            win_temp = Path(local_app_data) / "Temp"
            if win_temp.exists() and win_temp.is_dir() and os.access(win_temp, os.W_OK):
                return win_temp / "whisper-gpu.lock"
    return Path(tempfile.gettempdir()) / "whisper-gpu.lock"


@contextmanager
def acquire_gpu_lock(lock_path: Path | None = None) -> Iterator[Path]:
    """Serialize local GPU transcription jobs across processes to avoid VRAM OOM."""
    lp = lock_path or gpu_lock_path()
    if lp.exists():
        try:
            old_pid = int(lp.read_text(encoding="utf-8", errors="replace").strip())
        except (OSError, ValueError):
            old_pid = -1
        if old_pid > 0 and old_pid != os.getpid() and is_pid_alive(old_pid):
            raise TransientError(
                f"Another local GPU transcription holds the GPU lock (PID {old_pid}); retry later.",
                code="WHISPER_GPU_LOCKED",
                suggested_action="Wait for the running transcription to finish or inspect lock state via `ln_cli.py doctor`.",
                details={"lock_path": str(lp), "pid": old_pid},
            )
    lp.parent.mkdir(parents=True, exist_ok=True)
    my_pid = str(os.getpid())
    lp.write_text(my_pid, encoding="utf-8")
    try:
        yield lp
    finally:
        try:
            if lp.exists() and lp.read_text(encoding="utf-8", errors="replace").strip() == my_pid:
                lp.unlink()
        except OSError:
            pass


def _find_nvidia_lib_dirs() -> dict[str, Path]:
    """Discover pip-installed NVIDIA CUDA runtime binary directories (no PyTorch needed)."""
    found: dict[str, Path] = {}
    subdir = "bin" if os.name == "nt" else "lib"
    for pkg in ("cublas", "cudnn", "cuda_nvrtc", "cuda_runtime"):
        try:
            spec = importlib.util.find_spec(f"nvidia.{pkg}")
        except (ModuleNotFoundError, ValueError):
            spec = None
        if not spec or not spec.submodule_search_locations:
            continue
        for loc in spec.submodule_search_locations:
            cand = Path(loc) / subdir
            if cand.is_dir():
                found[pkg] = cand
                break
    return found


def register_nvidia_dll_dirs() -> list[str]:
    """On Windows, register pip-installed `nvidia-cublas-cu12` / `nvidia-cudnn-cu12` DLL directories."""
    added: list[str] = []
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return added
    for cand in _find_nvidia_lib_dirs().values():
        key = str(cand.resolve()).lower()
        if key in _REGISTERED_DLL_DIRS:
            continue
        try:
            handle = os.add_dll_directory(str(cand))
            _DLL_DIR_HANDLES.append(handle)
            _REGISTERED_DLL_DIRS.add(key)
            added.append(str(cand))
        except OSError:
            pass
    return added


def probe_faster_whisper_cuda() -> dict[str, Any]:
    """Probe real CTranslate2 CUDA readiness and NVIDIA runtime libraries for `faster-whisper`."""
    spec = importlib.util.find_spec("faster_whisper")
    if spec is None:
        return {
            "installed": False,
            "resolved_path": None,
            "ctranslate2_cuda_devices": 0,
            "has_cublas": False,
            "has_cudnn": False,
            "cuda_ready": False,
            "issues": [],
        }

    register_nvidia_dll_dirs()
    lib_dirs = _find_nvidia_lib_dirs()
    has_cublas = "cublas" in lib_dirs
    has_cudnn = "cudnn" in lib_dirs

    # Also allow system CUDA / PyTorch-bundled CUDA libraries when pip nvidia wheels aren't used
    if not (has_cublas and has_cudnn):
        torch_spec = importlib.util.find_spec("torch")
        if torch_spec and torch_spec.submodule_search_locations:
            tlib = Path(next(iter(torch_spec.submodule_search_locations))) / "lib"
            if tlib.is_dir():
                if not has_cublas and any(tlib.glob("*cublas*")):
                    has_cublas = True
                if not has_cudnn and any(tlib.glob("*cudnn*")):
                    has_cudnn = True

    ct2_cuda = 0
    ct2_error = ""
    try:
        import ctranslate2  # type: ignore

        ct2_cuda = int(ctranslate2.get_cuda_device_count())
    except Exception as exc:
        ct2_error = str(exc)[:160]

    cuda_ready = ct2_cuda > 0 and has_cublas and has_cudnn
    issues: list[str] = []
    if ct2_error:
        issues.append(f"ctranslate2 CUDA probe error: {ct2_error}")
    elif ct2_cuda > 0 and not (has_cublas and has_cudnn):
        missing = [
            pkg
            for pkg, ok in (("nvidia-cublas-cu12", has_cublas), ("nvidia-cudnn-cu12", has_cudnn))
            if not ok
        ]
        issues.append(
            f"CUDA GPU detected by CTranslate2, but missing runtime library package(s): {', '.join(missing)}. "
            "Install with `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12` (or `uv sync --extra asr-cuda`)."
        )

    return {
        "installed": True,
        "resolved_path": spec.origin,
        "ctranslate2_cuda_devices": ct2_cuda,
        "has_cublas": has_cublas,
        "has_cudnn": has_cudnn,
        "cuda_ready": cuda_ready,
        "issues": issues,
    }


def _is_oom_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("out of memory", "cudaerrormemoryallocation", "cublas_status_alloc_failed"))


def _is_cuda_lib_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("cudnn", "cublas", "libcudnn", "libcublas", "cuda driver", "no cuda"))


def _write_progress_atomic(progress_file: Path, payload: dict[str, Any]) -> None:
    progress_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = progress_file.with_suffix(progress_file.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, progress_file)


class WhisperGpuEngine(ASREngine):
    """Adapter for the custom `whisper-gpu` CLI (faster-whisper + CUDA).

    Encapsulates its exact flags (-o/-m/-l/--progress-file/--cpu/--device-index)
    and normalizes its non-standard mixed MM:SS.mm / HH:MM:SS.mm SRT output.
    """

    name = "whisper-gpu"

    def _find_exe(self) -> str | None:
        configured = self.config.get("asr", "engines", "whisper-gpu", "executable")
        if configured and Path(configured).exists():
            return str(configured)
        return shutil.which("whisper-gpu") or shutil.which("whisper-gpu.bat")

    def is_available(self) -> bool:
        return self._find_exe() is not None

    def transcribe(
        self,
        media_path: Path,
        out_dir: Path,
        options: TranscribeOptions,
    ) -> TranscriptDoc:
        exe = self._find_exe()
        if not exe:
            raise FallbackError("whisper-gpu executable not found in PATH.", code="ASR_UNAVAILABLE")
        out_dir.mkdir(parents=True, exist_ok=True)
        resolved_model = self.resolve_model_id(options.model)
        argv = [exe, str(media_path), "-o", str(out_dir), "-m", resolved_model]
        if options.language:
            argv.extend(["-l", options.language])
        if options.device == "cpu":
            argv.append("--cpu")
        elif options.device_index:
            argv.extend(["--device-index", str(options.device_index)])
        if options.progress_file is not None:
            options.progress_file.parent.mkdir(parents=True, exist_ok=True)
            argv.extend(
                [
                    "--progress-file",
                    str(options.progress_file),
                    "--progress-interval",
                    str(options.progress_interval),
                ]
            )
        if self.logger:
            self.logger.info("asr", f"Running whisper-gpu model={options.model}", argv=argv)
        res = run_cmd(argv, timeout_sec=7200.0)
        if res.returncode != 0:
            combined = f"{res.stdout}\n{res.stderr}"
            if "whisper-gpu.lock" in combined or "正在运行" in combined:
                raise TransientError(
                    "Another whisper-gpu instance holds the GPU lock; retry later.",
                    code="WHISPER_GPU_LOCKED",
                    suggested_action="Wait for the running transcription to finish or clean stale lock file.",
                )
            raise FallbackError(
                f"whisper-gpu exited with {res.returncode}: {combined.strip()[:240]}",
                code="WHISPER_GPU_FAILED",
                suggested_action="Run `ln_cli.py doctor` to check GPU VRAM and whisper-gpu status, or try `--device cpu` / `--engine faster-whisper`.",
            )
        srt_path = out_dir / f"{media_path.stem}.srt"
        if not srt_path.exists():
            srts = sorted(out_dir.glob("*.srt"))
            if not srts:
                raise FallbackError(
                    f"whisper-gpu produced no .srt in {out_dir}",
                    code="ASR_NO_OUTPUT",
                    suggested_action="Verify the media file has an audio track (`ffprobe`) and inspect `<workspace>/logs/run.jsonl`, or retry with `--engine faster-whisper`.",
                )
            srt_path = srts[0]
        return parse_srt_or_vtt(
            srt_path.read_text(encoding="utf-8", errors="replace"),
            language=options.language or "unknown",
            origin="asr",
            provider=f"{self.name}:{options.model}",
            needs_asr_review=True,
        )


class StandardWhisperEngine(ASREngine):
    """Adapter for official OpenAI `whisper` CLI."""

    name = "openai-whisper"

    def is_available(self) -> bool:
        return shutil.which("whisper") is not None

    def transcribe(
        self,
        media_path: Path,
        out_dir: Path,
        options: TranscribeOptions,
    ) -> TranscriptDoc:
        exe = shutil.which("whisper")
        if not exe:
            raise FallbackError("Standard `whisper` CLI not found.", code="ASR_UNAVAILABLE")
        out_dir.mkdir(parents=True, exist_ok=True)
        resolved_alias = self.resolve_model_id(options.model)
        whisper_model = OPENAI_WHISPER_MODEL_FALLBACKS.get(
            options.model,
            OPENAI_WHISPER_MODEL_FALLBACKS.get(resolved_alias, options.model),
        )
        argv = [
            exe,
            str(media_path),
            "--model",
            whisper_model,
            "--output_dir",
            str(out_dir),
            "--output_format",
            "srt",
        ]
        if options.language:
            argv.extend(["--language", options.language])
        if options.device == "cpu":
            argv.extend(["--device", "cpu"])
        res = run_cmd(argv, timeout_sec=7200.0)
        if res.returncode != 0:
            raise FallbackError(
                f"whisper CLI failed ({res.returncode}): {res.stderr.strip()[:240]}",
                code="WHISPER_CLI_FAILED",
                suggested_action="Check `ln_cli.py doctor` for local ASR tools or retry with another `--engine` / `--device cpu`.",
            )
        srt_path = out_dir / f"{media_path.stem}.srt"
        if not srt_path.exists():
            raise FallbackError(
                f"whisper CLI produced no SRT at {srt_path}",
                code="ASR_NO_OUTPUT",
                suggested_action="Verify the input media contains audio and retry with another `--engine`.",
            )
        return parse_srt_or_vtt(
            srt_path.read_text(encoding="utf-8", errors="replace"),
            language=options.language or "unknown",
            origin="asr",
            provider=f"{self.name}:{options.model}",
            needs_asr_review=True,
        )


class FasterWhisperPythonEngine(ASREngine):
    """Direct in-process `faster-whisper` backend (CTranslate2) with GPU lock,
    automatic NVIDIA DLL discovery (no PyTorch required), BatchedInferencePipeline
    with OOM batch step-down, and explicit CUDA->CPU fallback telemetry.
    """

    name = "faster-whisper"

    def is_available(self) -> bool:
        return importlib.util.find_spec("faster_whisper") is not None

    @staticmethod
    def _batch_schedule(initial: int) -> list[int]:
        if initial <= 1:
            return [1]
        out: list[int] = []
        b = initial
        while b > 1:
            out.append(b)
            b //= 2
        out.append(1)
        return out

    def _run_model_transcribe(
        self,
        model: Any,
        media_path: Path,
        options: TranscribeOptions,
        *,
        actual_device: str,
        batched_cls: Any | None,
    ) -> tuple[list[TranscriptSegment], Any, int, bool]:
        use_batched = actual_device == "cuda" and options.batch_size > 1 and batched_cls is not None
        schedule = self._batch_schedule(options.batch_size) if use_batched else [1]

        last_exc: Exception | None = None
        for idx_b, bs in enumerate(schedule):
            try:
                kwargs: dict[str, Any] = {
                    "language": options.language,
                    "beam_size": options.beam_size,
                    "vad_filter": options.vad_filter,
                }
                if options.vad_filter:
                    kwargs["vad_parameters"] = {"min_silence_duration_ms": options.min_silence_duration_ms}

                if bs > 1 and batched_cls is not None:
                    runner = batched_cls(model=model)
                    seg_iter, info = runner.transcribe(str(media_path), batch_size=bs, **kwargs)
                    used_batched = True
                else:
                    seg_iter, info = model.transcribe(str(media_path), **kwargs)
                    used_batched = False

                segments: list[TranscriptSegment] = []
                total_dur = float(getattr(info, "duration", 0.0) or 0.0)
                for seg_idx, seg in enumerate(seg_iter, 1):
                    text = (seg.text or "").strip()
                    if text:
                        segments.append(
                            TranscriptSegment(
                                id=len(segments) + 1,
                                start_sec=round(float(seg.start), 3),
                                end_sec=round(float(seg.end), 3),
                                text=text,
                            )
                        )
                    if options.progress_file and total_dur > 0 and seg_idx % 10 == 0:
                        _write_progress_atomic(
                            options.progress_file,
                            {
                                "progress": min(1.0, round(float(seg.end) / total_dur, 4)),
                                "current_seconds": round(float(seg.end), 2),
                                "total_seconds": round(total_dur, 2),
                                "segments": len(segments),
                                "device": actual_device,
                                "batch_size": bs,
                            },
                        )
                if options.progress_file and total_dur > 0:
                    _write_progress_atomic(
                        options.progress_file,
                        {
                            "progress": 1.0,
                            "current_seconds": round(total_dur, 2),
                            "total_seconds": round(total_dur, 2),
                            "segments": len(segments),
                            "device": actual_device,
                            "batch_size": bs,
                        },
                    )
                return segments, info, bs, used_batched
            except Exception as exc:
                last_exc = exc
                if _is_oom_error(exc) and idx_b + 1 < len(schedule):
                    next_bs = schedule[idx_b + 1]
                    if self.logger:
                        self.logger.warn(
                            "asr",
                            f"CUDA OOM at batch_size={bs}; stepping down to batch_size={next_bs}: {exc}",
                        )
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def transcribe(
        self,
        media_path: Path,
        out_dir: Path,
        options: TranscribeOptions,
    ) -> TranscriptDoc:
        register_nvidia_dll_dirs()
        try:
            import faster_whisper  # type: ignore

            WhisperModel = faster_whisper.WhisperModel
            BatchedInferencePipeline = getattr(faster_whisper, "BatchedInferencePipeline", None)
        except ImportError as exc:
            raise FallbackError(
                "faster-whisper Python package not installed.",
                code="ASR_UNAVAILABLE",
                suggested_action="Install faster-whisper (`pip install faster-whisper nvidia-cublas-cu12 nvidia-cudnn-cu12`) or configure another ASR engine.",
            ) from exc

        target_device = "cpu" if options.device == "cpu" else "cuda"
        actual_device = target_device
        actual_compute_type = options.compute_type if actual_device != "cpu" else "int8"
        resolved_model = self.resolve_model_id(options.model)
        fallback_reason: str | None = None

        def _load_model(dev: str, ctype: str) -> Any:
            kwargs: dict[str, Any] = {"device": dev, "compute_type": ctype}
            if dev != "cpu":
                kwargs["device_index"] = options.device_index
            return WhisperModel(resolved_model, **kwargs)

        with ExitStack() as stack:
            if target_device == "cuda":
                stack.enter_context(acquire_gpu_lock())

            try:
                model = _load_model(actual_device, actual_compute_type)
            except Exception as exc:
                if options.device == "auto" and actual_device == "cuda":
                    fallback_reason = f"CUDA init failed ({exc}); fell back to CPU int8"
                    if self.logger:
                        self.logger.warn("asr", fallback_reason)
                    actual_device = "cpu"
                    actual_compute_type = "int8"
                    model = _load_model("cpu", "int8")
                else:
                    raise FallbackError(
                        f"faster-whisper failed to initialize on {actual_device}: {exc}",
                        code="FASTER_WHISPER_INIT_FAILED",
                        suggested_action="Run `ln_cli.py doctor` to verify CUDA libraries (`nvidia-cublas-cu12`, `nvidia-cudnn-cu12`), or retry with `--device cpu`.",
                    ) from exc

            try:
                segments, info, used_bs, used_batched = self._run_model_transcribe(
                    model,
                    media_path,
                    options,
                    actual_device=actual_device,
                    batched_cls=BatchedInferencePipeline,
                )
            except Exception as exc:
                if options.device == "auto" and actual_device == "cuda" and (_is_cuda_lib_error(exc) or _is_oom_error(exc)):
                    fallback_reason = f"CUDA inference failed ({exc}); fell back to CPU int8"
                    if self.logger:
                        self.logger.warn("asr", fallback_reason)
                    actual_device = "cpu"
                    actual_compute_type = "int8"
                    cpu_model = _load_model("cpu", "int8")
                    segments, info, used_bs, used_batched = self._run_model_transcribe(
                        cpu_model,
                        media_path,
                        options,
                        actual_device="cpu",
                        batched_cls=None,
                    )
                else:
                    raise FallbackError(
                        f"faster-whisper transcription failed on {actual_device}: {exc}",
                        code="FASTER_WHISPER_FAILED",
                        suggested_action=(
                            "Run `ln_cli.py doctor` to verify CUDA runtime libraries (`nvidia-cublas-cu12`, `nvidia-cudnn-cu12`), "
                            "try a smaller `--batch-size`, or retry with `--device cpu`."
                        ),
                    ) from exc

        total_dur = float(getattr(info, "duration", 0.0) or 0.0)
        detected_lang = str(getattr(info, "language", options.language or "unknown"))
        track_meta: dict[str, Any] = {
            "detected_language": detected_lang,
            "duration": total_dur,
            "actual_device": actual_device,
            "actual_compute_type": actual_compute_type,
            "actual_batch_size": used_bs,
            "batched": used_batched,
        }
        if fallback_reason:
            track_meta["fallback_reason"] = fallback_reason
        return TranscriptDoc(
            language=detected_lang,
            origin="asr",
            provider=f"{self.name}:{options.model}",
            segments=segments,
            needs_asr_review=True,
            track_meta=track_meta,
        )


class CloudASREngine(ASREngine):
    """OpenAI-compatible Audio Transcriptions API (OpenAI / Groq / self-hosted Whisper).

    Zero third-party dependencies — builds multipart/form-data over stdlib urllib.
    """

    name = "cloud-asr"

    def _cfg(self) -> dict:
        return self.config.get("asr", "engines", "cloud-asr", default={}) or {}

    def _api_key(self) -> str:
        env_name = str(self._cfg().get("api_key_env", "OPENAI_API_KEY"))
        return os.environ.get(env_name, "")

    def is_available(self) -> bool:
        return bool(self._api_key())

    def transcribe(
        self,
        media_path: Path,
        out_dir: Path,
        options: TranscribeOptions,
    ) -> TranscriptDoc:
        api_key = self._api_key()
        if not api_key:
            env_name = str(self._cfg().get("api_key_env", "OPENAI_API_KEY"))
            raise ConfigOrAuthError(
                f"Cloud ASR requires environment variable `{env_name}`.",
                code="CLOUD_ASR_NO_KEY",
                suggested_action=f"Export `{env_name}` or pass `--engine faster-whisper` (or set `LN_ASR_ENGINE`) to use a local ASR engine.",
            )
        base_url = str(self._cfg().get("base_url", "https://api.openai.com/v1")).rstrip("/")
        endpoint = f"{base_url}/audio/transcriptions"
        model = str(self._cfg().get("model") or options.model or "whisper-1")

        boundary = f"----lnBoundary{uuid.uuid4().hex}"
        body = _build_multipart(
            boundary=boundary,
            fields={
                "model": model,
                "response_format": "verbose_json",
                **({"language": options.language} if options.language else {}),
            },
            file_field="file",
            file_path=media_path,
        )
        retry_policy = RetryPolicy.from_dict(self.config.get("retry"))

        def _post() -> dict:
            req = urllib.request.Request(
                endpoint,
                data=body,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": f"multipart/form-data; boundary={boundary}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=600) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                err_text = exc.read().decode("utf-8", errors="replace")[:240]
                if exc.code in (401, 403):
                    raise ConfigOrAuthError(
                        f"Cloud ASR auth failed ({exc.code}): {err_text}",
                        code="CLOUD_ASR_AUTH_FAILED",
                        suggested_action="Verify your Cloud ASR API key environment variable or switch to a local `--engine`.",
                    ) from exc
                if exc.code in (400, 413):
                    raise FallbackError(
                        f"Cloud ASR rejected payload ({exc.code}): {err_text}",
                        code="CLOUD_ASR_REJECTED",
                        suggested_action="Audio may exceed Cloud ASR file-size/format limits; use a local `--engine` such as `faster-whisper` or `whisper-gpu`.",
                    ) from exc
                raise TransientError(
                    f"Cloud ASR HTTP {exc.code}: {err_text}",
                    code="CLOUD_ASR_HTTP_ERROR",
                    suggested_action="Retry later or switch to a local `--engine`.",
                ) from exc
            except Exception as exc:
                raise TransientError(
                    f"Cloud ASR request error: {exc}",
                    code="CLOUD_ASR_REQUEST_ERROR",
                    suggested_action="Check network connectivity and `asr.engines.cloud-asr.base_url`, or use a local `--engine`.",
                ) from exc

        payload = run_with_retry(_post, policy=retry_policy, operation="cloud-asr", logger=self.logger)
        raw_segs = payload.get("segments") or []
        segments: list[TranscriptSegment] = []
        if raw_segs:
            for idx, s in enumerate(raw_segs, 1):
                txt = str(s.get("text", "")).strip()
                if txt:
                    segments.append(
                        TranscriptSegment(
                            id=idx,
                            start_sec=round(float(s.get("start", 0.0)), 3),
                            end_sec=round(float(s.get("end", 0.0)), 3),
                            text=txt,
                        )
                    )
        elif payload.get("text"):
            segments.append(TranscriptSegment(id=1, start_sec=0.0, end_sec=0.0, text=str(payload["text"]).strip()))
        return TranscriptDoc(
            language=str(payload.get("language") or options.language or "unknown"),
            origin="asr",
            provider=f"{self.name}:{model}",
            segments=segments,
            needs_asr_review=True,
        )


def _build_multipart(
    *,
    boundary: str,
    fields: dict[str, str],
    file_field: str,
    file_path: Path,
) -> bytes:
    chunks: list[bytes] = []
    for k, v in fields.items():
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
        )
    file_bytes = file_path.read_bytes()
    chunks.append(
        (
            f"--{boundary}\r\n"
            f"Content-Disposition: form-data; name=\"{file_field}\"; filename=\"{file_path.name}\"\r\n"
            f"Content-Type: application/octet-stream\r\n\r\n"
        ).encode("utf-8")
    )
    chunks.append(file_bytes)
    chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks)
