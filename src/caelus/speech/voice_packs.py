"""Opt-in voice pack catalog and secure HTTPS downloader for CAELUS."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import importlib.util
import ipaddress
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import time
from typing import Any, Callable, Optional
from urllib.parse import urljoin, urlsplit
import zipfile

import httpx

DEFAULT_MODELS_DIR = Path.home() / ".caelus" / "models"

MAX_REDIRECT_HOPS = 5
MAX_ASSET_BYTES = 400 * 1024 * 1024
MAX_ZIP_MEMBERS = 2000
MAX_ZIP_UNCOMPRESSED_BYTES = 250 * 1024 * 1024
_CHUNK_SIZE = 65536
_PROGRESS_INTERVAL_S = 0.2

_ALLOWED_EXACT_HOSTS = frozenset(
    {
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
        "huggingface.co",
        "hf.co",
        "cdn-lfs.huggingface.co",
        "cdn-lfs-us-1.huggingface.co",
        "cas-bridge.xethub.huggingface.co",
    }
)
_ALLOWED_HOST_SUFFIXES = (
    ".huggingface.co",
    ".hf.co",
    ".githubusercontent.com",
)
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_SYMLINK_MODE = 0o120000
_FILE_TYPE_MASK = 0o170000

ProgressCallback = Callable[[dict[str, Any]], None]


@dataclass(frozen=True)
class VoicePackAsset:
    """Single downloadable artifact belonging to a voice pack."""

    filename: str
    url: str
    rel_dest: str
    asset_type: str = "file"  # "file" or "zip"


@dataclass(frozen=True)
class VoicePackSpec:
    """Static metadata describing an opt-in voice pack."""

    id: str
    name: str
    provider: str
    size_mb: int
    downloadable: bool
    recommended: bool
    description: str
    assets: tuple[VoicePackAsset, ...] = ()


VOICE_PACK_CATALOG: tuple[VoicePackSpec, ...] = (
    VoicePackSpec(
        id="builtin_sapi5",
        name="Windows Built-in Voice (SAPI5)",
        provider="builtin",
        size_mb=0,
        downloadable=False,
        recommended=False,
        description="Instant offline fallback using built-in Windows voices (no download required).",
    ),
    VoicePackSpec(
        id="kokoro_neural",
        name="Kokoro Neural Voice Pack (54 voices)",
        provider="builtin",
        size_mb=136,
        downloadable=True,
        recommended=True,
        description="Natural multi-language neural voices (quantized int8 ONNX + 54 voice styles).",
        assets=(
            VoicePackAsset(
                filename="kokoro-v1.0.int8.onnx",
                url="https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.int8.onnx",
                rel_dest="kokoro-v1.0.int8.onnx",
            ),
            VoicePackAsset(
                filename="voices-v1.0.bin",
                url="https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin",
                rel_dest="voices-v1.0.bin",
            ),
        ),
    ),
    VoicePackSpec(
        id="piper_en_us",
        name="Piper Fast Local Voice (en_US Lessac)",
        provider="piper",
        size_mb=86,
        downloadable=True,
        recommended=False,
        description="Ultra-fast CPU neural voice (standalone Windows Piper CLI + en_US Lessac Medium model).",
        assets=(
            VoicePackAsset(
                filename="piper_windows_amd64.zip",
                url="https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_windows_amd64.zip",
                rel_dest="piper/piper_windows_amd64.zip",
                asset_type="zip",
            ),
            VoicePackAsset(
                filename="en_US-lessac-medium.onnx",
                url="https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx",
                rel_dest="piper/voices/en_US-lessac-medium.onnx",
            ),
            VoicePackAsset(
                filename="en_US-lessac-medium.onnx.json",
                url="https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json",
                rel_dest="piper/voices/en_US-lessac-medium.onnx.json",
            ),
        ),
    ),
    VoicePackSpec(
        id="cosyvoice_external",
        name="CosyVoice (External Local Server)",
        provider="cosyvoice",
        size_mb=0,
        downloadable=False,
        recommended=False,
        description="Connects to a self-hosted loopback CosyVoice HTTP server (127.0.0.1:50000).",
    ),
)

_CATALOG_BY_ID: dict[str, VoicePackSpec] = {spec.id: spec for spec in VOICE_PACK_CATALOG}


def _validate_download_url(url: str) -> str:
    """Validates that a download or redirect URL uses HTTPS and an allowlisted host."""
    raw = (url or "").strip()
    if not raw:
        raise ValueError("Download URL is empty.")
    parsed = urlsplit(raw)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Blocked non-HTTPS download URL: {raw}")
    if parsed.username or parsed.password:
        raise ValueError(f"Blocked download URL with embedded credentials: {raw}")
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise ValueError(f"Download URL is missing hostname: {raw}")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        raise ValueError(f"Blocked direct IP download host: {host}")
    allowed = host in _ALLOWED_EXACT_HOSTS or any(
        host.endswith(suffix) for suffix in _ALLOWED_HOST_SUFFIXES
    )
    if not allowed:
        raise ValueError(f"Blocked non-allowlisted download host: {host}")
    return raw


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extracts a zip archive safely, blocking path traversal, symlinks, and zip bombs."""
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    total_uncompressed = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > MAX_ZIP_MEMBERS:
            raise ValueError(
                f"Zip archive contains too many entries ({len(infos)} > {MAX_ZIP_MEMBERS})."
            )
        for info in infos:
            name = info.filename
            win_path = PureWindowsPath(name)
            posix_path = PurePosixPath(name)
            if (
                name.startswith(("/", "\\"))
                or win_path.is_absolute()
                or posix_path.is_absolute()
                or bool(win_path.drive)
                or ".." in win_path.parts
                or ".." in posix_path.parts
            ):
                raise ValueError(f"Blocked unsafe zip member path: {name}")
            mode = (info.external_attr >> 16) & _FILE_TYPE_MASK
            if mode == _SYMLINK_MODE:
                raise ValueError(f"Blocked symlink entry in zip archive: {name}")
            if info.file_size < 0:
                raise ValueError(f"Invalid negative file size in zip archive: {name}")
            total_uncompressed += info.file_size
            if total_uncompressed > MAX_ZIP_UNCOMPRESSED_BYTES:
                raise ValueError("Zip archive exceeds maximum uncompressed size limit.")
            target = (dest_root / name).resolve()
            if target != dest_root:
                try:
                    target.relative_to(dest_root)
                except ValueError as exc:
                    raise ValueError(f"Zip member escapes destination directory: {name}") from exc

        written_bytes = 0
        for info in infos:
            target = (dest_root / info.filename).resolve()
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(target, "wb") as dst:
                while True:
                    chunk = src.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    written_bytes += len(chunk)
                    if written_bytes > MAX_ZIP_UNCOMPRESSED_BYTES:
                        raise ValueError("Zip archive exceeded maximum uncompressed byte limit during extraction.")
                    dst.write(chunk)


def _locate_piper_binary(bin_dir: Path) -> Optional[Path]:
    """Finds piper.exe inside models_dir/piper/bin supporting flat or nested layouts."""
    for candidate in (bin_dir / "piper.exe", bin_dir / "piper" / "piper.exe"):
        if candidate.is_file():
            return candidate
    return None


def _resolve_pack_paths(pack_id: str, models_dir: Path) -> tuple[bool, dict[str, str]]:
    """Checks installed state and resolves local artifact paths for a voice pack."""
    if pack_id == "kokoro_neural":
        int8_model = models_dir / "kokoro-v1.0.int8.onnx"
        fp32_model = models_dir / "kokoro-v1.0.onnx"
        voices_path = models_dir / "voices-v1.0.bin"
        model_path = int8_model if int8_model.is_file() else (fp32_model if fp32_model.is_file() else None)
        installed = model_path is not None and voices_path.is_file()
        paths = (
            {"tts_model_path": str(model_path), "tts_voices_path": str(voices_path)}
            if installed and model_path is not None
            else {}
        )
        return installed, paths

    if pack_id == "piper_en_us":
        bin_dir = models_dir / "piper" / "bin"
        voices_dir = models_dir / "piper" / "voices"
        piper_exe = _locate_piper_binary(bin_dir)
        model_path = voices_dir / "en_US-lessac-medium.onnx"
        cfg_path = voices_dir / "en_US-lessac-medium.onnx.json"
        installed = piper_exe is not None and model_path.is_file() and cfg_path.is_file()
        paths = (
            {
                "piper_binary_path": str(piper_exe),
                "piper_model_path": str(model_path),
                "piper_config_path": str(cfg_path),
            }
            if installed and piper_exe is not None
            else {}
        )
        return installed, paths

    return False, {}


def _is_kokoro_package_installed() -> bool:
    try:
        return importlib.util.find_spec("kokoro_onnx") is not None
    except (ImportError, ValueError):
        return False


def _emit_progress(
    progress_cb: Optional[ProgressCallback],
    *,
    pack_id: str,
    status: str,
    filename: str,
    completed_bytes: int,
    total_bytes: Optional[int],
) -> None:
    if progress_cb is None:
        return
    pct: Optional[float] = None
    if total_bytes is not None and total_bytes > 0:
        pct = round(min(100.0, (float(completed_bytes) / float(total_bytes)) * 100.0), 1)
    elif status == "installed":
        pct = 100.0
    progress_cb(
        {
            "pack_id": pack_id,
            "status": status,
            "file": filename,
            "completed_bytes": int(completed_bytes),
            "total_bytes": int(total_bytes) if total_bytes is not None else None,
            "percent": pct,
        }
    )


def _parse_content_length(raw_value: Optional[str]) -> Optional[int]:
    if not raw_value:
        return None
    try:
        val = int(raw_value.strip())
    except ValueError:
        return None
    return val if val >= 0 else None


async def _download_asset(
    client: httpx.AsyncClient,
    *,
    pack_id: str,
    asset: VoicePackAsset,
    dest: Path,
    progress_cb: Optional[ProgressCallback],
) -> None:
    """Downloads a single asset atomically with strict HTTPS redirect allowlisting."""
    current_url = _validate_download_url(asset.url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(f"{dest.name}.part")
    if part_path.exists():
        part_path.unlink()

    completed = 0
    total_bytes: Optional[int] = None
    try:
        for hop in range(MAX_REDIRECT_HOPS + 1):
            current_url = _validate_download_url(current_url)
            async with client.stream("GET", current_url) as resp:
                if resp.status_code in _REDIRECT_STATUSES:
                    if hop >= MAX_REDIRECT_HOPS:
                        raise ValueError(
                            f"Too many redirects ({MAX_REDIRECT_HOPS}) downloading {asset.filename}."
                        )
                    location = resp.headers.get("location")
                    if not location:
                        raise ValueError(f"Redirect missing Location header for {asset.filename}.")
                    current_url = _validate_download_url(urljoin(current_url, location))
                    continue

                if resp.status_code < 200 or resp.status_code >= 300:
                    raise RuntimeError(
                        f"Failed to download {asset.filename}: HTTP {resp.status_code}"
                    )

                total_bytes = _parse_content_length(resp.headers.get("content-length"))
                if total_bytes is not None and total_bytes > MAX_ASSET_BYTES:
                    raise ValueError(
                        f"Asset {asset.filename} exceeds max size ({total_bytes} > {MAX_ASSET_BYTES})."
                    )

                _emit_progress(
                    progress_cb,
                    pack_id=pack_id,
                    status="downloading",
                    filename=asset.filename,
                    completed_bytes=0,
                    total_bytes=total_bytes,
                )
                last_emit = time.monotonic()
                with open(part_path, "wb") as out:
                    async for chunk in resp.aiter_bytes(_CHUNK_SIZE):
                        if not chunk:
                            continue
                        completed += len(chunk)
                        if completed > MAX_ASSET_BYTES:
                            raise ValueError(
                                f"Asset {asset.filename} exceeded max byte limit ({MAX_ASSET_BYTES})."
                            )
                        out.write(chunk)
                        now = time.monotonic()
                        if now - last_emit >= _PROGRESS_INTERVAL_S:
                            _emit_progress(
                                progress_cb,
                                pack_id=pack_id,
                                status="downloading",
                                filename=asset.filename,
                                completed_bytes=completed,
                                total_bytes=total_bytes,
                            )
                            last_emit = now

                os.replace(part_path, dest)
                _emit_progress(
                    progress_cb,
                    pack_id=pack_id,
                    status="downloading",
                    filename=asset.filename,
                    completed_bytes=completed,
                    total_bytes=total_bytes if total_bytes is not None else completed,
                )
                return
    except Exception:
        if part_path.exists():
            try:
                part_path.unlink()
            except OSError:
                pass
        raise


def list_voice_packs(
    models_dir: Path,
    *,
    cfg_speech: Any = None,
    cosyvoice_available: bool = False,
) -> list[dict[str, Any]]:
    """Returns catalog metadata and live installation status for all voice packs."""
    root = Path(models_dir)
    active_provider = str(getattr(cfg_speech, "tts_provider", "builtin") or "builtin").strip().lower()
    kokoro_pkg = _is_kokoro_package_installed()
    results: list[dict[str, Any]] = []

    for spec in VOICE_PACK_CATALOG:
        paths: dict[str, str] = {}
        if spec.id == "builtin_sapi5":
            installed = True
        elif spec.id == "cosyvoice_external":
            installed = bool(cosyvoice_available)
        else:
            installed, paths = _resolve_pack_paths(spec.id, root)

        entry: dict[str, Any] = {
            "id": spec.id,
            "name": spec.name,
            "provider": spec.provider,
            "size_mb": spec.size_mb,
            "downloadable": spec.downloadable,
            "recommended": spec.recommended,
            "description": spec.description,
            "installed": installed,
            "active": active_provider == spec.provider and installed,
            "paths": paths,
        }
        if spec.id == "kokoro_neural":
            entry["package_installed"] = kokoro_pkg
        results.append(entry)
    return results


async def install_voice_pack(
    pack_id: str,
    models_dir: Path,
    *,
    progress_cb: Optional[ProgressCallback] = None,
    transport: Any = None,
) -> dict[str, Any]:
    """Downloads and verifies an opt-in voice pack into models_dir."""
    clean_id = (pack_id or "").strip().lower()
    spec = _CATALOG_BY_ID.get(clean_id)
    if spec is None:
        raise ValueError(f"Unknown voice pack: '{pack_id}'.")
    if not spec.downloadable or not spec.assets:
        raise ValueError(f"Voice pack '{clean_id}' is not downloadable.")

    root = Path(models_dir)
    root.mkdir(parents=True, exist_ok=True)
    current_file = ""
    timeout = httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=15.0)
    try:
        async with httpx.AsyncClient(
            follow_redirects=False,
            trust_env=False,
            timeout=timeout,
            transport=transport,
        ) as client:
            for asset in spec.assets:
                current_file = asset.filename
                dest = root / asset.rel_dest
                await _download_asset(
                    client,
                    pack_id=spec.id,
                    asset=asset,
                    dest=dest,
                    progress_cb=progress_cb,
                )
                if asset.asset_type == "zip":
                    _emit_progress(
                        progress_cb,
                        pack_id=spec.id,
                        status="extracting",
                        filename=asset.filename,
                        completed_bytes=0,
                        total_bytes=None,
                    )
                    bin_dir = root / "piper" / "bin"
                    try:
                        await asyncio.to_thread(_safe_extract_zip, dest, bin_dir)
                    finally:
                        if dest.exists():
                            try:
                                dest.unlink()
                            except OSError:
                                pass
    except Exception:
        _emit_progress(
            progress_cb,
            pack_id=spec.id,
            status="error",
            filename=current_file,
            completed_bytes=0,
            total_bytes=None,
        )
        raise

    installed, paths = _resolve_pack_paths(spec.id, root)
    if not installed:
        _emit_progress(
            progress_cb,
            pack_id=spec.id,
            status="error",
            filename=current_file,
            completed_bytes=0,
            total_bytes=None,
        )
        raise RuntimeError(f"Voice pack '{spec.id}' finished downloading but expected files are missing.")

    _emit_progress(
        progress_cb,
        pack_id=spec.id,
        status="installed",
        filename="",
        completed_bytes=0,
        total_bytes=0,
    )
    return {
        "pack_id": spec.id,
        "status": "installed",
        "provider": spec.provider,
        "paths": paths,
    }
