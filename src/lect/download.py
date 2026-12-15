"""Zero-dependency model bundle downloader with dual mirrors and SHA-256 verification."""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ModelVariant = Literal["default", "fast"]

HF_REPO_ID = "LiJiaHua1024/lect"
GITHUB_REPO = "LiJiaHua1024/lect"
RELEASE_TAG = "v0.4.0"


@dataclass(frozen=True, slots=True)
class ModelSpec:
    variant: str
    filename: str
    sha256: str
    size_bytes: int


MODEL_SPECS: dict[str, ModelSpec] = {
    "default": ModelSpec(
        variant="default",
        filename="lect_v04.lect",
        sha256="f21992cf594e47e7203f4975cd678dd9e6c9bec48c52009276515c0aa460f966",
        size_bytes=32_931_908,
    ),
    "fast": ModelSpec(
        variant="fast",
        filename="lect_v04_fast.lect",
        sha256="1379b74ad517df6504946655b47bd6485c9cbca2d827e3e42ed0d9150712c621",
        size_bytes=29_590_248,
    ),
}


def cache_dir() -> Path:
    """Return the local model cache directory (`LECT_CACHE_DIR` -> `$XDG_CACHE_HOME/lect` -> `~/.cache/lect`)."""
    env = os.environ.get("LECT_CACHE_DIR")
    if env:
        return Path(env).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg).expanduser() / "lect"
    return Path.home() / ".cache" / "lect"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_mirror_urls(filename: str) -> list[str]:
    """Return ordered download URLs honoring `LECT_MIRROR_URLS` and `HF_ENDPOINT`."""
    custom = os.environ.get("LECT_MIRROR_URLS")
    if custom:
        urls = [u.strip().rstrip("/") for u in custom.split(",") if u.strip()]
        return [u if u.endswith(filename) else f"{u}/{filename}" for u in urls]

    hf_base = os.environ.get("HF_ENDPOINT", "https://huggingface.co").strip().rstrip("/")
    hf_url = f"{hf_base}/{HF_REPO_ID}/resolve/main/{filename}"
    gh_url = f"https://github.com/{GITHUB_REPO}/releases/download/{RELEASE_TAG}/{filename}"

    # If user explicitly set a custom HF mirror (e.g. hf-mirror.com), try it first;
    # otherwise try Hugging Face first and fall back seamlessly to GitHub Releases CDN.
    return [hf_url, gh_url]


def _stream_download(
    url: str,
    dest: Path,
    expected_sha256: str | None,
    *,
    timeout: float = 30.0,
    show_progress: bool = False,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    req = urllib.request.Request(url, headers={"User-Agent": "lect/0.4.0"})
    h = hashlib.sha256()
    downloaded = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            with tmp.open("wb") as out_fh:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    out_fh.write(chunk)
                    h.update(chunk)
                    downloaded += len(chunk)
                    if show_progress and total > 0:
                        pct = min(100.0, downloaded * 100.0 / total)
                        mb_d = downloaded / (1024 * 1024)
                        mb_t = total / (1024 * 1024)
                        sys.stderr.write(f"\rDownloading {dest.name}: {mb_d:5.1f}/{mb_t:5.1f} MB ({pct:5.1f}%)")
                        sys.stderr.flush()
        if show_progress:
            sys.stderr.write("\n")
            sys.stderr.flush()
        digest = h.hexdigest()
        if expected_sha256 and digest != expected_sha256:
            raise ValueError(
                f"SHA-256 checksum mismatch for {dest.name}: expected {expected_sha256}, got {digest}"
            )
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def download_model(
    variant: ModelVariant = "default",
    *,
    dest_dir: str | os.PathLike[str] | None = None,
    force: bool = False,
    verify: bool = True,
    show_progress: bool = False,
    mirror_urls: list[str] | None = None,
    timeout: float = 30.0,
) -> Path:
    """Download and SHA-256 verify a `.lect` model bundle into the local cache directory."""
    if variant not in MODEL_SPECS:
        raise ValueError(f"Unknown model variant {variant!r}; expected one of {sorted(MODEL_SPECS)}")
    spec = MODEL_SPECS[variant]
    target_dir = Path(dest_dir) if dest_dir is not None else cache_dir()
    target_path = target_dir / spec.filename

    if target_path.exists() and not force and (not verify or _sha256_file(target_path) == spec.sha256):
        return target_path

    urls = mirror_urls if mirror_urls is not None else build_mirror_urls(spec.filename)
    errors: list[str] = []
    for url in urls:
        try:
            _stream_download(
                url,
                target_path,
                spec.sha256 if verify else None,
                timeout=timeout,
                show_progress=show_progress,
            )
            return target_path
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            errors.append(f"{url} -> {exc}")

    detail = "\n  - ".join(errors)
    raise RuntimeError(
        f"Failed to download lect model bundle '{spec.filename}' from all mirrors:\n  - {detail}\n"
        "You can set HF_ENDPOINT, LECT_MIRROR_URLS, or point LECT_MODEL_PATH to a local .lect file."
    )
