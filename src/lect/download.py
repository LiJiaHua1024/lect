"""Zero-dependency model bundle downloader with dual mirrors and SHA-256 verification."""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import weakref
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from lect._version import __version__

ModelVariant = Literal["default", "fast"]

HF_REPO_ID = "LiJiaHua1024/lect"
GITHUB_REPO = "LiJiaHua1024/lect"
RELEASE_TAG = "v0.5.0"
_ALLOWED_SCHEMES = frozenset({"http", "https"})


class _TargetLock:
    """Weak-referenceable lock wrapper so ephemeral download targets do not leak memory."""

    def __init__(self) -> None:
        self.lock = threading.Lock()


_TARGET_LOCKS_GUARD = threading.Lock()
_TARGET_LOCKS: weakref.WeakValueDictionary[Path, _TargetLock] = weakref.WeakValueDictionary()


def _lock_for_target(path: Path) -> _TargetLock:
    key = path.resolve()
    with _TARGET_LOCKS_GUARD:
        holder = _TARGET_LOCKS.get(key)
        if holder is None:
            holder = _TargetLock()
            _TARGET_LOCKS[key] = holder
        return holder


@contextlib.contextmanager
def _process_file_lock(target_path: Path) -> Iterator[None]:
    """Serialize concurrent downloads across processes using an adjacent `.lock` file."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target_path.with_name(f".{target_path.name}.lock")
    fh = lock_path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            if fh.tell() == 0 and lock_path.stat().st_size == 0:
                fh.write(b"\0")
                fh.flush()
            fh.seek(0)
            while True:
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.05)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                with contextlib.suppress(OSError):
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                with contextlib.suppress(OSError):
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    finally:
        fh.close()


@dataclass(frozen=True, slots=True)
class ModelSpec:
    variant: str
    filename: str
    sha256: str
    size_bytes: int


MODEL_SPECS: dict[str, ModelSpec] = {
    "default": ModelSpec(
        variant="default",
        filename="lect_v05.lect",
        sha256="10972a2f88e88028b185cf18412e164a3695885dbd11813b114f80f70ec1d0a7",
        size_bytes=32_931_908,
    ),
    "fast": ModelSpec(
        variant="fast",
        filename="lect_v05_fast.lect",
        sha256="efc3a1c8cbb615ec09fdad5d0ca3e3a0e0e0243f04200c32d579ae7cca44ebf2",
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


def _validate_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES or not parsed.netloc:
        raise ValueError(f"Unsupported download URL (expected http/https): {url!r}")


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validate every HTTP redirect target against the allowed URL scheme policy."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        _validate_url(resolved)
        return super().redirect_request(req, fp, code, msg, headers, resolved)


_HTTP_OPENER = urllib.request.build_opener(_SafeRedirectHandler())


def _verify_file_integrity(
    path: Path,
    *,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"lect model bundle is not a regular file: {path}")
    if expected_size is not None:
        actual_size = path.stat().st_size
        if actual_size != expected_size:
            raise ValueError(
                f"Model size mismatch for {path.name}: expected {expected_size} bytes, got {actual_size}"
            )
    if expected_sha256 is not None:
        actual_sha = _sha256_file(path)
        if actual_sha != expected_sha256.lower():
            raise ValueError(
                f"SHA-256 checksum mismatch for {path.name}: expected {expected_sha256.lower()}, got {actual_sha}"
            )


def _replace_with_retry(
    tmp_path: Path,
    dest: Path,
    *,
    expected_size: int | None,
    expected_sha256: str | None,
) -> bool:
    """Atomically replace `dest` with `tmp_path`, tolerating transient Windows sharing locks.

    Returns True if `tmp_path` was moved to `dest`, False only if an identical SHA-256-verified
    `dest` already won the race (caller should unlink `tmp_path`).
    """
    last_err: PermissionError | None = None
    for attempt in range(5):
        try:
            os.replace(tmp_path, dest)
            return True
        except PermissionError as exc:
            last_err = exc
            time.sleep(0.02 * (attempt + 1))
            if expected_sha256 is not None:
                try:
                    if (
                        dest.is_file()
                        and (expected_size is None or dest.stat().st_size == expected_size)
                        and _sha256_file(dest) == expected_sha256.lower()
                    ):
                        return False
                except OSError:
                    continue
    assert last_err is not None
    raise last_err


def _stream_download(
    url: str,
    dest: Path,
    expected_sha256: str | None,
    *,
    expected_size: int | None = None,
    max_bytes: int | None = None,
    timeout: float = 30.0,
    show_progress: bool = False,
) -> None:
    _validate_url(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    limit = max_bytes if max_bytes is not None else expected_size
    tmp_path: Path | None = None
    req = urllib.request.Request(url, headers={"User-Agent": f"lect/{__version__}"})
    h = hashlib.sha256()
    downloaded = 0
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dest.parent,
            prefix=f".{dest.name}.tmp.",
            suffix=".part",
            delete=False,
        ) as out_fh:
            tmp_path = Path(out_fh.name)
            with _HTTP_OPENER.open(req, timeout=timeout) as resp:
                final_url = resp.geturl()
                if final_url:
                    _validate_url(final_url)
                raw_len = resp.headers.get("Content-Length")
                total = int(raw_len) if (raw_len and raw_len.isdigit()) else 0
                if limit is not None and total > limit:
                    raise ValueError(
                        f"Download Content-Length ({total} bytes) exceeds limit ({limit} bytes) for {dest.name}"
                    )
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    downloaded += len(chunk)
                    if limit is not None and downloaded > limit:
                        raise ValueError(
                            f"Download exceeded maximum allowed size ({limit} bytes) for {dest.name}"
                        )
                    out_fh.write(chunk)
                    h.update(chunk)
                    if show_progress and total > 0:
                        pct = min(100.0, downloaded * 100.0 / total)
                        mb_d = downloaded / (1024 * 1024)
                        mb_t = total / (1024 * 1024)
                        sys.stderr.write(f"\rDownloading {dest.name}: {mb_d:5.1f}/{mb_t:5.1f} MB ({pct:5.1f}%)")
                        sys.stderr.flush()
        if show_progress:
            sys.stderr.write("\n")
            sys.stderr.flush()
        if expected_size is not None and downloaded != expected_size:
            raise ValueError(
                f"Download size mismatch for {dest.name}: expected {expected_size} bytes, got {downloaded}"
            )
        digest = h.hexdigest()
        if expected_sha256 and digest != expected_sha256.lower():
            raise ValueError(
                f"SHA-256 checksum mismatch for {dest.name}: expected {expected_sha256.lower()}, got {digest}"
            )
        if _replace_with_retry(
            tmp_path,
            dest,
            expected_size=expected_size,
            expected_sha256=expected_sha256,
        ):
            tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            with contextlib.suppress(OSError):
                tmp_path.unlink()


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

    holder = _lock_for_target(target_path)
    with holder.lock, _process_file_lock(target_path):
        if target_path.is_file() and not force:
            if not verify:
                return target_path
            if target_path.stat().st_size == spec.size_bytes and _sha256_file(target_path) == spec.sha256:
                return target_path

        urls = mirror_urls if mirror_urls is not None else build_mirror_urls(spec.filename)
        errors: list[str] = []
        for url in urls:
            try:
                _stream_download(
                    url,
                    target_path,
                    spec.sha256 if verify else None,
                    expected_size=spec.size_bytes if verify else None,
                    max_bytes=spec.size_bytes,
                    timeout=timeout,
                    show_progress=show_progress,
                )
                return target_path
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, ValueError) as exc:
                errors.append(f"{url} -> {exc}")

        detail = "\n  - ".join(errors)
        raise RuntimeError(
            f"Failed to download lect model bundle '{spec.filename}' from all mirrors:\n  - {detail}\n"
            "You can set HF_ENDPOINT, LECT_MIRROR_URLS, or point LECT_MODEL_PATH to a local .lect file."
        )
