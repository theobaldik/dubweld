"""On-disk cache of decoded features, keyed by file signature, so re-analyzing a pair is fast."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import zipfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

from dubweld.features import Features

log = logging.getLogger(__name__)

# Bump when feature extraction changes, so stale entries are never read
FEATURE_VERSION = 3
# An episode takes about 8 MB per audio track, a movie 50
MAX_BYTES = 1_000_000_000


def default_cache_dir() -> Path:
    """`$XDG_CACHE_HOME/dubweld`, or `~/.cache/dubweld`."""
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "dubweld"


def _key(path: Path, audio_index: int, size: int, mtime: float) -> str:
    raw = f"{Path(path).resolve()}|{size}|{mtime:.6f}|{audio_index}|v{FEATURE_VERSION}"
    return hashlib.sha1(raw.encode()).hexdigest()


def _prune(cache_dir: Path, keep: Path) -> None:
    """Delete the least recently used entries beyond `MAX_BYTES`, but never `keep` or files that are no entries."""
    entries = [(f, f.stat()) for f in cache_dir.glob("features-*.npz") if f != keep]
    total = keep.stat().st_size
    for file, stat in sorted(entries, key=lambda e: -e[1].st_mtime):
        total += stat.st_size
        if total > MAX_BYTES:
            log.debug("removing old cache entry %s", file)
            file.unlink(missing_ok=True)


def features(
    path: Path,
    audio_index: int,
    size: int,
    mtime: float,
    cache_dir: Path | None,
    compute: Callable[[], Features],
) -> Features:
    """Load features from `cache_dir`, or compute and store them; with no `cache_dir`, always compute."""
    if cache_dir is None:
        return compute()
    file = Path(cache_dir) / f"features-{_key(path, audio_index, size, mtime)}.npz"
    if file.is_file():
        try:
            with np.load(file) as data:
                found = Features(bands=data["bands"], env_db=data["env_db"])
            log.debug("features of %s from cache", Path(path).name)
            with contextlib.suppress(OSError):
                os.utime(file)  # `_prune` goes by the last use
            return found
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as e:
            log.debug("ignoring unreadable cache entry %s: %s", file, e)
    result = compute()
    try:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        tmp = file.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(tmp, bands=result.bands, env_db=result.env_db)
        tmp.replace(file)
        _prune(Path(cache_dir), keep=file)
    except OSError as e:
        log.debug("cannot write cache %s: %s", file, e)
    return result
