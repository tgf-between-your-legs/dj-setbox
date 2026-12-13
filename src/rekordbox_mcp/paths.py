"""Where dj-setbox keeps its files by default.

Running from a source checkout (pyproject.toml two levels above the package): next to the repo,
so existing setups keep `./backups` and `./data`. Installed as a package: `~/.dj-setbox/`.
Heavy ML models, stem caches, previews, and rendered playlist edits default to `D:/dj-setbox`
when a `D:` drive exists (or `RBMCP_MEDIA_DIR` when set), keeping `C:` completely free.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_PKG = Path(__file__).resolve().parent


def home() -> Path:
    repo = _PKG.parents[1]
    if (repo / "pyproject.toml").exists() and (repo / "src").is_dir():
        return repo
    return Path.home() / ".dj-setbox"


def backups() -> Path:
    env = os.environ.get("REKORDBOX_BACKUP_DIR")
    return Path(env) if env else home() / "backups"


def engine_db() -> Path:
    env = os.environ.get("RBMCP_ENGINE_DB")
    return Path(env) if env else home() / "data" / "engine.db"


def media_root() -> Path:
    """Root directory for heavy ML checkpoints, stem FLACs, ML caches, previews, and stem edits."""
    env = os.environ.get("RBMCP_MEDIA_DIR")
    if env:
        return Path(env)
    d_drive = Path("D:/")
    if d_drive.exists():
        return d_drive / "dj-setbox"
    return home() / "media"


def models_dir() -> Path:
    p = media_root() / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


def stems_dir() -> Path:
    p = media_root() / "stems"
    p.mkdir(parents=True, exist_ok=True)
    return p


def ml_cache_dir() -> Path:
    p = media_root() / "ml_cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


def edits_dir() -> Path:
    p = media_root() / "edits"
    p.mkdir(parents=True, exist_ok=True)
    return p


def previews_dir() -> Path:
    p = media_root() / "previews"
    p.mkdir(parents=True, exist_ok=True)
    return p


def configure_ml_env() -> dict[str, str]:
    """Point Hugging Face, PyTorch, and audio-separator caches into `models_dir()` before ML imports."""
    m = models_dir()
    hf = m / "hf"
    torch_dir = m / "torch"
    sep_dir = m / "audio_separator"
    tmp_dir = media_root() / "tmp"
    for d in (hf, torch_dir, sep_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)
    env_map = {
        "HF_HOME": str(hf),
        "HUGGINGFACE_HUB_CACHE": str(hf / "hub"),
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
        "TORCH_HOME": str(torch_dir),
        "AUDIO_SEPARATOR_MODEL_DIR": str(sep_dir),
    }
    for k, v in env_map.items():
        os.environ.setdefault(k, v)
    exe_dir = str(Path(sys.executable).resolve().parent)
    cur_path = os.environ.get("PATH", "")
    if exe_dir and exe_dir.lower() not in cur_path.lower().split(os.pathsep):
        os.environ["PATH"] = f"{exe_dir}{os.pathsep}{cur_path}" if cur_path else exe_dir
    return env_map
