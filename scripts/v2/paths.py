"""Centralized dynamic paths, media constants, and offline tool discovery."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
ROOT = PROJECT_DIR.parent
EDIT_V2 = PROJECT_DIR  # Backwards-compatible alias


def resolve_raw_media_root(raw_media_root: str | None = None) -> Path:
    """Resolve raw footage root from env, film.json setting, or PROJECT_DIR/footage."""
    env_val = os.environ.get("VIDEO_RAW_MEDIA_ROOT", "").strip()
    if env_val:
        return Path(env_val).expanduser()

    if raw_media_root and str(raw_media_root).strip():
        candidate = Path(str(raw_media_root).strip()).expanduser()
        if candidate.is_absolute():
            return candidate
        rel_project = PROJECT_DIR / candidate
        if rel_project.exists():
            return rel_project
        rel_root = ROOT / candidate
        if rel_root.exists():
            return rel_root
        return rel_project

    return PROJECT_DIR / "footage"


RAW_MEDIA_ROOT = resolve_raw_media_root()


def resolve_media_path(
    rel_path: str | Path,
    raw_media_root: str | Path | None = None,
    *,
    prefer_project: bool = False,
) -> Path:
    """Resolve a relative media/asset path against raw root, PROJECT_DIR, and ROOT."""
    p = Path(rel_path)
    if p.is_absolute():
        return p

    bases: list[Path] = []
    if prefer_project:
        bases.append(PROJECT_DIR)
    if raw_media_root is not None:
        raw_base = (
            resolve_raw_media_root(str(raw_media_root))
            if isinstance(raw_media_root, str)
            else Path(raw_media_root)
        )
        bases.append(raw_base)
    bases.extend([RAW_MEDIA_ROOT, PROJECT_DIR, ROOT])

    seen: set[Path] = set()
    ordered_bases: list[Path] = []
    for base in bases:
        if base not in seen:
            seen.add(base)
            ordered_bases.append(base)

    for base in ordered_bases:
        cand = base / p
        if cand.is_file():
            return cand

    return ordered_bases[0] / p


def _discover_hf_bin() -> str:
    npx_matches = sorted(
        Path.home().glob(".npm/_npx/*/node_modules/.bin/hyperframes")
    )
    for match in reversed(npx_matches):
        if match.is_file():
            return str(match)
    which_hf = shutil.which("hyperframes")
    if which_hf:
        return which_hf
    return "hyperframes"


def _discover_browser_bin() -> str:
    matches = sorted(
        Path.home().glob(
            ".cache/ms-playwright/chromium_headless_shell-*/"
            "chrome-headless-shell-linux64/chrome-headless-shell"
        )
    )
    for match in reversed(matches):
        if match.is_file():
            return str(match)
    return ""


def _discover_gyroflow_bin() -> Path:
    env_bin = os.environ.get("GYROFLOW_BIN", "").strip()
    if env_bin:
        return Path(env_bin).expanduser()
    local_bin = PROJECT_DIR / "tools" / "gyroflow" / "Gyroflow" / "gyroflow"
    if local_bin.is_file():
        return local_bin
    shared_bin = ROOT / "tools" / "gyroflow" / "Gyroflow" / "gyroflow"
    if shared_bin.is_file():
        return shared_bin
    which_gf = shutil.which("gyroflow")
    if which_gf:
        return Path(which_gf)
    return local_bin


ASSETS_DIR = PROJECT_DIR / "assets"
MUSIC_DIR = ASSETS_DIR / "music"
MODELS_DIR = ASSETS_DIR / "models"
GRAPHICS_DIR = ASSETS_DIR / "graphics"
RNNOISE_MODEL = MODELS_DIR / "sh.rnnn"

LIBRARY_DIR = PROJECT_DIR / "library"
TECHNICAL_JSON = LIBRARY_DIR / "technical.json"
EDITORIAL_JSON = LIBRARY_DIR / "editorial.json"
SUBTITLES_SOURCE_JSON = LIBRARY_DIR / "subtitles_source.json"

DAYS_DIR = PROJECT_DIR / "days"
FILM_JSON = PROJECT_DIR / "film.json"

CACHE_DIR = PROJECT_DIR / "cache"
VETTING_DIR = CACHE_DIR / "vetting"
VETTING_STRIPS_DIR = VETTING_DIR / "strips"
VIDEO_720P_DIR = CACHE_DIR / "video_720p"
VIDEO_1080P_DIR = CACHE_DIR / "video_1080p"
AUDIO_CLIPS_DIR = CACHE_DIR / "audio_clips"
AUDIO_STEMS_DIR = CACHE_DIR / "audio_stems"
SEGMENTS_720P_DIR = CACHE_DIR / "segments_720p"
SEGMENTS_1080P_DIR = CACHE_DIR / "segments_1080p"
TITLES_CACHE_DIR = CACHE_DIR / "titles"
PLANS_CACHE_DIR = CACHE_DIR / "plans"
GYROFLOW_CACHE_DIR = CACHE_DIR / "gyroflow"

REVIEW_DIR = PROJECT_DIR / "review"
REVIEW_DAYS_DIR = REVIEW_DIR / "days"

OUT_DIR = PROJECT_DIR / "out"
OUT_PREVIEWS_DIR = OUT_DIR / "previews"

FPS_STR = "30000/1001"
FPS_VAL = 30000.0 / 1001.0

HF_BIN = _discover_hf_bin()
BROWSER_BIN = _discover_browser_bin()

FONT_BOLD = os.environ.get(
    "VIDEO_FONT_BOLD", "/usr/share/fonts/rsms-inter-fonts/Inter-Bold.ttf"
)
FONT_MED = os.environ.get(
    "VIDEO_FONT_MED", "/usr/share/fonts/rsms-inter-fonts/InterDisplay-Medium.ttf"
)

GYROFLOW_BIN = _discover_gyroflow_bin()
GYROFLOW_LD_PATH = os.environ.get("GYROFLOW_LD_PATH", "/usr/lib64/rocm/llvm/lib")

_REQUIRED_DIRS = (
    MUSIC_DIR,
    MODELS_DIR,
    GRAPHICS_DIR,
    LIBRARY_DIR,
    DAYS_DIR,
    VETTING_STRIPS_DIR,
    VIDEO_720P_DIR,
    VIDEO_1080P_DIR,
    AUDIO_CLIPS_DIR,
    AUDIO_STEMS_DIR,
    SEGMENTS_720P_DIR,
    SEGMENTS_1080P_DIR,
    TITLES_CACHE_DIR,
    PLANS_CACHE_DIR,
    GYROFLOW_CACHE_DIR,
    REVIEW_DAYS_DIR,
    OUT_PREVIEWS_DIR,
)


def ensure_dirs() -> None:
    """Create all project asset, library, day, cache, review, and output directories."""
    project_resolved = PROJECT_DIR.resolve()
    for directory in _REQUIRED_DIRS:
        resolved = directory.resolve()
        if resolved != project_resolved and project_resolved not in resolved.parents:
            raise ValueError(
                f"Refusing to create directory outside PROJECT_DIR ({PROJECT_DIR}): {directory}"
            )
        directory.mkdir(parents=True, exist_ok=True)
