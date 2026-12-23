"""Centralized dynamic paths, media constants, and offline tool discovery."""

from __future__ import annotations

import json
import os
import shutil
from fractions import Fraction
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


def _discover_deep_filter_bin() -> Path:
    env_bin = os.environ.get("DEEP_FILTER_BIN", "").strip()
    if env_bin:
        return Path(env_bin).expanduser()
    local_bin = PROJECT_DIR / "tools" / "deepfilternet" / "deep-filter"
    if local_bin.is_file():
        return local_bin
    shared_bin = ROOT / "tools" / "deepfilternet" / "deep-filter"
    if shared_bin.is_file():
        return shared_bin
    which_df = shutil.which("deep-filter")
    if which_df:
        return Path(which_df)
    return local_bin


ASSETS_DIR = PROJECT_DIR / "assets"
MUSIC_DIR = ASSETS_DIR / "music"
GRAPHICS_DIR = ASSETS_DIR / "graphics"

LIBRARY_DIR = PROJECT_DIR / "library"
TECHNICAL_JSON = LIBRARY_DIR / "technical.json"
EDITORIAL_JSON = LIBRARY_DIR / "editorial.json"
SUBTITLES_SOURCE_JSON = LIBRARY_DIR / "subtitles_source.json"
SELECTS_JSON = LIBRARY_DIR / "selects.json"
SPEECH_SCAN_JSON = LIBRARY_DIR / "speech_scan.json"
DATE_OVERRIDES_JSON = LIBRARY_DIR / "date_overrides.json"

DAYS_DIR = PROJECT_DIR / "days"
FILM_JSON = PROJECT_DIR / "film.json"
STYLES_JSON = PROJECT_DIR / "styles.json"


def _delivery_vertical() -> bool:
    """Tell whether film.json delivery.width/height describe a vertical picture."""
    try:
        data = json.loads(FILM_JSON.read_text(encoding="utf-8"))
        return int(data["delivery"]["height"]) > int(data["delivery"]["width"])
    except (OSError, ValueError, KeyError, TypeError):
        return False


# Picture orientation: False renders 16:9, True renders 9:16.
VERTICAL = _delivery_vertical()

CACHE_DIR = PROJECT_DIR / "cache"
VETTING_DIR = CACHE_DIR / "vetting"
VETTING_STRIPS_DIR = VETTING_DIR / "strips"
CLIP_PREVIEWS_DIR = CACHE_DIR / "clip_previews"
VIDEO_720P_DIR = CACHE_DIR / "video_720p"
VIDEO_1080P_DIR = CACHE_DIR / "video_1080p"
AUDIO_CLIPS_DIR = CACHE_DIR / "audio_clips"
AUDIO_STEMS_DIR = CACHE_DIR / "audio_stems"
SEGMENTS_720P_DIR = CACHE_DIR / "segments_720p"
SEGMENTS_1080P_DIR = CACHE_DIR / "segments_1080p"
# Titles of the two orientations are kept apart, so that neither is used for the other.
TITLES_CACHE_DIR = CACHE_DIR / ("titles_vertical" if VERTICAL else "titles")
PLANS_CACHE_DIR = CACHE_DIR / "plans"
GYROFLOW_CACHE_DIR = CACHE_DIR / "gyroflow"

REVIEW_DIR = PROJECT_DIR / "review"
REVIEW_DAYS_DIR = REVIEW_DIR / "days"

OUT_DIR = PROJECT_DIR / "out"
OUT_PREVIEWS_DIR = OUT_DIR / "previews"

DEFAULT_FPS = "30000/1001"
_NTSC_DECIMALS = {
    "23.976": "24000/1001",
    "23.98": "24000/1001",
    "29.97": "30000/1001",
    "59.94": "60000/1001",
}


def parse_fps(raw: str | int | float) -> Fraction:
    """Parse a frame rate such as "25", 25, "30000/1001" or "29.97" (read as 30000/1001)."""
    text = str(raw).strip()
    try:
        fps = Fraction(_NTSC_DECIMALS.get(text, text))
    except (ValueError, ZeroDivisionError):
        fps = Fraction(0)
    if not 1 <= fps <= 120:
        raise ValueError(
            f'invalid frame rate {raw!r}; use a value such as "25", "30" or "30000/1001"'
        )
    return fps


def _delivery_fps() -> Fraction:
    """Read delivery.fps from film.json, or fall back to DEFAULT_FPS.

    A missing or invalid file falls back silently: models.load_film() reports the problem.
    """
    try:
        data = json.loads(FILM_JSON.read_text(encoding="utf-8"))
        return parse_fps(data["delivery"]["fps"])
    except (OSError, ValueError, KeyError, TypeError):
        return parse_fps(DEFAULT_FPS)


def frame_size(quality: str) -> tuple[int, int]:
    """Return the rendered (width, height) of a quality name in the film's orientation."""
    sizes = {"1080p": (1920, 1080), "720p": (1280, 720)}
    if quality not in sizes:
        raise ValueError(f"Unsupported quality {quality!r}; expected '720p' or '1080p'")
    long_side, short_side = sizes[quality]
    return (short_side, long_side) if VERTICAL else (long_side, short_side)


# Delivery frame rate, set by film.json delivery.fps. Every frame-snapped duration,
# PTS timescale and GOP length derives from these.
_FPS = _delivery_fps()
FPS_STR = str(_FPS)
FPS_VAL = _FPS.numerator / _FPS.denominator
# MP4 video track timescale and the PTS step of one frame in it:
# 30000/1001 -> 30000 and 1001; 25 -> 25000 and 1000.
_TS_MULT = 1000 if _FPS.numerator < 1000 else 1
VIDEO_TIMESCALE = _FPS.numerator * _TS_MULT
FRAME_PTS_STEP = _FPS.denominator * _TS_MULT
# x264 GOP: keyframes at most 2 s and at least 1 s apart.
X264_PARAMS = (
    f"keyint={round(2 * FPS_VAL)}:min-keyint={round(FPS_VAL)}"
    ":scenecut=40:stitchable=1:repeat-headers=1"
)
# 1080p above 30 fps exceeds the macroblock rate of H.264 level 4.1.
H264_LEVEL = "4.1" if FPS_VAL <= 30 else "4.2"

HF_BIN = _discover_hf_bin()
BROWSER_BIN = _discover_browser_bin()

FONT_BOLD = os.environ.get(
    "VIDEO_FONT_BOLD", "/usr/share/fonts/rsms-inter-fonts/Inter-Bold.ttf"
)
FONT_MED = os.environ.get(
    "VIDEO_FONT_MED", "/usr/share/fonts/rsms-inter-fonts/InterDisplay-Medium.ttf"
)

GYROFLOW_BIN = _discover_gyroflow_bin()
DEEP_FILTER_BIN = _discover_deep_filter_bin()
GYROFLOW_LD_PATH = os.environ.get("GYROFLOW_LD_PATH", "/usr/lib64/rocm/llvm/lib")

_REQUIRED_DIRS = (
    MUSIC_DIR,
    GRAPHICS_DIR,
    LIBRARY_DIR,
    DAYS_DIR,
    VETTING_STRIPS_DIR,
    CLIP_PREVIEWS_DIR,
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
