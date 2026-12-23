"""Typed data models and validated JSON serialization helpers for the video pipeline.

Note on Python keyword mapping:
JSON schemas use `"in"` and `"out"` for clip trim points, `lens_issues`, and
`best_windows` intervals. Those map cleanly to `in_s` and `out_s` on the Python
dataclasses (`LensIssue`, `BestWindow`, `Cutaway`, `Beat`), while
`SourceSubtitleCue` and compiled slices keep `"src_in"` / `"src_out"`.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from . import paths

SCHEMA_VERSION = 1

__all__ = [
    "SCHEMA_VERSION",
    "TechnicalClip",
    "LensIssue",
    "BestWindow",
    "EditorialClip",
    "SourceSubtitleCue",
    "Cutaway",
    "Beat",
    "OverlaySpec",
    "DayCardSpec",
    "Segment",
    "UnitTimeline",
    "MusicAnchor",
    "MusicCue",
    "DeliverySpec",
    "FilmManifest",
    "VideoSlice",
    "AudioSlice",
    "DuckWindow",
    "CrossfadePair",
    "ProjectedCue",
    "ProjectedOverlay",
    "ClippedMusicCue",
    "CompiledSegment",
    "CompiledPlan",
    "sanitize_slug",
    "load_technical",
    "save_technical",
    "load_editorial",
    "save_editorial",
    "load_subtitles_source",
    "save_subtitles_source",
    "load_library",
    "load_unit",
    "save_unit",
    "load_film",
    "save_film",
    "load_all_units",
    "save_compiled_plan",
    "load_compiled_plan",
]


def sanitize_slug(value: str, fallback: str = "my_video_project") -> str:
    """Return a filesystem-safe slug derived from a project name or identifier."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip()).strip("_")
    return cleaned or fallback


# ---------------------------------------------------------------------------
# Library models (library/technical.json, editorial.json, subtitles_source.json)
# ---------------------------------------------------------------------------


@dataclass
class TechnicalClip:
    idx: int
    filename: str
    rel_path: str
    date: str
    tod: str
    cam: str
    width: int
    height: int
    fps: str
    color_transfer: str
    is_hlg: bool
    src_dur: float
    has_speech_raw: bool


@dataclass
class LensIssue:
    in_s: float  # JSON key: "in"
    out_s: float  # JSON key: "out"
    kind: str


@dataclass
class BestWindow:
    in_s: float  # JSON key: "in"
    out_s: float  # JSON key: "out"
    kind: str
    note: str = ""


@dataclass
class EditorialClip:
    day_num: int
    segment_hint: str = ""
    role: str = "b_roll"
    rating: int = 3
    crop: str | None = None
    focus_x: float | None = None
    recommended_speed: float = 1.0
    landmark_hint: str | None = None
    lens_issues: list[LensIssue] = field(default_factory=list)
    best_windows: list[BestWindow] = field(default_factory=list)
    visual_summary: str = ""
    used_in_v1: bool = False


@dataclass
class ClipSection:
    """A part of a clip the user marked for the edit (scripts/review_clips.py)."""

    in_s: float  # JSON key: "in"
    out_s: float  # JSON key: "out"
    note: str = ""


@dataclass
class SourceSubtitleCue:
    cue_id: str
    src_in: float
    src_out: float
    fi: str
    en: str
    status: str = "draft_small"
    check: bool = False
    whisper_raw: str = ""
    lang: str = ""  # Spoken language of the cue (ISO 639-1); empty means film.json `language`.


_ENGLISH_MARKERS = frozenset(
    "the and are you your that this with have has they there what just but very about "
    "would could because from it's i'm don't".split()
)


def english_text(cue: SourceSubtitleCue, primary_language: str = "") -> str:
    """The text of the English subtitle track for a cue ('' when there is none).

    This is `en`, or, when the cue is spoken in English (`lang`, else the film language),
    the primary text itself.
    """
    en = cue.en.strip()
    if en:
        return en
    if (cue.lang or primary_language).lower() == "en":
        return cue.fi.strip()
    return ""


def looks_english(text: str) -> bool:
    """Rough check for English text, for a warning only (never changes a render)."""
    words = re.findall(r"[a-z']+", text.lower())
    if len(words) < 3:
        return False
    return sum(w in _ENGLISH_MARKERS for w in words) >= 2


@dataclass
class ScannedCue:
    """A cue that a speech scan produced, kept in library/speech_scan.json (the scan ledger)."""

    src_in: float
    src_out: float
    text: str = ""


@dataclass
class DateOverride:
    """A recording time given by hand for a clip (library/date_overrides.json)."""

    date: str  # YYYYMMDD
    tod: str = ""  # HHMMSS; empty keeps the clip's own time of day
    how: str = "user"


# ---------------------------------------------------------------------------
# Timeline authoring models (film.json, days/*.json)
# ---------------------------------------------------------------------------


@dataclass
class Cutaway:
    at: float
    dur: float | str
    clip: str
    in_s: float = 0.0  # JSON key: "in"
    speed: float = 1.0
    ambience_db: float | None = -16.0
    audio_in: float | None = None
    crop: str | None = None
    focus_x: float | None = None
    stabilize: bool = False


@dataclass
class Beat:
    id: str
    type: str
    clip: str | None = None
    in_s: float | None = None  # JSON key: "in"
    out_s: float | None = None  # JSON key: "out"
    speed: float = 1.0
    audio_in: float | None = None
    audio_gain_db: float | None = 0.0
    j_cut_s: float = 0.0
    l_cut_s: float = 0.0
    cutaways: list[Cutaway] = field(default_factory=list)
    crop: str | None = None
    focus_x: float | None = None
    stabilize: bool = False
    suppress_subtitles: bool = False
    subtitle_ids: list[str] | None = None
    allow_speech_overlap: bool = False
    source: str | None = None
    photo: str | None = None
    duration: float | None = None
    title: str | None = None
    lines: list[str] = field(default_factory=list)
    note: str = ""


@dataclass
class OverlaySpec:
    id: str
    type: str
    beat: str
    offset_s: float = 0.0
    duration: float = 4.0
    label: str | None = None
    title: str | None = None
    subtitle: str | None = None


@dataclass
class DayCardSpec:
    segment: str
    beat: str
    offset_s: float = 0.8
    duration: float = 5.0


@dataclass
class Segment:
    id: str
    title: str
    fade_in_v: bool = False
    fade_out_v: bool = False
    fade_in_dur_s: float = 0.45
    fade_out_dur_s: float = 0.45
    overlays: list[OverlaySpec] = field(default_factory=list)
    beats: list[Beat] = field(default_factory=list)


@dataclass
class UnitTimeline:
    unit_id: str
    kind: str
    segments: list[Segment] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION
    day_number: int | None = None
    date: str | None = None
    stage_from: str | None = None
    stage_to: str | None = None
    day_card: DayCardSpec | None = None


@dataclass
class MusicAnchor:
    segment: str
    beat: str
    edge: str = "start"
    offset_s: float = 0.0


@dataclass
class MusicCue:
    id: str
    label: str
    file: str
    credit: str
    start_anchor: MusicAnchor
    end_anchor: MusicAnchor
    start_offset_s: float = 0.0
    fade_in_s: float = 2.5
    fade_out_s: float = 3.5
    base_gain_db: float = -5.5
    duck_gain_db: float = -15.5
    ambience_duck_db: float = -5.5
    outro_swell_db: float | None = None


@dataclass
class DeliverySpec:
    width: int = 1920
    height: int = 1080
    fps: str = paths.FPS_STR
    target_lufs: float = -14.0
    max_tp_db: float = -1.0


@dataclass
class FilmManifest:
    project: str = "my_video_project"
    delivery: DeliverySpec = field(default_factory=DeliverySpec)
    target_runtime_min: list[float] = field(default_factory=list)
    units: list[str] = field(default_factory=list)
    music_cues: list[MusicCue] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION
    output_slug: str | None = None
    raw_media_root: str | None = None
    language: str = "fi"
    whisper_prompt: str = ""
    youtube_intro: list[str] = field(default_factory=list)
    thumbnail: dict[str, Any] | None = None
    # Ids from styles.json, set by choose_style.py.
    style: str | None = None
    target: str | None = None

    def resolved_output_slug(self) -> str:
        """Return explicit output_slug if configured, else a sanitized project slug."""
        if self.output_slug and self.output_slug.strip():
            return sanitize_slug(self.output_slug)
        return sanitize_slug(self.project)

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        path: Path | str = Path("film.json"),
    ) -> FilmManifest:
        target = Path(path)
        sv = _check_schema_version(data, target)
        _require_keys(
            data,
            ("project", "delivery", "target_runtime_min", "units", "music_cues"),
            target,
            non_null=True,
        )
        trm_raw = _require_list(data["target_runtime_min"], "target_runtime_min", target)
        units_raw = _require_list(data["units"], "units", target)
        cues_raw = _require_list(data["music_cues"], "music_cues", target)

        yt_intro_val = data.get("youtube_intro")
        if yt_intro_val is None:
            yt_intro: list[str] = []
        else:
            yt_intro_raw = _require_list(yt_intro_val, "youtube_intro", target)
            yt_intro = [str(line) for line in yt_intro_raw]

        thumb_val = data.get("thumbnail")
        if thumb_val is not None and not isinstance(thumb_val, dict):
            raise ValueError(f"{target}: 'thumbnail' must be an object or null")

        return cls(
            schema_version=sv,
            project=str(data["project"]),
            delivery=_delivery_from_dict(data["delivery"], target, "delivery"),
            target_runtime_min=[float(x) for x in trm_raw],
            units=[str(u) for u in units_raw],
            music_cues=[
                _music_cue_from_dict(mc, target, f"music_cues[{idx}]")
                for idx, mc in enumerate(cues_raw)
            ],
            output_slug=_opt_str_or_none(data, "output_slug"),
            raw_media_root=_opt_str_or_none(data, "raw_media_root"),
            language=_opt_str(data, "language", "fi"),
            whisper_prompt=_opt_str(data, "whisper_prompt", ""),
            youtube_intro=yt_intro,
            thumbnail=dict(thumb_val) if thumb_val is not None else None,
            style=_opt_str_or_none(data, "style"),
            target=_opt_str_or_none(data, "target"),
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "project": self.project,
        }
        if self.output_slug is not None:
            payload["output_slug"] = self.output_slug
        if self.raw_media_root is not None:
            payload["raw_media_root"] = self.raw_media_root
        if self.language != "fi":
            payload["language"] = self.language
        if self.whisper_prompt:
            payload["whisper_prompt"] = self.whisper_prompt
        if self.youtube_intro:
            payload["youtube_intro"] = list(self.youtube_intro)
        if self.thumbnail is not None:
            payload["thumbnail"] = dict(self.thumbnail)
        if self.style is not None:
            payload["style"] = self.style
        if self.target is not None:
            payload["target"] = self.target
        payload["delivery"] = _delivery_to_dict(self.delivery)
        payload["target_runtime_min"] = list(self.target_runtime_min)
        payload["units"] = list(self.units)
        payload["music_cues"] = [_music_cue_to_dict(mc) for mc in self.music_cues]
        return payload


# ---------------------------------------------------------------------------
# Compiled plan models (cache/plans/<scope>.json)
# ---------------------------------------------------------------------------


@dataclass
class VideoSlice:
    slice_id: str
    beat_id: str
    kind: str
    clip_id: str | None = None
    rel_path: str = ""
    src_in: float = 0.0
    src_out: float = 0.0
    speed: float = 1.0
    n_frames: int = 0
    dur_s: float = 0.0
    tl_local_start: float = 0.0
    tl_local_end: float = 0.0
    width: int = 0
    height: int = 0
    is_hlg: bool = False
    crop: str | None = None
    focus_x: float = 0.5
    stabilize: bool = False
    title: str | None = None
    lines: list[str] = field(default_factory=list)
    note: str = ""


@dataclass
class AudioSlice:
    audio_id: str
    beat_id: str
    track: str
    kind: str
    clip_id: str
    rel_path: str
    src_in: float
    src_out: float
    tl_local_start: float
    tl_local_end: float
    start_sample: int
    n_samples: int
    gain_db: float = 0.0
    is_slowmo_1x: bool = False


@dataclass
class DuckWindow:
    audio_id: str
    start_s: float
    end_s: float
    duck_db: float = -10.0
    ramp_s: float = 0.35


@dataclass
class CrossfadePair:
    outgoing_audio_id: str
    incoming_audio_id: str
    start_s: float
    end_s: float
    curve: str = "qsin"


@dataclass
class ProjectedCue:
    cue_id: str
    beat_id: str
    clip_id: str
    local_start: float
    local_end: float
    tl_start: float
    tl_end: float
    fi: str
    en: str
    status: str = "verified"
    check: bool = False


@dataclass
class ProjectedOverlay:
    id: str
    type: str
    local_start: float
    local_end: float
    webm_filename: str
    label: str | None = None
    title: str | None = None
    subtitle: str | None = None
    day_number: int | None = None
    date: str | None = None
    stage_from: str | None = None
    stage_to: str | None = None


@dataclass
class ClippedMusicCue:
    id: str
    label: str
    file: str
    credit: str
    scope_start_s: float
    scope_end_s: float
    start_offset_s: float
    fade_in_s: float
    fade_out_s: float
    base_gain_db: float
    duck_gain_db: float
    ambience_duck_db: float
    outro_swell_db: float | None = None
    clipped_start: bool = False
    clipped_end: bool = False
    outro_in_scope: bool = False


@dataclass
class CompiledSegment:
    seg_id: str
    unit_id: str
    unit_kind: str
    title: str
    day_number: int | None = None
    tl_start: float = 0.0
    tl_end: float = 0.0
    n_frames: int = 0
    dur_s: float = 0.0
    n_samples: int = 0
    fade_in_v: bool = False
    fade_out_v: bool = False
    fade_in_dur_s: float = 0.45
    fade_out_dur_s: float = 0.45
    video_edl: list[VideoSlice] = field(default_factory=list)
    track_a: list[AudioSlice] = field(default_factory=list)
    track_b: list[AudioSlice] = field(default_factory=list)
    duck_windows: list[DuckWindow] = field(default_factory=list)
    crossfade_pairs: list[CrossfadePair] = field(default_factory=list)
    overlays: list[ProjectedOverlay] = field(default_factory=list)
    subtitles: list[ProjectedCue] = field(default_factory=list)
    beats_meta: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class CompiledPlan:
    schema_version: int = SCHEMA_VERSION
    project: str = "my_video_project"
    scope_kind: str = "full"
    scope_value: str | None = None
    scope_slug: str = "full"
    delivery: DeliverySpec = field(default_factory=DeliverySpec)
    total_n_frames: int = 0
    total_dur_s: float = 0.0
    total_samples: int = 0
    segments: list[CompiledSegment] = field(default_factory=list)
    music_cues: list[ClippedMusicCue] = field(default_factory=list)
    unit_starts: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Internal validation & JSON helpers
# ---------------------------------------------------------------------------


def _read_json(path: Path | str) -> tuple[Path, dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise ValueError(f"{p}: file does not exist")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{p}: invalid JSON ({exc})") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{p}: expected top-level JSON object")
    return p, raw


def _write_json(path: Path | str, payload: dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return p


def _check_schema_version(data: dict[str, Any], path: Path) -> int:
    if "schema_version" not in data:
        raise ValueError(f"{path}: missing required key 'schema_version'")
    sv = data["schema_version"]
    if isinstance(sv, bool) or not isinstance(sv, int) or sv != SCHEMA_VERSION:
        raise ValueError(
            f"{path}: unsupported 'schema_version' {sv!r} (expected {SCHEMA_VERSION})"
        )
    return sv


def _require_keys(
    data: dict[str, Any],
    keys: Iterable[str],
    path: Path,
    context: str = "",
    *,
    non_null: bool = False,
) -> None:
    where = f" in {context}" if context else ""
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected object{where}")
    for key in keys:
        if key not in data:
            raise ValueError(f"{path}: missing required key '{key}'{where}")
        if non_null and data[key] is None:
            raise ValueError(f"{path}: required key '{key}' must not be null{where}")


def _require_list(
    value: Any,
    field_name: str,
    path: Path,
    context: str = "",
) -> list[Any]:
    if not isinstance(value, list):
        where = f" in {context}" if context else ""
        raise ValueError(f"{path}: '{field_name}' must be a list{where}")
    return value


def _opt_str(data: dict[str, Any], key: str, default: str = "") -> str:
    val = data.get(key)
    return str(val) if val is not None else default


def _opt_str_or_none(data: dict[str, Any], key: str) -> str | None:
    val = data.get(key)
    return str(val) if val is not None else None


def _opt_float(data: dict[str, Any], key: str, default: float) -> float:
    val = data.get(key)
    return float(val) if val is not None else default


# ---------------------------------------------------------------------------
# Serialization / deserialization helpers
# ---------------------------------------------------------------------------


def _technical_from_dict(d: dict[str, Any], path: Path, cid: str) -> TechnicalClip:
    _require_keys(
        d,
        (
            "idx",
            "filename",
            "rel_path",
            "date",
            "tod",
            "cam",
            "width",
            "height",
            "fps",
            "color_transfer",
            "is_hlg",
            "src_dur",
            "has_speech_raw",
        ),
        path,
        f"clips[{cid!r}]",
    )
    return TechnicalClip(
        idx=int(d["idx"]),
        filename=str(d["filename"]),
        rel_path=str(d["rel_path"]),
        date=str(d["date"]),
        tod=str(d["tod"]),
        cam=str(d["cam"]),
        width=int(d["width"]),
        height=int(d["height"]),
        fps=str(d["fps"]),
        color_transfer=str(d["color_transfer"]),
        is_hlg=bool(d["is_hlg"]),
        src_dur=float(d["src_dur"]),
        has_speech_raw=bool(d["has_speech_raw"]),
    )


def _technical_to_dict(c: TechnicalClip) -> dict[str, Any]:
    return {
        "idx": c.idx,
        "filename": c.filename,
        "rel_path": c.rel_path,
        "date": c.date,
        "tod": c.tod,
        "cam": c.cam,
        "width": c.width,
        "height": c.height,
        "fps": c.fps,
        "color_transfer": c.color_transfer,
        "is_hlg": c.is_hlg,
        "src_dur": c.src_dur,
        "has_speech_raw": c.has_speech_raw,
    }


def _lens_issue_from_dict(d: dict[str, Any], path: Path, ctx: str) -> LensIssue:
    _require_keys(d, ("in", "out", "kind"), path, ctx, non_null=True)
    return LensIssue(
        in_s=float(d["in"]),
        out_s=float(d["out"]),
        kind=str(d["kind"]),
    )


def _lens_issue_to_dict(li: LensIssue) -> dict[str, Any]:
    return {"in": li.in_s, "out": li.out_s, "kind": li.kind}


def _best_window_from_dict(d: dict[str, Any], path: Path, ctx: str) -> BestWindow:
    _require_keys(d, ("in", "out", "kind"), path, ctx, non_null=True)
    return BestWindow(
        in_s=float(d["in"]),
        out_s=float(d["out"]),
        kind=str(d["kind"]),
        note=_opt_str(d, "note", ""),
    )


def _best_window_to_dict(bw: BestWindow) -> dict[str, Any]:
    return {"in": bw.in_s, "out": bw.out_s, "kind": bw.kind, "note": bw.note}


def _editorial_from_dict(d: dict[str, Any], path: Path, cid: str) -> EditorialClip:
    ctx = f"clips[{cid!r}]"
    _require_keys(d, ("day_num", "role", "rating"), path, ctx, non_null=True)
    issues_raw = _require_list(d.get("lens_issues", []), "lens_issues", path, ctx)
    issues = [
        _lens_issue_from_dict(item, path, f"{ctx}.lens_issues[{idx}]")
        for idx, item in enumerate(issues_raw)
    ]
    bw_val = d.get("best_windows")
    if bw_val is None:
        best_windows: list[BestWindow] = []
    else:
        bw_raw = _require_list(bw_val, "best_windows", path, ctx)
        best_windows = [
            _best_window_from_dict(item, path, f"{ctx}.best_windows[{idx}]")
            for idx, item in enumerate(bw_raw)
        ]
    return EditorialClip(
        day_num=int(d["day_num"]),
        segment_hint=_opt_str(d, "segment_hint", ""),
        role=str(d["role"]),
        rating=int(d["rating"]),
        crop=_opt_str_or_none(d, "crop"),
        focus_x=float(d["focus_x"]) if d.get("focus_x") is not None else None,
        recommended_speed=_opt_float(d, "recommended_speed", 1.0),
        landmark_hint=_opt_str_or_none(d, "landmark_hint"),
        lens_issues=issues,
        best_windows=best_windows,
        visual_summary=_opt_str(d, "visual_summary", ""),
        used_in_v1=bool(d.get("used_in_v1", False)),
    )


def _editorial_to_dict(c: EditorialClip) -> dict[str, Any]:
    out: dict[str, Any] = {
        "day_num": c.day_num,
        "segment_hint": c.segment_hint,
        "role": c.role,
        "rating": c.rating,
        "crop": c.crop,
        "recommended_speed": c.recommended_speed,
        "landmark_hint": c.landmark_hint,
        "lens_issues": [_lens_issue_to_dict(li) for li in c.lens_issues],
        "best_windows": [_best_window_to_dict(bw) for bw in c.best_windows],
        "visual_summary": c.visual_summary,
        "used_in_v1": c.used_in_v1,
    }
    if c.focus_x is not None:
        out["focus_x"] = c.focus_x
    return out


def _sub_cue_from_dict(d: dict[str, Any], path: Path, ctx: str) -> SourceSubtitleCue:
    _require_keys(
        d, ("cue_id", "src_in", "src_out", "fi", "en", "status"), path, ctx, non_null=True
    )
    return SourceSubtitleCue(
        cue_id=str(d["cue_id"]),
        src_in=float(d["src_in"]),
        src_out=float(d["src_out"]),
        fi=str(d["fi"]),
        en=str(d["en"]),
        status=str(d["status"]),
        check=bool(d.get("check", False)),
        whisper_raw=_opt_str(d, "whisper_raw", ""),
        lang=_opt_str(d, "lang", ""),
    )


def _sub_cue_to_dict(c: SourceSubtitleCue) -> dict[str, Any]:
    out: dict[str, Any] = {
        "cue_id": c.cue_id,
        "src_in": c.src_in,
        "src_out": c.src_out,
        "fi": c.fi,
        "en": c.en,
        "status": c.status,
        "check": c.check,
        "whisper_raw": c.whisper_raw,
    }
    if c.lang:  # Absent in libraries that never used it, so they stay byte-identical.
        out["lang"] = c.lang
    return out


def load_technical(path: Path | str | None = None) -> dict[str, TechnicalClip]:
    target, data = _read_json(path if path is not None else paths.TECHNICAL_JSON)
    _check_schema_version(data, target)
    _require_keys(data, ("clips",), target)
    clips_raw = data["clips"]
    if not isinstance(clips_raw, dict):
        raise ValueError(f"{target}: 'clips' must be an object")
    return {
        str(cid): _technical_from_dict(val, target, str(cid))
        for cid, val in clips_raw.items()
    }


def save_technical(
    clips: dict[str, TechnicalClip], path: Path | str | None = None
) -> Path:
    target = Path(path) if path is not None else paths.TECHNICAL_JSON
    payload = {
        "schema_version": SCHEMA_VERSION,
        "clips": {cid: _technical_to_dict(c) for cid, c in clips.items()},
    }
    return _write_json(target, payload)


def load_editorial(path: Path | str | None = None) -> dict[str, EditorialClip]:
    target, data = _read_json(path if path is not None else paths.EDITORIAL_JSON)
    _check_schema_version(data, target)
    _require_keys(data, ("clips",), target)
    clips_raw = data["clips"]
    if not isinstance(clips_raw, dict):
        raise ValueError(f"{target}: 'clips' must be an object")
    return {
        str(cid): _editorial_from_dict(val, target, str(cid))
        for cid, val in clips_raw.items()
    }


def save_editorial(
    clips: dict[str, EditorialClip], path: Path | str | None = None
) -> Path:
    target = Path(path) if path is not None else paths.EDITORIAL_JSON
    payload = {
        "schema_version": SCHEMA_VERSION,
        "clips": {cid: _editorial_to_dict(c) for cid, c in clips.items()},
    }
    return _write_json(target, payload)


def load_subtitles_source(
    path: Path | str | None = None,
) -> dict[str, list[SourceSubtitleCue]]:
    target, data = _read_json(
        path if path is not None else paths.SUBTITLES_SOURCE_JSON
    )
    _check_schema_version(data, target)
    _require_keys(data, ("clips",), target)
    clips_raw = data["clips"]
    if not isinstance(clips_raw, dict):
        raise ValueError(f"{target}: 'clips' must be an object")
    out: dict[str, list[SourceSubtitleCue]] = {}
    for cid, cues_raw in clips_raw.items():
        _require_list(cues_raw, f"clips[{cid!r}]", target)
        out[str(cid)] = [
            _sub_cue_from_dict(c, target, f"clips[{cid!r}][{idx}]")
            for idx, c in enumerate(cues_raw)
        ]
    return out


def save_subtitles_source(
    clips: dict[str, list[SourceSubtitleCue]],
    path: Path | str | None = None,
) -> Path:
    target = Path(path) if path is not None else paths.SUBTITLES_SOURCE_JSON
    payload = {
        "schema_version": SCHEMA_VERSION,
        "clips": {
            cid: [_sub_cue_to_dict(c) for c in cues] for cid, cues in clips.items()
        },
    }
    return _write_json(target, payload)


def _clip_section_from_dict(d: dict[str, Any], path: Path, ctx: str) -> ClipSection:
    _require_keys(d, ("in", "out"), path, ctx, non_null=True)
    return ClipSection(
        in_s=float(d["in"]), out_s=float(d["out"]), note=_opt_str(d, "note", "")
    )


def clip_section_to_dict(s: ClipSection) -> dict[str, Any]:
    return {"in": s.in_s, "out": s.out_s, "note": s.note}


def load_selects(path: Path | str | None = None) -> dict[str, list[ClipSection]]:
    """Load the user's marked sections; an absent file means that nothing is reviewed.

    A clip without an entry has not been reviewed. A clip with an empty list has been
    reviewed and has nothing to use.
    """
    target = Path(path) if path is not None else paths.SELECTS_JSON
    if not target.is_file():
        return {}
    target, data = _read_json(target)
    _check_schema_version(data, target)
    _require_keys(data, ("clips",), target)
    clips_raw = data["clips"]
    if not isinstance(clips_raw, dict):
        raise ValueError(f"{target}: 'clips' must be an object")
    return {
        str(cid): [
            _clip_section_from_dict(item, target, f"clips[{cid!r}][{idx}]")
            for idx, item in enumerate(_require_list(raw, f"clips[{cid!r}]", target))
        ]
        for cid, raw in clips_raw.items()
    }


def save_selects(
    clips: dict[str, list[ClipSection]], path: Path | str | None = None
) -> Path:
    target = Path(path) if path is not None else paths.SELECTS_JSON
    payload = {
        "schema_version": SCHEMA_VERSION,
        "clips": {
            cid: [clip_section_to_dict(s) for s in clips[cid]] for cid in sorted(clips)
        },
    }
    # Written on every mark, so an interrupted write must not damage the file.
    tmp = _write_json(target.with_suffix(".json.tmp"), payload)
    return tmp.replace(target)


def load_speech_scan(path: Path | str | None = None) -> dict[str, list[ScannedCue]]:
    """Load the scan ledger; an absent file means that no scan has been recorded."""
    target = Path(path) if path is not None else paths.SPEECH_SCAN_JSON
    if not target.is_file():
        return {}
    target, data = _read_json(target)
    _check_schema_version(data, target)
    _require_keys(data, ("clips",), target)
    clips_raw = data["clips"]
    if not isinstance(clips_raw, dict):
        raise ValueError(f"{target}: 'clips' must be an object")
    out: dict[str, list[ScannedCue]] = {}
    for cid, raw in clips_raw.items():
        items = _require_list(raw, f"clips[{cid!r}]", target)
        cues = []
        for idx, item in enumerate(items):
            _require_keys(item, ("src_in", "src_out"), target, f"clips[{cid!r}][{idx}]", non_null=True)
            cues.append(
                ScannedCue(
                    src_in=float(item["src_in"]),
                    src_out=float(item["src_out"]),
                    text=_opt_str(item, "text", ""),
                )
            )
        out[str(cid)] = cues
    return out


def save_speech_scan(
    clips: dict[str, list[ScannedCue]], path: Path | str | None = None
) -> Path:
    target = Path(path) if path is not None else paths.SPEECH_SCAN_JSON
    payload = {
        "schema_version": SCHEMA_VERSION,
        "clips": {
            cid: [
                {"src_in": c.src_in, "src_out": c.src_out, "text": c.text}
                for c in clips[cid]
            ]
            for cid in sorted(clips)
        },
    }
    return _write_json(target, payload)


def load_date_overrides(path: Path | str | None = None) -> dict[str, DateOverride]:
    """Load library/date_overrides.json, keyed by lower-cased `rel_path`.

    An absent file means no overrides. Ingest only reads this file, so it survives
    every re-ingest.
    """
    target = Path(path) if path is not None else paths.DATE_OVERRIDES_JSON
    if not target.is_file():
        return {}
    target, data = _read_json(target)
    _check_schema_version(data, target)
    _require_keys(data, ("clips",), target)
    clips_raw = data["clips"]
    if not isinstance(clips_raw, dict):
        raise ValueError(f"{target}: 'clips' must be an object")
    out: dict[str, DateOverride] = {}
    for rel, raw in clips_raw.items():
        ctx = f"clips[{rel!r}]"
        _require_keys(raw, ("date",), target, ctx, non_null=True)
        date = str(raw["date"])
        tod = _opt_str(raw, "tod", "")
        if not re.fullmatch(r"\d{8}", date) or not _valid_date(date):
            raise ValueError(f"{target}: {ctx}: 'date' must be a real date as YYYYMMDD, got {date!r}")
        if tod and not (re.fullmatch(r"\d{6}", tod) and _valid_tod(tod)):
            raise ValueError(f"{target}: {ctx}: 'tod' must be HHMMSS, got {tod!r}")
        out[_norm_rel(str(rel))] = DateOverride(date=date, tod=tod, how=_opt_str(raw, "how", "user"))
    return out


def save_date_overrides(
    overrides: dict[str, DateOverride], path: Path | str | None = None
) -> Path:
    target = Path(path) if path is not None else paths.DATE_OVERRIDES_JSON
    payload = {
        "schema_version": SCHEMA_VERSION,
        "clips": {
            rel: {k: v for k, v in (("date", o.date), ("tod", o.tod), ("how", o.how)) if v}
            for rel, o in sorted(overrides.items())
        },
    }
    return _write_json(target, payload)


def _norm_rel(rel: str) -> str:
    return rel.replace("\\", "/").lower()


def _valid_date(date: str) -> bool:
    try:
        datetime.strptime(date, "%Y%m%d")
    except ValueError:
        return False
    return True


def _valid_tod(tod: str) -> bool:
    return int(tod[:2]) <= 23 and int(tod[2:4]) <= 59 and int(tod[4:]) <= 59


def load_library(
    library_dir: Path | str | None = None,
) -> tuple[
    dict[str, TechnicalClip],
    dict[str, EditorialClip],
    dict[str, list[SourceSubtitleCue]],
]:
    base = Path(library_dir) if library_dir is not None else paths.LIBRARY_DIR
    return (
        load_technical(base / "technical.json"),
        load_editorial(base / "editorial.json"),
        load_subtitles_source(base / "subtitles_source.json"),
    )


# ---------------------------------------------------------------------------
# Unit timeline serialization
# ---------------------------------------------------------------------------


def _cutaway_from_dict(d: dict[str, Any], path: Path, ctx: str) -> Cutaway:
    _require_keys(d, ("at", "dur", "clip"), path, ctx, non_null=True)
    dur_val = d["dur"]
    dur: float | str = str(dur_val) if isinstance(dur_val, str) else float(dur_val)
    ambience_db = (
        None
        if ("ambience_db" in d and d["ambience_db"] is None)
        else _opt_float(d, "ambience_db", -16.0)
    )
    return Cutaway(
        at=float(d["at"]),
        dur=dur,
        clip=str(d["clip"]),
        in_s=_opt_float(d, "in", 0.0),
        speed=_opt_float(d, "speed", 1.0),
        ambience_db=ambience_db,
        audio_in=float(d["audio_in"]) if d.get("audio_in") is not None else None,
        crop=_opt_str_or_none(d, "crop"),
        focus_x=float(d["focus_x"]) if d.get("focus_x") is not None else None,
        stabilize=bool(d.get("stabilize", False)),
    )


def _cutaway_to_dict(c: Cutaway) -> dict[str, Any]:
    out: dict[str, Any] = {
        "at": c.at,
        "dur": c.dur,
        "clip": c.clip,
        "in": c.in_s,
        "speed": c.speed,
        "ambience_db": c.ambience_db,
    }
    if c.audio_in is not None:
        out["audio_in"] = c.audio_in
    if c.crop is not None:
        out["crop"] = c.crop
    if c.focus_x is not None:
        out["focus_x"] = c.focus_x
    if c.stabilize:
        out["stabilize"] = True
    return out


def _beat_from_dict(d: dict[str, Any], path: Path, ctx: str) -> Beat:
    _require_keys(d, ("id", "type"), path, ctx, non_null=True)
    btype = str(d["type"])
    if btype in ("a_roll", "b_roll"):
        _require_keys(d, ("clip", "in", "out"), path, ctx, non_null=True)
    elif btype == "still":
        _require_keys(d, ("source", "duration"), path, ctx, non_null=True)
    elif btype == "outro_card":
        _require_keys(d, ("duration",), path, ctx, non_null=True)

    cutaways_raw = _require_list(d.get("cutaways", []), "cutaways", path, ctx)
    cutaways = [
        _cutaway_from_dict(item, path, f"{ctx}.cutaways[{idx}]")
        for idx, item in enumerate(cutaways_raw)
    ]
    audio_gain_db = (
        None
        if ("audio_gain_db" in d and d["audio_gain_db"] is None)
        else _opt_float(d, "audio_gain_db", 0.0)
    )
    lines_raw = _require_list(d.get("lines", []), "lines", path, ctx)
    sub_ids_raw = d.get("subtitle_ids")
    if sub_ids_raw is not None:
        _require_list(sub_ids_raw, "subtitle_ids", path, ctx)

    return Beat(
        id=str(d["id"]),
        type=btype,
        clip=_opt_str_or_none(d, "clip"),
        in_s=float(d["in"]) if d.get("in") is not None else None,
        out_s=float(d["out"]) if d.get("out") is not None else None,
        speed=_opt_float(d, "speed", 1.0),
        audio_in=float(d["audio_in"]) if d.get("audio_in") is not None else None,
        audio_gain_db=audio_gain_db,
        j_cut_s=_opt_float(d, "j_cut_s", 0.0),
        l_cut_s=_opt_float(d, "l_cut_s", 0.0),
        cutaways=cutaways,
        crop=_opt_str_or_none(d, "crop"),
        focus_x=float(d["focus_x"]) if d.get("focus_x") is not None else None,
        stabilize=bool(d.get("stabilize", False)),
        suppress_subtitles=bool(d.get("suppress_subtitles", False)),
        subtitle_ids=[str(x) for x in sub_ids_raw] if sub_ids_raw is not None else None,
        allow_speech_overlap=bool(d.get("allow_speech_overlap", False)),
        source=_opt_str_or_none(d, "source"),
        photo=_opt_str_or_none(d, "photo"),
        duration=float(d["duration"]) if d.get("duration") is not None else None,
        title=_opt_str_or_none(d, "title"),
        lines=[str(x) for x in lines_raw],
        note=_opt_str(d, "note", ""),
    )


def _beat_to_dict(b: Beat) -> dict[str, Any]:
    out: dict[str, Any] = {"id": b.id, "type": b.type}
    if b.focus_x is not None:
        out["focus_x"] = b.focus_x
    if b.type in ("a_roll", "b_roll"):
        out["clip"] = b.clip
        out["in"] = b.in_s
        out["out"] = b.out_s
        out["speed"] = b.speed
        if b.audio_in is not None:
            out["audio_in"] = b.audio_in
        out["audio_gain_db"] = b.audio_gain_db
        out["j_cut_s"] = b.j_cut_s
        out["l_cut_s"] = b.l_cut_s
        out["crop"] = b.crop
        if b.type == "a_roll" or b.cutaways:
            out["cutaways"] = [_cutaway_to_dict(c) for c in b.cutaways]
        if b.suppress_subtitles:
            out["suppress_subtitles"] = True
        if b.subtitle_ids is not None:
            out["subtitle_ids"] = list(b.subtitle_ids)
        if b.allow_speech_overlap:
            out["allow_speech_overlap"] = True
        if b.stabilize:
            out["stabilize"] = True
    elif b.type == "still":
        out["source"] = b.source
        out["duration"] = b.duration
    elif b.type == "outro_card":
        out["duration"] = b.duration
        if b.title is not None:
            out["title"] = b.title
        if b.photo is not None:
            out["photo"] = b.photo
        out["lines"] = list(b.lines)
    else:
        for attr, json_key in (
            ("clip", "clip"),
            ("in_s", "in"),
            ("out_s", "out"),
            ("source", "source"),
            ("photo", "photo"),
            ("duration", "duration"),
            ("title", "title"),
        ):
            val = getattr(b, attr)
            if val is not None:
                out[json_key] = val
        if b.cutaways:
            out["cutaways"] = [_cutaway_to_dict(c) for c in b.cutaways]
        if b.lines:
            out["lines"] = list(b.lines)
    if b.stabilize and "stabilize" not in out:
        out["stabilize"] = True
    if b.note:
        out["note"] = b.note
    return out


def _overlay_from_dict(d: dict[str, Any], path: Path, ctx: str) -> OverlaySpec:
    _require_keys(d, ("id", "type", "beat"), path, ctx, non_null=True)
    return OverlaySpec(
        id=str(d["id"]),
        type=str(d["type"]),
        beat=str(d["beat"]),
        offset_s=_opt_float(d, "offset_s", 0.0),
        duration=_opt_float(d, "duration", 4.0),
        label=_opt_str_or_none(d, "label"),
        title=_opt_str_or_none(d, "title"),
        subtitle=_opt_str_or_none(d, "subtitle"),
    )


def _overlay_to_dict(o: OverlaySpec) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": o.id,
        "type": o.type,
        "beat": o.beat,
        "offset_s": o.offset_s,
        "duration": o.duration,
    }
    if o.label is not None:
        out["label"] = o.label
    if o.title is not None:
        out["title"] = o.title
    if o.subtitle is not None:
        out["subtitle"] = o.subtitle
    return out


def _day_card_from_dict(d: dict[str, Any], path: Path, ctx: str) -> DayCardSpec:
    _require_keys(d, ("segment", "beat"), path, ctx, non_null=True)
    return DayCardSpec(
        segment=str(d["segment"]),
        beat=str(d["beat"]),
        offset_s=_opt_float(d, "offset_s", 0.8),
        duration=_opt_float(d, "duration", 5.0),
    )


def _day_card_to_dict(dc: DayCardSpec) -> dict[str, Any]:
    return {
        "segment": dc.segment,
        "beat": dc.beat,
        "offset_s": dc.offset_s,
        "duration": dc.duration,
    }


def _segment_from_dict(d: dict[str, Any], path: Path, ctx: str) -> Segment:
    _require_keys(d, ("id", "title", "beats"), path, ctx, non_null=True)
    overlays_raw = _require_list(d.get("overlays", []), "overlays", path, ctx)
    beats_raw = _require_list(d["beats"], "beats", path, ctx)
    return Segment(
        id=str(d["id"]),
        title=str(d["title"]),
        fade_in_v=bool(d.get("fade_in_v", False)),
        fade_out_v=bool(d.get("fade_out_v", False)),
        fade_in_dur_s=_opt_float(d, "fade_in_dur_s", 0.45),
        fade_out_dur_s=_opt_float(d, "fade_out_dur_s", 0.45),
        overlays=[
            _overlay_from_dict(o, path, f"{ctx}.overlays[{idx}]")
            for idx, o in enumerate(overlays_raw)
        ],
        beats=[
            _beat_from_dict(b, path, f"{ctx}.beats[{idx}]")
            for idx, b in enumerate(beats_raw)
        ],
    )


def _segment_to_dict(s: Segment) -> dict[str, Any]:
    return {
        "id": s.id,
        "title": s.title,
        "fade_in_v": s.fade_in_v,
        "fade_out_v": s.fade_out_v,
        "fade_in_dur_s": s.fade_in_dur_s,
        "fade_out_dur_s": s.fade_out_dur_s,
        "overlays": [_overlay_to_dict(o) for o in s.overlays],
        "beats": [_beat_to_dict(b) for b in s.beats],
    }


def load_unit(path: Path | str) -> UnitTimeline:
    target, data = _read_json(path)
    sv = (
        _check_schema_version(data, target)
        if "schema_version" in data
        else SCHEMA_VERSION
    )
    _require_keys(data, ("unit_id", "kind", "segments"), target, non_null=True)
    segs_raw = _require_list(data["segments"], "segments", target)
    day_card = (
        _day_card_from_dict(data["day_card"], target, "day_card")
        if data.get("day_card") is not None
        else None
    )
    return UnitTimeline(
        schema_version=sv,
        unit_id=str(data["unit_id"]),
        kind=str(data["kind"]),
        day_number=int(data["day_number"]) if data.get("day_number") is not None else None,
        date=_opt_str_or_none(data, "date"),
        stage_from=_opt_str_or_none(data, "stage_from"),
        stage_to=_opt_str_or_none(data, "stage_to"),
        day_card=day_card,
        segments=[
            _segment_from_dict(s, target, f"segments[{idx}]")
            for idx, s in enumerate(segs_raw)
        ],
    )


def save_unit(unit: UnitTimeline, path: Path | str) -> Path:
    payload: dict[str, Any] = {
        "schema_version": unit.schema_version,
        "unit_id": unit.unit_id,
        "kind": unit.kind,
    }
    if unit.day_number is not None:
        payload["day_number"] = unit.day_number
    if unit.date is not None:
        payload["date"] = unit.date
    if unit.stage_from is not None:
        payload["stage_from"] = unit.stage_from
    if unit.stage_to is not None:
        payload["stage_to"] = unit.stage_to
    if unit.day_card is not None:
        payload["day_card"] = _day_card_to_dict(unit.day_card)
    payload["segments"] = [_segment_to_dict(s) for s in unit.segments]
    return _write_json(path, payload)


# ---------------------------------------------------------------------------
# Film manifest serialization (film.json)
# ---------------------------------------------------------------------------


def _anchor_from_dict(d: dict[str, Any], path: Path, ctx: str) -> MusicAnchor:
    _require_keys(d, ("segment", "beat"), path, ctx, non_null=True)
    return MusicAnchor(
        segment=str(d["segment"]),
        beat=str(d["beat"]),
        edge=_opt_str(d, "edge", "start"),
        offset_s=_opt_float(d, "offset_s", 0.0),
    )


def _anchor_to_dict(a: MusicAnchor) -> dict[str, Any]:
    return {
        "segment": a.segment,
        "beat": a.beat,
        "edge": a.edge,
        "offset_s": a.offset_s,
    }


def _music_cue_from_dict(d: dict[str, Any], path: Path, ctx: str) -> MusicCue:
    _require_keys(
        d,
        ("id", "label", "file", "credit", "start_anchor", "end_anchor"),
        path,
        ctx,
        non_null=True,
    )
    return MusicCue(
        id=str(d["id"]),
        label=str(d["label"]),
        file=str(d["file"]),
        credit=str(d["credit"]),
        start_anchor=_anchor_from_dict(d["start_anchor"], path, f"{ctx}.start_anchor"),
        end_anchor=_anchor_from_dict(d["end_anchor"], path, f"{ctx}.end_anchor"),
        start_offset_s=_opt_float(d, "start_offset_s", 0.0),
        fade_in_s=_opt_float(d, "fade_in_s", 2.5),
        fade_out_s=_opt_float(d, "fade_out_s", 3.5),
        base_gain_db=_opt_float(d, "base_gain_db", -5.5),
        duck_gain_db=_opt_float(d, "duck_gain_db", -15.5),
        ambience_duck_db=_opt_float(d, "ambience_duck_db", -5.5),
        outro_swell_db=(
            float(d["outro_swell_db"]) if d.get("outro_swell_db") is not None else None
        ),
    )


def _music_cue_to_dict(c: MusicCue) -> dict[str, Any]:
    return {
        "id": c.id,
        "label": c.label,
        "file": c.file,
        "credit": c.credit,
        "start_anchor": _anchor_to_dict(c.start_anchor),
        "end_anchor": _anchor_to_dict(c.end_anchor),
        "start_offset_s": c.start_offset_s,
        "fade_in_s": c.fade_in_s,
        "fade_out_s": c.fade_out_s,
        "base_gain_db": c.base_gain_db,
        "duck_gain_db": c.duck_gain_db,
        "ambience_duck_db": c.ambience_duck_db,
        "outro_swell_db": c.outro_swell_db,
    }


def _delivery_from_dict(d: dict[str, Any], path: Path, ctx: str) -> DeliverySpec:
    _require_keys(d, ("width", "height", "fps", "target_lufs", "max_tp_db"), path, ctx)
    try:
        paths.parse_fps(d["fps"])
    except ValueError as exc:
        raise ValueError(f"{path}: {ctx}.fps: {exc}") from None
    return DeliverySpec(
        width=int(d["width"]),
        height=int(d["height"]),
        fps=str(d["fps"]),
        target_lufs=float(d["target_lufs"]),
        max_tp_db=float(d["max_tp_db"]),
    )


def _delivery_to_dict(d: DeliverySpec) -> dict[str, Any]:
    return {
        "width": d.width,
        "height": d.height,
        "fps": d.fps,
        "target_lufs": d.target_lufs,
        "max_tp_db": d.max_tp_db,
    }


def load_film(path: Path | str | None = None) -> FilmManifest:
    target, data = _read_json(path if path is not None else paths.FILM_JSON)
    return FilmManifest.from_dict(data, target)


def save_film(film: FilmManifest, path: Path | str | None = None) -> Path:
    target = Path(path) if path is not None else paths.FILM_JSON
    return _write_json(target, film.to_dict())


def load_all_units(
    film: FilmManifest | None = None,
    base_dir: Path | str | None = None,
) -> list[UnitTimeline]:
    root = Path(base_dir) if base_dir is not None else paths.PROJECT_DIR
    manifest = film if film is not None else load_film(root / "film.json")
    return [load_unit(root / rel_unit) for rel_unit in manifest.units]


# ---------------------------------------------------------------------------
# CompiledPlan serialization
# ---------------------------------------------------------------------------


def _video_slice_from_dict(d: dict[str, Any], path: Path, ctx: str) -> VideoSlice:
    _require_keys(
        d, ("slice_id", "beat_id", "kind", "n_frames", "dur_s"), path, ctx, non_null=True
    )
    lines_raw = _require_list(d.get("lines", []), "lines", path, ctx)
    return VideoSlice(
        slice_id=str(d["slice_id"]),
        beat_id=str(d["beat_id"]),
        kind=str(d["kind"]),
        clip_id=_opt_str_or_none(d, "clip_id"),
        rel_path=_opt_str(d, "rel_path", ""),
        src_in=_opt_float(d, "src_in", 0.0),
        src_out=_opt_float(d, "src_out", 0.0),
        speed=_opt_float(d, "speed", 1.0),
        n_frames=int(d["n_frames"]),
        dur_s=float(d["dur_s"]),
        tl_local_start=_opt_float(d, "tl_local_start", 0.0),
        tl_local_end=_opt_float(d, "tl_local_end", 0.0),
        width=int(d["width"]) if d.get("width") is not None else 0,
        height=int(d["height"]) if d.get("height") is not None else 0,
        is_hlg=bool(d.get("is_hlg", False)),
        crop=_opt_str_or_none(d, "crop"),
        focus_x=_opt_float(d, "focus_x", 0.5),
        stabilize=bool(d.get("stabilize", False)),
        title=_opt_str_or_none(d, "title"),
        lines=[str(x) for x in lines_raw],
        note=_opt_str(d, "note", ""),
    )


def _video_slice_to_dict(s: VideoSlice) -> dict[str, Any]:
    return {
        "slice_id": s.slice_id,
        "beat_id": s.beat_id,
        "kind": s.kind,
        "clip_id": s.clip_id,
        "rel_path": s.rel_path,
        "src_in": s.src_in,
        "src_out": s.src_out,
        "speed": s.speed,
        "n_frames": s.n_frames,
        "dur_s": s.dur_s,
        "tl_local_start": s.tl_local_start,
        "tl_local_end": s.tl_local_end,
        "width": s.width,
        "height": s.height,
        "is_hlg": s.is_hlg,
        "crop": s.crop,
        "focus_x": s.focus_x,
        "stabilize": s.stabilize,
        "title": s.title,
        "lines": list(s.lines),
        "note": s.note,
    }


def _audio_slice_from_dict(d: dict[str, Any], path: Path, ctx: str) -> AudioSlice:
    _require_keys(
        d,
        (
            "audio_id",
            "beat_id",
            "track",
            "kind",
            "clip_id",
            "rel_path",
            "src_in",
            "src_out",
            "tl_local_start",
            "tl_local_end",
            "start_sample",
            "n_samples",
        ),
        path,
        ctx,
    )
    return AudioSlice(
        audio_id=str(d["audio_id"]),
        beat_id=str(d["beat_id"]),
        track=str(d["track"]),
        kind=str(d["kind"]),
        clip_id=str(d["clip_id"]),
        rel_path=str(d["rel_path"]),
        src_in=float(d["src_in"]),
        src_out=float(d["src_out"]),
        tl_local_start=float(d["tl_local_start"]),
        tl_local_end=float(d["tl_local_end"]),
        start_sample=int(d["start_sample"]),
        n_samples=int(d["n_samples"]),
        gain_db=float(d.get("gain_db", 0.0)),
        is_slowmo_1x=bool(d.get("is_slowmo_1x", False)),
    )


def _audio_slice_to_dict(s: AudioSlice) -> dict[str, Any]:
    return {
        "audio_id": s.audio_id,
        "beat_id": s.beat_id,
        "track": s.track,
        "kind": s.kind,
        "clip_id": s.clip_id,
        "rel_path": s.rel_path,
        "src_in": s.src_in,
        "src_out": s.src_out,
        "tl_local_start": s.tl_local_start,
        "tl_local_end": s.tl_local_end,
        "start_sample": s.start_sample,
        "n_samples": s.n_samples,
        "gain_db": s.gain_db,
        "is_slowmo_1x": s.is_slowmo_1x,
    }


def _duck_window_from_dict(d: dict[str, Any], path: Path, ctx: str) -> DuckWindow:
    _require_keys(d, ("audio_id", "start_s", "end_s"), path, ctx, non_null=True)
    return DuckWindow(
        audio_id=str(d["audio_id"]),
        start_s=float(d["start_s"]),
        end_s=float(d["end_s"]),
        duck_db=_opt_float(d, "duck_db", -10.0),
        ramp_s=_opt_float(d, "ramp_s", 0.35),
    )


def _duck_window_to_dict(w: DuckWindow) -> dict[str, Any]:
    return {
        "audio_id": w.audio_id,
        "start_s": w.start_s,
        "end_s": w.end_s,
        "duck_db": w.duck_db,
        "ramp_s": w.ramp_s,
    }


def _crossfade_pair_from_dict(d: dict[str, Any], path: Path, ctx: str) -> CrossfadePair:
    _require_keys(
        d,
        ("outgoing_audio_id", "incoming_audio_id", "start_s", "end_s"),
        path,
        ctx,
        non_null=True,
    )
    return CrossfadePair(
        outgoing_audio_id=str(d["outgoing_audio_id"]),
        incoming_audio_id=str(d["incoming_audio_id"]),
        start_s=float(d["start_s"]),
        end_s=float(d["end_s"]),
        curve=_opt_str(d, "curve", "qsin"),
    )


def _crossfade_pair_to_dict(p: CrossfadePair) -> dict[str, Any]:
    return {
        "outgoing_audio_id": p.outgoing_audio_id,
        "incoming_audio_id": p.incoming_audio_id,
        "start_s": p.start_s,
        "end_s": p.end_s,
        "curve": p.curve,
    }


def _projected_cue_from_dict(d: dict[str, Any], path: Path, ctx: str) -> ProjectedCue:
    _require_keys(
        d,
        ("cue_id", "beat_id", "clip_id", "local_start", "local_end", "tl_start", "tl_end", "fi", "en"),
        path,
        ctx,
        non_null=True,
    )
    return ProjectedCue(
        cue_id=str(d["cue_id"]),
        beat_id=str(d["beat_id"]),
        clip_id=str(d["clip_id"]),
        local_start=float(d["local_start"]),
        local_end=float(d["local_end"]),
        tl_start=float(d["tl_start"]),
        tl_end=float(d["tl_end"]),
        fi=str(d["fi"]),
        en=str(d["en"]),
        status=_opt_str(d, "status", "verified"),
        check=bool(d.get("check", False)),
    )


def _projected_cue_to_dict(c: ProjectedCue) -> dict[str, Any]:
    return {
        "cue_id": c.cue_id,
        "beat_id": c.beat_id,
        "clip_id": c.clip_id,
        "local_start": c.local_start,
        "local_end": c.local_end,
        "tl_start": c.tl_start,
        "tl_end": c.tl_end,
        "fi": c.fi,
        "en": c.en,
        "status": c.status,
        "check": c.check,
    }


def _projected_overlay_from_dict(
    d: dict[str, Any], path: Path, ctx: str
) -> ProjectedOverlay:
    _require_keys(
        d,
        ("id", "type", "local_start", "local_end", "webm_filename"),
        path,
        ctx,
        non_null=True,
    )
    return ProjectedOverlay(
        id=str(d["id"]),
        type=str(d["type"]),
        local_start=float(d["local_start"]),
        local_end=float(d["local_end"]),
        webm_filename=str(d["webm_filename"]),
        label=_opt_str_or_none(d, "label"),
        title=_opt_str_or_none(d, "title"),
        subtitle=_opt_str_or_none(d, "subtitle"),
        day_number=int(d["day_number"]) if d.get("day_number") is not None else None,
        date=_opt_str_or_none(d, "date"),
        stage_from=_opt_str_or_none(d, "stage_from"),
        stage_to=_opt_str_or_none(d, "stage_to"),
    )


def _projected_overlay_to_dict(o: ProjectedOverlay) -> dict[str, Any]:
    return {
        "id": o.id,
        "type": o.type,
        "local_start": o.local_start,
        "local_end": o.local_end,
        "webm_filename": o.webm_filename,
        "label": o.label,
        "title": o.title,
        "subtitle": o.subtitle,
        "day_number": o.day_number,
        "date": o.date,
        "stage_from": o.stage_from,
        "stage_to": o.stage_to,
    }


def _clipped_music_from_dict(
    d: dict[str, Any], path: Path, ctx: str
) -> ClippedMusicCue:
    _require_keys(
        d,
        (
            "id",
            "label",
            "file",
            "credit",
            "scope_start_s",
            "scope_end_s",
            "start_offset_s",
            "fade_in_s",
            "fade_out_s",
            "base_gain_db",
            "duck_gain_db",
            "ambience_duck_db",
        ),
        path,
        ctx,
    )
    return ClippedMusicCue(
        id=str(d["id"]),
        label=str(d["label"]),
        file=str(d["file"]),
        credit=str(d["credit"]),
        scope_start_s=float(d["scope_start_s"]),
        scope_end_s=float(d["scope_end_s"]),
        start_offset_s=float(d["start_offset_s"]),
        fade_in_s=float(d["fade_in_s"]),
        fade_out_s=float(d["fade_out_s"]),
        base_gain_db=float(d["base_gain_db"]),
        duck_gain_db=float(d["duck_gain_db"]),
        ambience_duck_db=float(d["ambience_duck_db"]),
        outro_swell_db=(
            float(d["outro_swell_db"]) if d.get("outro_swell_db") is not None else None
        ),
        clipped_start=bool(d.get("clipped_start", False)),
        clipped_end=bool(d.get("clipped_end", False)),
        outro_in_scope=bool(d.get("outro_in_scope", False)),
    )


def _clipped_music_to_dict(c: ClippedMusicCue) -> dict[str, Any]:
    return {
        "id": c.id,
        "label": c.label,
        "file": c.file,
        "credit": c.credit,
        "scope_start_s": c.scope_start_s,
        "scope_end_s": c.scope_end_s,
        "start_offset_s": c.start_offset_s,
        "fade_in_s": c.fade_in_s,
        "fade_out_s": c.fade_out_s,
        "base_gain_db": c.base_gain_db,
        "duck_gain_db": c.duck_gain_db,
        "ambience_duck_db": c.ambience_duck_db,
        "outro_swell_db": c.outro_swell_db,
        "clipped_start": c.clipped_start,
        "clipped_end": c.clipped_end,
        "outro_in_scope": c.outro_in_scope,
    }


def _compiled_segment_from_dict(
    d: dict[str, Any], path: Path, ctx: str
) -> CompiledSegment:
    _require_keys(
        d,
        (
            "seg_id",
            "unit_id",
            "unit_kind",
            "title",
            "n_frames",
            "dur_s",
            "n_samples",
            "video_edl",
            "track_a",
            "track_b",
        ),
        path,
        ctx,
        non_null=True,
    )
    video_edl_raw = _require_list(d["video_edl"], "video_edl", path, ctx)
    track_a_raw = _require_list(d["track_a"], "track_a", path, ctx)
    track_b_raw = _require_list(d["track_b"], "track_b", path, ctx)
    duck_raw = _require_list(d.get("duck_windows", []), "duck_windows", path, ctx)
    xfade_raw = _require_list(d.get("crossfade_pairs", []), "crossfade_pairs", path, ctx)
    overlays_raw = _require_list(d.get("overlays", []), "overlays", path, ctx)
    subs_raw = _require_list(d.get("subtitles", []), "subtitles", path, ctx)
    beats_meta_raw = _require_list(d.get("beats_meta", []), "beats_meta", path, ctx)
    return CompiledSegment(
        seg_id=str(d["seg_id"]),
        unit_id=str(d["unit_id"]),
        unit_kind=str(d["unit_kind"]),
        title=str(d["title"]),
        day_number=int(d["day_number"]) if d.get("day_number") is not None else None,
        tl_start=_opt_float(d, "tl_start", 0.0),
        tl_end=_opt_float(d, "tl_end", 0.0),
        n_frames=int(d["n_frames"]),
        dur_s=float(d["dur_s"]),
        n_samples=int(d["n_samples"]),
        fade_in_v=bool(d.get("fade_in_v", False)),
        fade_out_v=bool(d.get("fade_out_v", False)),
        fade_in_dur_s=_opt_float(d, "fade_in_dur_s", 0.45),
        fade_out_dur_s=_opt_float(d, "fade_out_dur_s", 0.45),
        video_edl=[
            _video_slice_from_dict(x, path, f"{ctx}.video_edl[{i}]")
            for i, x in enumerate(video_edl_raw)
        ],
        track_a=[
            _audio_slice_from_dict(x, path, f"{ctx}.track_a[{i}]")
            for i, x in enumerate(track_a_raw)
        ],
        track_b=[
            _audio_slice_from_dict(x, path, f"{ctx}.track_b[{i}]")
            for i, x in enumerate(track_b_raw)
        ],
        duck_windows=[
            _duck_window_from_dict(x, path, f"{ctx}.duck_windows[{i}]")
            for i, x in enumerate(duck_raw)
        ],
        crossfade_pairs=[
            _crossfade_pair_from_dict(x, path, f"{ctx}.crossfade_pairs[{i}]")
            for i, x in enumerate(xfade_raw)
        ],
        overlays=[
            _projected_overlay_from_dict(x, path, f"{ctx}.overlays[{i}]")
            for i, x in enumerate(overlays_raw)
        ],
        subtitles=[
            _projected_cue_from_dict(x, path, f"{ctx}.subtitles[{i}]")
            for i, x in enumerate(subs_raw)
        ],
        beats_meta=list(beats_meta_raw),
    )


def _compiled_segment_to_dict(seg: CompiledSegment) -> dict[str, Any]:
    return {
        "seg_id": seg.seg_id,
        "unit_id": seg.unit_id,
        "unit_kind": seg.unit_kind,
        "title": seg.title,
        "day_number": seg.day_number,
        "tl_start": seg.tl_start,
        "tl_end": seg.tl_end,
        "n_frames": seg.n_frames,
        "dur_s": seg.dur_s,
        "n_samples": seg.n_samples,
        "fade_in_v": seg.fade_in_v,
        "fade_out_v": seg.fade_out_v,
        "fade_in_dur_s": seg.fade_in_dur_s,
        "fade_out_dur_s": seg.fade_out_dur_s,
        "video_edl": [_video_slice_to_dict(x) for x in seg.video_edl],
        "track_a": [_audio_slice_to_dict(x) for x in seg.track_a],
        "track_b": [_audio_slice_to_dict(x) for x in seg.track_b],
        "duck_windows": [_duck_window_to_dict(x) for x in seg.duck_windows],
        "crossfade_pairs": [_crossfade_pair_to_dict(x) for x in seg.crossfade_pairs],
        "overlays": [_projected_overlay_to_dict(x) for x in seg.overlays],
        "subtitles": [_projected_cue_to_dict(x) for x in seg.subtitles],
        "beats_meta": list(seg.beats_meta),
    }


def save_compiled_plan(plan: CompiledPlan, path: Path | str) -> Path:
    payload = {
        "schema_version": plan.schema_version,
        "project": plan.project,
        "scope_kind": plan.scope_kind,
        "scope_value": plan.scope_value,
        "scope_slug": plan.scope_slug,
        "delivery": _delivery_to_dict(plan.delivery),
        "total_n_frames": plan.total_n_frames,
        "total_dur_s": plan.total_dur_s,
        "total_samples": plan.total_samples,
        "segments": [_compiled_segment_to_dict(s) for s in plan.segments],
        "music_cues": [_clipped_music_to_dict(c) for c in plan.music_cues],
        "unit_starts": list(plan.unit_starts),
    }
    return _write_json(path, payload)


def load_compiled_plan(path: Path | str) -> CompiledPlan:
    target, data = _read_json(path)
    sv = _check_schema_version(data, target)
    _require_keys(
        data,
        (
            "project",
            "scope_kind",
            "delivery",
            "total_n_frames",
            "total_dur_s",
            "total_samples",
            "segments",
            "music_cues",
        ),
        target,
        non_null=True,
    )
    segs_raw = _require_list(data["segments"], "segments", target)
    cues_raw = _require_list(data["music_cues"], "music_cues", target)
    unit_starts_raw = _require_list(data.get("unit_starts", []), "unit_starts", target)
    return CompiledPlan(
        schema_version=sv,
        project=str(data["project"]),
        scope_kind=str(data["scope_kind"]),
        scope_value=_opt_str_or_none(data, "scope_value"),
        scope_slug=_opt_str(data, "scope_slug", "full"),
        delivery=_delivery_from_dict(data["delivery"], target, "delivery"),
        total_n_frames=int(data["total_n_frames"]),
        total_dur_s=float(data["total_dur_s"]),
        total_samples=int(data["total_samples"]),
        segments=[
            _compiled_segment_from_dict(s, target, f"segments[{i}]")
            for i, s in enumerate(segs_raw)
        ],
        music_cues=[
            _clipped_music_from_dict(c, target, f"music_cues[{i}]")
            for i, c in enumerate(cues_raw)
        ],
        unit_starts=list(unit_starts_raw),
    )
