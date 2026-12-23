"""Source-anchored subtitle projection, ASS/SRT rendering, and review generation."""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any

from . import paths
from .models import (
    CompiledPlan,
    CompiledSegment,
    ProjectedCue,
    SourceSubtitleCue,
    english_text,
)

MIN_CUE_DUR_S = 0.25
MIN_GAP_S = 0.04
WRAP_WIDTH = 44
# A vertical picture is narrower and its text larger: more, shorter lines.
VERTICAL_WRAP_WIDTH = 24
MAX_FADE_MS = 80
FADE_RATIO = 0.25

ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: FiCap,Inter,54,&H00FFFFFF,&H00FFFFFF,&H000D1117,&H90000000,-1,0,0,0,100,100,0,0,1,3.5,1.5,2,140,140,46,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"""

# The bottom margin keeps text above the caption and buttons that the apps draw there.
VERTICAL_ASS_HEADER = (
    ASS_HEADER.replace("PlayResX: 1920", "PlayResX: 1080")
    .replace("PlayResY: 1080", "PlayResY: 1920")
    .replace("Inter,54,", "Inter,72,")
    .replace(",2,140,140,46,1", ",2,120,120,680,1")
)


def fmt_srt(sec: float) -> str:
    """Format seconds as HH:MM:SS,mmm for SRT subtitles."""
    ms = int(round(max(0.0, sec) * 1000))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def fmt_ass(sec: float) -> str:
    """Format seconds as H:MM:SS.cc for ASS subtitles."""
    cs = int(round(max(0.0, sec) * 100))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def fmt_mmss(sec: float) -> str:
    """Format seconds as MM:SS for review tables."""
    total_s = int(max(0.0, sec))
    m, s = divmod(total_s, 60)
    return f"{m:02d}:{s:02d}"


def wrap_lines(text: str, width: int = WRAP_WIDTH, *, two_lines: bool = True) -> str:
    """Wrap text at the given character width, by default into at most 2 balanced lines."""
    clean = text.strip()
    if not clean:
        return ""
    lines = textwrap.wrap(clean, width=width)
    if two_lines and len(lines) > 2:
        words = clean.split()
        best_i = len(words) // 2
        best_diff = 9999
        for i in range(1, len(words)):
            l1 = " ".join(words[:i])
            l2 = " ".join(words[i:])
            diff = abs(len(l1) - len(l2))
            if diff < best_diff:
                best_diff = diff
                best_i = i
        lines = [" ".join(words[:best_i]), " ".join(words[best_i:])]
    return "\n".join(lines)


def _coerce_source_cue(raw: SourceSubtitleCue | dict[str, Any]) -> SourceSubtitleCue:
    if isinstance(raw, SourceSubtitleCue):
        return raw
    return SourceSubtitleCue(
        cue_id=str(raw["cue_id"]),
        src_in=float(raw["src_in"]),
        src_out=float(raw["src_out"]),
        fi=str(raw.get("fi", "")),
        en=str(raw.get("en", "")),
        status=str(raw.get("status", "draft_small")),
        check=bool(raw.get("check", False)),
        whisper_raw=str(raw.get("whisper_raw", "") or ""),
        lang=str(raw.get("lang", "") or ""),
    )


def _extract_clips_map(sub_library: dict[str, Any]) -> dict[str, list[SourceSubtitleCue]]:
    """Accept either {clip_id: [cues]} or full subtitles_source.json {'clips': {...}}."""
    raw_clips = (
        sub_library["clips"]
        if isinstance(sub_library.get("clips"), dict)
        and ("schema_version" in sub_library or "clips" in sub_library)
        else sub_library
    )
    return {
        str(clip_id): [_coerce_source_cue(item) for item in cues]
        for clip_id, cues in raw_clips.items()
        if isinstance(cues, list)
    }


def _enforce_monotonic_gaps(
    cues: list[ProjectedCue],
    seg_tl_start: float,
) -> list[ProjectedCue]:
    """Sort cues and enforce >=40ms gaps and >=0.25s surviving duration."""
    ordered = sorted(cues, key=lambda c: (c.local_start, c.local_end, c.cue_id))
    resolved: list[ProjectedCue] = []
    for cue in ordered:
        if not resolved:
            resolved.append(cue)
            continue

        prev = resolved[-1]
        if prev.local_end > cue.local_start - MIN_GAP_S:
            trimmed_prev_end = cue.local_start - MIN_GAP_S
            if cue.local_start - trimmed_prev_end < MIN_GAP_S:
                trimmed_prev_end -= 1e-9

            if trimmed_prev_end - prev.local_start >= MIN_CUE_DUR_S:
                prev.local_end = trimmed_prev_end
                prev.tl_end = seg_tl_start + trimmed_prev_end
                resolved.append(cue)
            else:
                pushed_start = prev.local_end + MIN_GAP_S
                if pushed_start - prev.local_end < MIN_GAP_S:
                    pushed_start += 1e-9
                if cue.local_end - pushed_start >= MIN_CUE_DUR_S:
                    cue.local_start = pushed_start
                    cue.tl_start = seg_tl_start + pushed_start
                    resolved.append(cue)
        else:
            resolved.append(cue)

    return resolved


def project_segment_subtitles(
    seg: CompiledSegment,
    sub_library: dict[str, Any],
    primary_language: str = "",
) -> list[ProjectedCue]:
    """Project source subtitle cues onto a CompiledSegment's active a_roll beats.

    `primary_language` (film.json `language`) lets English speech supply its own English
    text; see `models.english_text`.
    """
    clips_map = _extract_clips_map(sub_library)
    projected: list[ProjectedCue] = []

    for beat in seg.beats_meta:
        if beat.get("type") != "a_roll":
            continue
        if beat.get("suppress_subtitles"):
            continue

        clip_id = beat.get("clip_id")
        if not clip_id or clip_id not in clips_map:
            continue

        a_start = beat.get("a_start")
        audio_src_in = beat.get("audio_src_in")
        audio_src_out = beat.get("audio_src_out")
        if a_start is None or audio_src_in is None or audio_src_out is None:
            continue

        tl_audio_start = float(a_start)
        src_win_in = float(audio_src_in)
        src_win_out = float(audio_src_out)
        if src_win_out <= src_win_in:
            continue

        raw_whitelist = beat.get("subtitle_ids")
        whitelist = set(raw_whitelist) if raw_whitelist is not None else None
        beat_id = str(beat["beat_id"])

        for cue in clips_map[clip_id]:
            if whitelist is not None and cue.cue_id not in whitelist:
                continue

            clamped_src_in = max(cue.src_in, src_win_in)
            clamped_src_out = min(cue.src_out, src_win_out)
            if clamped_src_out <= clamped_src_in:
                continue

            local_start = tl_audio_start + (clamped_src_in - src_win_in)
            local_end = tl_audio_start + (clamped_src_out - src_win_in)

            local_start = max(0.0, min(seg.dur_s, local_start))
            local_end = max(0.0, min(seg.dur_s, local_end))
            if local_end - local_start < MIN_CUE_DUR_S:
                continue

            projected.append(
                ProjectedCue(
                    cue_id=cue.cue_id,
                    beat_id=beat_id,
                    clip_id=str(clip_id),
                    local_start=local_start,
                    local_end=local_end,
                    tl_start=seg.tl_start + local_start,
                    tl_end=seg.tl_start + local_end,
                    fi=cue.fi,
                    en=english_text(cue, primary_language),
                    status=cue.status,
                    check=cue.check,
                )
            )

    return _enforce_monotonic_gaps(projected, seg.tl_start)


def project_plan_subtitles(
    plan: CompiledPlan,
    sub_library: dict[str, Any],
    primary_language: str = "",
) -> CompiledPlan:
    """Populate seg.subtitles for every segment in a CompiledPlan."""
    for seg in plan.segments:
        seg.subtitles = project_segment_subtitles(seg, sub_library, primary_language)
    return plan


def write_segment_ass(cues: list[ProjectedCue], out_path: Path) -> Path:
    """Write styled ASS subtitles for a single segment."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    ass_lines = [VERTICAL_ASS_HEADER if paths.VERTICAL else ASS_HEADER]
    for cue in cues:
        cue_dur_ms = max(0, int(round((cue.local_end - cue.local_start) * 1000)))
        fade_ms = min(MAX_FADE_MS, int(cue_dur_ms * FADE_RATIO))
        fi_wrapped = (
            wrap_lines(cue.fi, VERTICAL_WRAP_WIDTH, two_lines=False)
            if paths.VERTICAL
            else wrap_lines(cue.fi, WRAP_WIDTH)
        )
        fi_ass = fi_wrapped.replace("\n", "\\N")
        ass_lines.append(
            f"Dialogue: 0,{fmt_ass(cue.local_start)},{fmt_ass(cue.local_end)},"
            f"FiCap,,0,0,0,,{{\\fad({fade_ms},{fade_ms})}}{fi_ass}"
        )

    target.write_text("\n".join(ass_lines) + "\n", encoding="utf-8")
    return target


def write_scope_srts(
    plan: CompiledPlan,
    fi_srt: Path,
    en_srt: Path,
) -> tuple[Path, Path]:
    """Write scope-global primary-language and English SRT files matching per-segment ASS cues.

    The English file only holds cues that have English text, numbered from 1. When no cue
    has any, it is not written (and a file left from an earlier run is removed), so that
    no blank English track is muxed or uploaded.
    """
    fi_path = Path(fi_srt)
    en_path = Path(en_srt)
    fi_path.parent.mkdir(parents=True, exist_ok=True)
    en_path.parent.mkdir(parents=True, exist_ok=True)

    fi_blocks: list[str] = []
    en_blocks: list[str] = []
    idx = 1

    for seg in plan.segments:
        for cue in seg.subtitles:
            g_start = seg.tl_start + cue.local_start
            g_end = seg.tl_start + cue.local_end
            fi_wrapped = wrap_lines(cue.fi, WRAP_WIDTH)
            en_wrapped = wrap_lines(cue.en, WRAP_WIDTH)
            fi_blocks.append(
                f"{idx}\n{fmt_srt(g_start)} --> {fmt_srt(g_end)}\n{fi_wrapped}\n"
            )
            if en_wrapped:
                en_blocks.append(
                    f"{len(en_blocks) + 1}\n{fmt_srt(g_start)} --> {fmt_srt(g_end)}\n{en_wrapped}\n"
                )
            idx += 1

    fi_path.write_text("\n".join(fi_blocks), encoding="utf-8")
    if en_blocks:
        en_path.write_text("\n".join(en_blocks), encoding="utf-8")
    else:
        en_path.unlink(missing_ok=True)
    return fi_path, en_path


def _md_cell(text: str) -> str:
    return text.replace("\n", " ").replace("|", "\\|").strip()


def write_subtitles_review(
    sub_library: dict[str, Any],
    out_path: Path,
    plan: CompiledPlan | None = None,
) -> Path:
    """Write Markdown review table with check:true cues first, then all cues."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    clips_map = _extract_clips_map(sub_library)
    entries: list[tuple[str, SourceSubtitleCue]] = [
        (clip_id, cue)
        for clip_id, cues in clips_map.items()
        for cue in cues
    ]

    projected_times: dict[str, list[float]] = {}
    if plan is not None:
        has_populated = any(bool(seg.subtitles) for seg in plan.segments)
        for seg in plan.segments:
            seg_cues = (
                seg.subtitles
                if has_populated
                else project_segment_subtitles(seg, sub_library)
            )
            for pc in seg_cues:
                projected_times.setdefault(pc.cue_id, []).append(
                    seg.tl_start + pc.local_start
                )
        entries.sort(
            key=lambda item: (
                min(projected_times[item[1].cue_id])
                if item[1].cue_id in projected_times
                else float("inf"),
                item[0],
                item[1].src_in,
                item[1].cue_id,
            )
        )
    else:
        entries.sort(key=lambda item: (item[0], item[1].src_in, item[1].cue_id))

    def _tl_col(cue_id: str) -> str:
        times = projected_times.get(cue_id)
        if not times:
            return "—"
        return ", ".join(f"`{fmt_mmss(t)}`" for t in times)

    flagged = [(cid, cue) for cid, cue in entries if cue.check]
    heading = (
        f"# {plan.project} — Subtitle Review"
        if plan is not None and plan.project
        else "# Subtitle Review"
    )

    md: list[str] = [
        heading,
        "",
        f"Total source cues: **{len(entries)}** ({len(flagged)} flagged with `check: true` for review).",
        "",
        "## Lines Flagged for Quick Check (`check: true`)",
        "",
    ]

    if plan is not None:
        md += [
            "| Cue ID | Time | Clip | Src | Status | Primary (FI) | English (.srt) | Raw Whisper heard |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for cid, cue in flagged:
            src_span = f"{cue.src_in:.2f}–{cue.src_out:.2f}"
            md.append(
                f"| `{cue.cue_id}` | {_tl_col(cue.cue_id)} | `{cid}` | `{src_span}` | "
                f"`{cue.status}` | {_md_cell(cue.fi)} | {_md_cell(cue.en)} | *{_md_cell(cue.whisper_raw)}* |"
            )
    else:
        md += [
            "| Cue ID | Clip | Src | Status | Primary (FI) | English (.srt) | Raw Whisper heard |",
            "|---|---|---|---|---|---|---|",
        ]
        for cid, cue in flagged:
            src_span = f"{cue.src_in:.2f}–{cue.src_out:.2f}"
            md.append(
                f"| `{cue.cue_id}` | `{cid}` | `{src_span}` | `{cue.status}` | "
                f"{_md_cell(cue.fi)} | {_md_cell(cue.en)} | *{_md_cell(cue.whisper_raw)}* |"
            )

    md += [
        "",
        "## All Subtitles",
        "",
    ]

    if plan is not None:
        md += [
            "| Cue ID | Time | Clip | Src | Status | Primary (FI) | English (.srt) |",
            "|---|---|---|---|---|---|---|",
        ]
        for cid, cue in entries:
            mark = " ⚠️" if cue.check else ""
            src_span = f"{cue.src_in:.2f}–{cue.src_out:.2f}"
            md.append(
                f"| `{cue.cue_id}` | {_tl_col(cue.cue_id)} | `{cid}` | `{src_span}` | "
                f"`{cue.status}` | {_md_cell(cue.fi)}{mark} | {_md_cell(cue.en)} |"
            )
    else:
        md += [
            "| Cue ID | Clip | Src | Status | Primary (FI) | English (.srt) |",
            "|---|---|---|---|---|---|",
        ]
        for cid, cue in entries:
            mark = " ⚠️" if cue.check else ""
            src_span = f"{cue.src_in:.2f}–{cue.src_out:.2f}"
            md.append(
                f"| `{cue.cue_id}` | `{cid}` | `{src_span}` | `{cue.status}` | "
                f"{_md_cell(cue.fi)}{mark} | {_md_cell(cue.en)} |"
            )

    target.write_text("\n".join(md) + "\n", encoding="utf-8")
    return target
