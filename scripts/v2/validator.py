"""Timeline and library validator for the video-editing pipeline.

Enforces all hard blocking errors and non-blocking editorial warnings across
library/, film.json, and days/*.json before compilation or rendering.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from . import models, paths
from .models import (
    Beat,
    ClipSection,
    EditorialClip,
    FilmManifest,
    SourceSubtitleCue,
    TechnicalClip,
    UnitTimeline,
)

EPS = 1e-6
MIN_VIDEO_SLICE_S = 1.0
CLIP_OVERLAP_TOL_S = 0.05
SELECTS_TOL_S = 0.1  # Frame snapping may move an edge slightly past a marked section.
SPEECH_EDGE_TOL_S = 0.15  # An audio edge this close to a cue's start or end is a pause, not a cut.


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def _snap_frames(dur_s: float) -> tuple[int, float]:
    n_frames = max(1, round(dur_s * paths.FPS_VAL))
    return n_frames, n_frames / paths.FPS_VAL


def _resolve_media_file(rel_path: str, raw_media_root: str | None = None) -> Path | None:
    if not rel_path:
        return None
    cand = paths.resolve_media_path(rel_path, raw_media_root=raw_media_root)
    return cand if cand.is_file() else None


def _resolve_still_file(source: str, raw_media_root: str | None = None) -> Path | None:
    if not source:
        return None
    cand = paths.resolve_media_path(
        source, raw_media_root=raw_media_root, prefer_project=True
    )
    return cand if cand.is_file() else None


def _resolve_music_file(file_rel: str) -> Path | None:
    if not file_rel:
        return None
    cand = paths.resolve_media_path(file_rel, prefer_project=True)
    return cand if cand.is_file() else None


def probe_audio_duration(path: Path) -> float:
    """Return audio track duration in seconds via ffprobe."""
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"ffprobe failed for {path}: {detail}")
    raw = proc.stdout.strip()
    try:
        dur = float(raw)
    except ValueError as exc:
        raise RuntimeError(f"ffprobe returned non-numeric duration {raw!r} for {path}") from exc
    if dur <= 0:
        raise RuntimeError(f"ffprobe returned non-positive duration {dur} for {path}")
    return dur


def _intervals_overlap(s1: float, e1: float, s2: float, e2: float) -> bool:
    return min(e1, e2) - max(s1, s2) > EPS


def _resolve_cutaway_dur(cw_dur: float | str, beat_raw_dur: float | None) -> float | None:
    if isinstance(cw_dur, str):
        if cw_dur == "full":
            return beat_raw_dur
        return None
    return float(cw_dur)


def _check_lens_issues(
    ctx: str,
    clip_id: str,
    src_in: float,
    src_out: float,
    ed: EditorialClip | None,
    warnings: list[str],
) -> None:
    if ed is None:
        return
    for li in ed.lens_issues:
        if _intervals_overlap(src_in, src_out, li.in_s, li.out_s):
            warnings.append(
                f"{ctx}: clip {clip_id!r} [{src_in:.2f}s, {src_out:.2f}s] overlaps "
                f"lens_issue ({li.kind}) [{li.in_s:.2f}s, {li.out_s:.2f}s]"
            )


def _check_focus_x(ctx: str, focus_x: float | None, errors: list[str]) -> None:
    if focus_x is not None and not 0.0 <= focus_x <= 1.0:
        errors.append(f"{ctx}: focus_x must be between 0 (left) and 1 (right), got {focus_x}")


def _check_selects(
    ctx: str,
    clip_id: str,
    src_in: float,
    src_out: float,
    selects: dict[str, list[ClipSection]],
    warnings: list[str],
) -> None:
    """Warn when an edit uses a reviewed clip outside the sections the user marked."""
    sections = selects.get(clip_id)
    if sections is None:
        return
    used = f"{ctx}: clip {clip_id!r} [{src_in:.2f}s, {src_out:.2f}s]"
    if not sections:
        warnings.append(f"{used}: the user marked nothing to use in this clip")
        return
    covered = src_in
    for sec in sorted(sections, key=lambda s: s.in_s):
        if sec.in_s <= covered + SELECTS_TOL_S:
            covered = max(covered, sec.out_s)
    if covered < src_out - SELECTS_TOL_S:
        marked = ", ".join(f"[{s.in_s:.2f}s, {s.out_s:.2f}s]" for s in sections)
        warnings.append(f"{used} goes outside the sections the user marked: {marked}")


def _clip_text(text: str, limit: int = 60) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _check_speech_edge(
    ctx: str,
    what: str,
    clip_id: str | None,
    edge: str,
    src_t: float,
    seg_t: float,
    cues: list[SourceSubtitleCue],
    warnings: list[str],
) -> None:
    """Warn when an audio edge (start or end of a slice) falls inside a speech cue."""
    for cue in cues:
        if cue.src_in + SPEECH_EDGE_TOL_S < src_t < cue.src_out - SPEECH_EDGE_TOL_S:
            text = _clip_text(cue.fi or cue.en)
            warnings.append(
                f"{ctx}: {what} audio {edge} at {src_t:.2f}s of clip {clip_id!r} "
                f"(segment time {seg_t:.2f}s) cuts through speech cue {cue.cue_id!r} "
                f"[{cue.src_in:.2f}s, {cue.src_out:.2f}s] \"{text}\"; "
                f"cut in a pause instead"
            )


def _check_speech_at_cuts(
    ctx: str,
    beat: Beat,
    p_start: float,
    raw_dur: float,
    cues_by_clip: dict[str, list[SourceSubtitleCue]],
    warnings: list[str],
) -> None:
    """Audio edges of a beat and its cutaways vs speech cues.

    The beat's audio runs from `audio_in - j_cut_s` for `raw_dur + j_cut_s + l_cut_s`
    seconds at 1.0x speed; each cutaway's audio runs from its `audio_in` for its duration.
    """
    if beat.clip and beat.in_s is not None:
        cues = cues_by_clip.get(beat.clip, [])
        base = beat.audio_in if beat.audio_in is not None else beat.in_s
        _check_speech_edge(
            ctx, "beat", beat.clip, "start", base - beat.j_cut_s,
            p_start - beat.j_cut_s, cues, warnings,
        )
        _check_speech_edge(
            ctx, "beat", beat.clip, "end", base + raw_dur + beat.l_cut_s,
            p_start + raw_dur + beat.l_cut_s, cues, warnings,
        )
    for cw_idx, cw in enumerate(beat.cutaways):
        cw_dur = _resolve_cutaway_dur(cw.dur, raw_dur)
        if not cw.clip or cw_dur is None or cw_dur <= EPS or cw.ambience_db is None:
            continue
        cues = cues_by_clip.get(cw.clip, [])
        a_in = cw.audio_in if cw.audio_in is not None else cw.in_s
        cw_ctx = f"{ctx}/cutaway[{cw_idx}]"
        _check_speech_edge(
            cw_ctx, "cutaway", cw.clip, "start", a_in, p_start + cw.at, cues, warnings
        )
        _check_speech_edge(
            cw_ctx, "cutaway", cw.clip, "end", a_in + cw_dur,
            p_start + cw.at + cw_dur, cues, warnings,
        )


def _check_aroll_subtitles(
    ctx: str,
    beat: Beat,
    tech: TechnicalClip | None,
    audio_src_in: float,
    audio_src_out: float,
    tl_audio_start: float,
    seg_dur: float,
    cues: list[SourceSubtitleCue],
    warnings: list[str],
    used_cues: list[tuple[str, SourceSubtitleCue]] | None = None,
) -> None:
    if beat.suppress_subtitles:
        return

    whitelist = set(beat.subtitle_ids) if beat.subtitle_ids is not None else None
    active_cues = [c for c in cues if whitelist is None or c.cue_id in whitelist]
    if used_cues is not None:
        used_cues.extend(
            (f"{beat.clip}/{c.cue_id}", c)
            for c in active_cues
            if _intervals_overlap(c.src_in, c.src_out, audio_src_in, audio_src_out)
        )

    has_verified_or_aligned = any(
        c.status in ("aligned", "verified")
        and _intervals_overlap(c.src_in, c.src_out, audio_src_in, audio_src_out)
        for c in active_cues
    )
    if tech is not None and tech.has_speech_raw and not has_verified_or_aligned:
        warnings.append(
            f"{ctx}: a_roll beat on clip {beat.clip!r} has has_speech_raw=True "
            f"with no aligned/verified subtitle covering [{audio_src_in:.2f}s, {audio_src_out:.2f}s]"
        )

    for cue in active_cues:
        c_in = max(cue.src_in, audio_src_in)
        c_out = min(cue.src_out, audio_src_out)
        if c_out - c_in <= EPS:
            continue
        loc_in = max(0.0, tl_audio_start + (c_in - audio_src_in))
        loc_out = min(seg_dur, tl_audio_start + (c_out - audio_src_in))
        proj_dur = loc_out - loc_in
        if proj_dur <= EPS:
            continue
        if proj_dur < 0.7 - EPS:
            warnings.append(
                f"{ctx}: projected cue {cue.cue_id!r} duration {proj_dur:.2f}s < 0.70s"
            )
        elif proj_dur > 7.0 + EPS:
            warnings.append(
                f"{ctx}: projected cue {cue.cue_id!r} duration {proj_dur:.2f}s > 7.00s"
            )


def _check_subtitle_languages(
    primary_language: str,
    used: list[tuple[str, SourceSubtitleCue]],
    warnings: list[str],
) -> None:
    """Warn about an empty or partly blank English track and about English speech.

    `used` holds (clip/cue id, cue) for every cue that the edit shows. The English track
    uses `en`, or the primary text itself for cues spoken in English.
    """
    unique = list(dict(used).items())
    if not unique:
        return
    primary = (primary_language or "fi").lower()

    def names(ids: list[str]) -> str:
        shown = ", ".join(ids[:8])
        return shown + (f" and {len(ids) - 8} more" if len(ids) > 8 else "")

    blank = [cid for cid, c in unique if not models.english_text(c, primary)]
    if len(blank) == len(unique):
        warnings.append(
            f"English subtitle track would be empty: none of the {len(unique)} subtitle cue(s) "
            "used in the edit has English text (`en`), so no English .srt is written and no "
            "English track is muxed. Add translations to library/subtitles_source.json, or "
            "ignore this if you do not want an English track"
        )
    elif blank:
        warnings.append(
            f"{len(blank)} of {len(unique)} subtitle cue(s) used in the edit have no English text "
            f"and are left out of the English track: {names(blank)}"
        )

    if primary != "en":
        english = [cid for cid, c in unique if c.lang.lower() == "en"]
        if english:
            warnings.append(
                f"{len(english)} subtitle cue(s) are English speech, but film.json language is "
                f"{primary!r}: the primary track shows their English text as it is, and the "
                f"English track uses it too: {names(english)}"
            )
        guessed = [
            cid for cid, c in unique
            if not c.lang and not c.en.strip() and models.looks_english(c.fi)
        ]
        if guessed:
            warnings.append(
                f"{len(guessed)} subtitle cue(s) without an English text look like English speech, "
                f"but film.json language is {primary!r}; set \"lang\": \"en\" on them "
                f"(or scan with --language auto) so the English track uses their text: {names(guessed)}"
            )


def _validate_clip_ref(
    ctx: str,
    clip_id: str | None,
    technical: dict[str, TechnicalClip],
    editorial: dict[str, EditorialClip],
    errors: list[str],
    raw_media_root: str | None = None,
) -> tuple[TechnicalClip | None, EditorialClip | None]:
    if not clip_id:
        errors.append(f"{ctx}: missing clip ID")
        return None, None
    tech = technical.get(clip_id)
    ed = editorial.get(clip_id)
    if tech is None:
        errors.append(f"{ctx}: clip UID {clip_id!r} missing from technical library")
    else:
        if _resolve_media_file(tech.rel_path, raw_media_root=raw_media_root) is None:
            errors.append(
                f"{ctx}: raw media file missing on disk for clip {clip_id!r} ({tech.rel_path})"
            )
    if ed is None:
        errors.append(f"{ctx}: clip UID {clip_id!r} missing from editorial library")
    return tech, ed


def validate_project(
    film: FilmManifest,
    units: list[UnitTimeline],
    library: tuple,
    probe_music: bool = True,
    selects: dict[str, list[ClipSection]] | None = None,
) -> ValidationReport:
    """Validate film manifest, unit timelines, and library against all project rules.

    `selects` holds the user's marked sections; edits outside them give warnings.
    """
    selects = selects or {}
    if len(library) != 3:
        raise ValueError(f"Expected 3-tuple library (technical, editorial, subtitles), got {len(library)}")
    technical: dict[str, TechnicalClip] = library[0]
    editorial: dict[str, EditorialClip] = library[1]
    subtitles_source: dict[str, list[SourceSubtitleCue]] = library[2]

    errors: list[str] = []
    warnings: list[str] = []

    d_w, d_h = film.delivery.width, film.delivery.height
    if d_w * 9 != d_h * 16 and d_w * 16 != d_h * 9:
        shape = "1080x1920" if d_h > d_w else "1920x1080"
        warnings.append(f"film.json delivery is {d_w}x{d_h}; only 16:9 and 9:16 exist, so it renders as {shape}")
    for cid, ed in editorial.items():
        _check_focus_x(f"editorial.json {cid}", ed.focus_x, errors)

    used_subtitle_cues: list[tuple[str, SourceSubtitleCue]] = []
    seen_units: set[str] = set()
    seen_segments: set[str] = set()
    seen_overlays: set[str] = set()
    seen_music: set[str] = set()

    global_beats: dict[tuple[str, str], tuple[float, float]] = {}
    day_clip_usages: dict[
        str, list[tuple[str, str, str, str, float | None, float | None]]
    ] = {}
    tl_cursor = 0.0
    frame_dur = 1.0 / paths.FPS_VAL

    for unit in units:
        if unit.unit_id in seen_units:
            errors.append(f"Duplicate unit_id {unit.unit_id!r}")
        seen_units.add(unit.unit_id)

        unit_seg_ids = {s.id for s in unit.segments}
        if unit.day_card is not None and unit.day_card.segment not in unit_seg_ids:
            errors.append(
                f"Unit {unit.unit_id!r}: day_card references missing segment {unit.day_card.segment!r}"
            )

        for seg in unit.segments:
            seg_ctx = f"{unit.unit_id}/{seg.id}"
            if seg.id in seen_segments:
                errors.append(f"Duplicate segment id {seg.id!r}")
            seen_segments.add(seg.id)

            if not seg.beats:
                errors.append(f"{seg_ctx}: segment has no beats")
                continue

            seen_beats: set[str] = set()
            beat_records: list[
                tuple[Beat, float, float, float | None, TechnicalClip | None, EditorialClip | None]
            ] = []
            seg_cur = 0.0

            for beat in seg.beats:
                b_ctx = f"{seg_ctx}/{beat.id}"
                if beat.id in seen_beats:
                    errors.append(f"{seg_ctx}: duplicate beat id {beat.id!r}")
                seen_beats.add(beat.id)
                _check_focus_x(b_ctx, beat.focus_x, errors)

                tech: TechnicalClip | None = None
                ed: EditorialClip | None = None
                raw_dur: float | None = None
                snapped_dur = 0.0

                if beat.type in ("a_roll", "b_roll"):
                    tech, ed = _validate_clip_ref(
                        b_ctx,
                        beat.clip,
                        technical,
                        editorial,
                        errors,
                        raw_media_root=film.raw_media_root,
                    )

                    if unit.kind == "day" and beat.clip:
                        day_clip_usages.setdefault(beat.clip, []).append(
                            (unit.unit_id, seg.id, beat.id, beat.type, beat.in_s, beat.out_s)
                        )

                    if beat.j_cut_s < -EPS:
                        errors.append(f"{b_ctx}: negative j_cut_s ({beat.j_cut_s})")
                    if beat.l_cut_s < -EPS:
                        errors.append(f"{b_ctx}: negative l_cut_s ({beat.l_cut_s})")
                    if beat.speed <= 0:
                        errors.append(f"{b_ctx}: speed must be > 0 (got {beat.speed})")
                    if beat.in_s is None or beat.out_s is None:
                        errors.append(f"{b_ctx}: missing 'in' or 'out'")
                    else:
                        if beat.in_s < -EPS:
                            errors.append(f"{b_ctx}: in < 0 ({beat.in_s})")
                        if beat.out_s <= beat.in_s + EPS:
                            errors.append(f"{b_ctx}: out <= in ({beat.out_s} <= {beat.in_s})")
                        if beat.speed > 0 and beat.out_s > beat.in_s + EPS:
                            raw_dur = (beat.out_s - beat.in_s) / beat.speed
                            _, snapped_dur = _snap_frames(raw_dur)
                            if raw_dur < MIN_VIDEO_SLICE_S - EPS:
                                errors.append(
                                    f"{b_ctx}: {beat.type} beat duration {raw_dur:.3f}s "
                                    f"< {MIN_VIDEO_SLICE_S:.2f}s"
                                )

                        if beat.audio_in is not None and beat.audio_in < -EPS:
                            errors.append(f"{b_ctx}: audio_in < 0 ({beat.audio_in})")

                        if tech is not None:
                            src_dur = tech.src_dur
                            if beat.in_s - beat.j_cut_s < -EPS:
                                errors.append(
                                    f"{b_ctx}: in - j_cut_s < 0 ({beat.in_s} - {beat.j_cut_s})"
                                )
                            if beat.out_s > src_dur + EPS:
                                errors.append(
                                    f"{b_ctx}: out > src_dur ({beat.out_s} > {src_dur})"
                                )
                            elif beat.out_s + beat.l_cut_s > src_dur + EPS:
                                errors.append(
                                    f"{b_ctx}: out + l_cut_s > src_dur ({beat.out_s} + {beat.l_cut_s} > {src_dur})"
                                )
                            if raw_dur is not None:
                                if beat.in_s + raw_dur * beat.speed > src_dur + EPS:
                                    errors.append(
                                        f"{b_ctx}: beat video overrun (in + dur*speed > src_dur)"
                                    )
                                base_audio_in = (
                                    beat.audio_in if beat.audio_in is not None else beat.in_s
                                )
                                if base_audio_in - beat.j_cut_s < -EPS:
                                    errors.append(
                                        f"{b_ctx}: audio_in - j_cut_s < 0 "
                                        f"({base_audio_in} - {beat.j_cut_s})"
                                    )
                                if base_audio_in + raw_dur + beat.l_cut_s > src_dur + EPS:
                                    errors.append(
                                        f"{b_ctx}: slow-mo 1.0x audio overrun "
                                        f"(audio_in + dur + l_cut_s = "
                                        f"{base_audio_in + raw_dur + beat.l_cut_s:.3f} > {src_dur})"
                                    )

                        if ed is not None:
                            _check_lens_issues(
                                b_ctx, beat.clip or "", beat.in_s, beat.out_s, ed, warnings
                            )
                            _check_selects(
                                b_ctx, beat.clip or "", beat.in_s, beat.out_s, selects, warnings
                            )

                    # Validate cutaways on this beat
                    cw_intervals: list[tuple[float, float, int]] = []
                    for cw_idx, cw in enumerate(beat.cutaways):
                        cw_ctx = f"{b_ctx}/cutaway[{cw_idx}]"
                        _check_focus_x(cw_ctx, cw.focus_x, errors)
                        cw_tech, cw_ed = _validate_clip_ref(
                            cw_ctx,
                            cw.clip,
                            technical,
                            editorial,
                            errors,
                            raw_media_root=film.raw_media_root,
                        )
                        cw_dur = _resolve_cutaway_dur(cw.dur, raw_dur)
                        if isinstance(cw.dur, str) and cw.dur != "full":
                            errors.append(f"{cw_ctx}: invalid cutaway dur {cw.dur!r}")
                        elif cw_dur is not None and cw_dur <= EPS:
                            errors.append(f"{cw_ctx}: cutaway dur <= 0 ({cw_dur})")

                        if cw.at < -EPS:
                            errors.append(f"{cw_ctx}: cutaway at < 0 ({cw.at})")
                        if cw.speed <= 0:
                            errors.append(f"{cw_ctx}: cutaway speed <= 0 ({cw.speed})")
                        if cw.in_s < -EPS:
                            errors.append(f"{cw_ctx}: cutaway in < 0 ({cw.in_s})")
                        if cw.audio_in is not None and cw.audio_in < -EPS:
                            errors.append(f"{cw_ctx}: cutaway audio_in < 0 ({cw.audio_in})")

                        if cw_dur is not None and cw_dur > EPS:
                            if cw_dur < MIN_VIDEO_SLICE_S - EPS:
                                errors.append(
                                    f"{cw_ctx}: cutaway video slice duration {cw_dur:.3f}s "
                                    f"< {MIN_VIDEO_SLICE_S:.2f}s"
                                )
                            if raw_dur is not None and cw.at + cw_dur > raw_dur + EPS:
                                errors.append(
                                    f"{cw_ctx}: cutaway [{cw.at}, {cw.at + cw_dur}] "
                                    f"outside beat [0, {raw_dur}]"
                                )
                            cw_intervals.append((cw.at, cw.at + cw_dur, cw_idx))

                            cw_src_out = (
                                cw.in_s + cw_dur * cw.speed if cw.speed > 0 else None
                            )
                            if cw_tech is not None and cw_src_out is not None:
                                if cw_src_out > cw_tech.src_dur + EPS:
                                    errors.append(
                                        f"{cw_ctx}: cutaway video overrun "
                                        f"(in + dur*speed = {cw_src_out:.3f} > {cw_tech.src_dur})"
                                    )
                                cw_audio_in = cw.audio_in if cw.audio_in is not None else cw.in_s
                                if cw_audio_in + cw_dur > cw_tech.src_dur + EPS:
                                    errors.append(
                                        f"{cw_ctx}: cutaway 1.0x audio overrun "
                                        f"(audio_in + dur = {cw_audio_in + cw_dur:.3f} > {cw_tech.src_dur})"
                                    )
                                _check_lens_issues(
                                    cw_ctx, cw.clip, cw.in_s, cw_src_out, cw_ed, warnings
                                )
                                _check_selects(
                                    cw_ctx, cw.clip, cw.in_s, cw_src_out, selects, warnings
                                )
                        else:
                            cw_src_out = None

                        if unit.kind == "day" and cw.clip:
                            day_clip_usages.setdefault(cw.clip, []).append(
                                (
                                    unit.unit_id,
                                    seg.id,
                                    beat.id,
                                    f"cutaway[{cw_idx}]",
                                    cw.in_s,
                                    cw_src_out,
                                )
                            )

                    cw_intervals.sort(key=lambda item: (item[0], item[1]))
                    for idx in range(1, len(cw_intervals)):
                        prev_s, prev_e, prev_i = cw_intervals[idx - 1]
                        curr_s, curr_e, curr_i = cw_intervals[idx]
                        if curr_s < prev_e - EPS:
                            errors.append(
                                f"{b_ctx}: cutaway[{prev_i}] [{prev_s}, {prev_e}] overlaps "
                                f"cutaway[{curr_i}] [{curr_s}, {curr_e}]"
                            )

                    if cw_intervals and raw_dur is not None:
                        lead_in = cw_intervals[0][0]
                        if EPS < lead_in < MIN_VIDEO_SLICE_S - EPS:
                            errors.append(
                                f"{b_ctx}: parent-beat lead-in video sliver duration "
                                f"{lead_in:.3f}s < {MIN_VIDEO_SLICE_S:.2f}s"
                            )
                        for idx in range(1, len(cw_intervals)):
                            gap = cw_intervals[idx][0] - cw_intervals[idx - 1][1]
                            if EPS < gap < MIN_VIDEO_SLICE_S - EPS:
                                errors.append(
                                    f"{b_ctx}: parent-beat gap video sliver duration "
                                    f"{gap:.3f}s < {MIN_VIDEO_SLICE_S:.2f}s"
                                )
                        tail = raw_dur - cw_intervals[-1][1]
                        if EPS < tail < MIN_VIDEO_SLICE_S - EPS:
                            errors.append(
                                f"{b_ctx}: parent-beat tail video sliver duration "
                                f"{tail:.3f}s < {MIN_VIDEO_SLICE_S:.2f}s"
                            )

                elif beat.type in ("still", "outro_card"):
                    if beat.cutaways:
                        errors.append(f"{b_ctx}: cutaways not allowed on {beat.type!r} beat")
                    if beat.j_cut_s > EPS or beat.l_cut_s > EPS:
                        errors.append(f"{b_ctx}: J/L-cuts not allowed on {beat.type!r} beat")
                    if beat.type == "still":
                        if (
                            not beat.source
                            or _resolve_still_file(
                                beat.source, raw_media_root=film.raw_media_root
                            )
                            is None
                        ):
                            errors.append(
                                f"{b_ctx}: still image file missing on disk ({beat.source!r})"
                            )
                    if beat.duration is None or beat.duration <= 0:
                        errors.append(f"{b_ctx}: {beat.type!r} duration must be > 0")
                    else:
                        raw_dur = float(beat.duration)
                        _, snapped_dur = _snap_frames(raw_dur)
                else:
                    errors.append(f"{b_ctx}: unknown beat type {beat.type!r}")

                p_start = seg_cur
                p_end = seg_cur + snapped_dur
                seg_cur = p_end
                beat_records.append((beat, p_start, p_end, raw_dur, tech, ed))
                global_beats[(seg.id, beat.id)] = (tl_cursor + p_start, tl_cursor + p_end)

            seg_dur = seg_cur
            tl_cursor += seg_dur

            beat_pos = {
                b.id: (p_start, p_end, raw_dur)
                for b, p_start, p_end, raw_dur, _, _ in beat_records
            }

            audio_min = 0.0
            audio_max = seg_dur
            aroll_spans: list[tuple[float, float, Beat]] = []

            for beat, p_start, p_end, raw_dur, tech, _ in beat_records:
                b_ctx = f"{seg_ctx}/{beat.id}"
                if beat.type not in ("a_roll", "b_roll"):
                    continue
                a_start = p_start - beat.j_cut_s
                a_end = p_end + beat.l_cut_s
                audio_min = min(audio_min, a_start)
                audio_max = max(audio_max, a_end)

                if beat.j_cut_s > EPS and a_start < -EPS:
                    errors.append(
                        f"{b_ctx}: j_cut_s crosses segment start boundary ({a_start:.3f}s < 0)"
                    )
                if beat.l_cut_s > EPS and a_end > seg_dur + EPS:
                    errors.append(
                        f"{b_ctx}: l_cut_s crosses segment end boundary ({a_end:.3f}s > {seg_dur:.3f}s)"
                    )

                if raw_dur is not None:
                    _check_speech_at_cuts(
                        b_ctx, beat, p_start, raw_dur, subtitles_source, warnings
                    )

                if beat.type == "a_roll":
                    aroll_spans.append((a_start, a_end, beat))
                    if (
                        beat.clip
                        and beat.in_s is not None
                        and raw_dur is not None
                    ):
                        base_audio_in = (
                            beat.audio_in if beat.audio_in is not None else beat.in_s
                        )
                        audio_src_in = base_audio_in - beat.j_cut_s
                        audio_src_out = base_audio_in + raw_dur + beat.l_cut_s
                        _check_aroll_subtitles(
                            b_ctx,
                            beat,
                            tech,
                            audio_src_in,
                            audio_src_out,
                            a_start,
                            seg_dur,
                            subtitles_source.get(beat.clip, []),
                            warnings,
                            used_subtitle_cues,
                        )

            audio_span_dur = audio_max - audio_min
            if abs(audio_span_dur - seg_dur) > frame_dur + EPS:
                errors.append(
                    f"{seg_ctx}: segment video/audio duration mismatch > 1 frame "
                    f"(video={seg_dur:.4f}s, audio_span={audio_span_dur:.4f}s)"
                )

            aroll_spans.sort(key=lambda item: (item[0], item[1]))
            for i in range(len(aroll_spans)):
                s1, e1, b1 = aroll_spans[i]
                for j in range(i + 1, len(aroll_spans)):
                    s2, e2, b2 = aroll_spans[j]
                    if s2 >= e1 - EPS:
                        break
                    if not (b1.allow_speech_overlap or b2.allow_speech_overlap):
                        errors.append(
                            f"{seg_ctx}: unintended a_roll speech overlap between "
                            f"{b1.id!r} [{s1:.2f}s, {e1:.2f}s] and "
                            f"{b2.id!r} [{s2:.2f}s, {e2:.2f}s]"
                        )

            upper_left_titles: list[tuple[float, float, str]] = []
            for ov in seg.overlays:
                if ov.id in seen_overlays:
                    errors.append(f"Duplicate overlay id {ov.id!r}")
                seen_overlays.add(ov.id)

                if ov.beat not in beat_pos:
                    errors.append(
                        f"{seg_ctx}: overlay {ov.id!r} references missing beat {ov.beat!r}"
                    )
                    continue
                if ov.duration <= 0:
                    errors.append(f"{seg_ctx}: overlay {ov.id!r} duration must be > 0")
                    continue
                ov_start = beat_pos[ov.beat][0] + ov.offset_s
                ov_end = ov_start + ov.duration
                if ov_start < -EPS or ov_end > seg_dur + EPS:
                    errors.append(
                        f"{seg_ctx}: overlay {ov.id!r} [{ov_start:.2f}s, {ov_end:.2f}s] "
                        f"crosses segment boundary [0, {seg_dur:.2f}s]"
                    )
                if ov.type in ("day_card", "landmark_badge"):
                    upper_left_titles.append((ov_start, ov_end, f"overlay:{ov.id}"))

            if unit.day_card is not None and unit.day_card.segment == seg.id:
                dc = unit.day_card
                if dc.beat not in beat_pos:
                    errors.append(
                        f"{seg_ctx}: day_card references missing beat {dc.beat!r}"
                    )
                elif dc.duration <= 0:
                    errors.append(f"{seg_ctx}: day_card duration must be > 0")
                else:
                    dc_start = beat_pos[dc.beat][0] + dc.offset_s
                    dc_end = dc_start + dc.duration
                    if dc_start < -EPS or dc_end > seg_dur + EPS:
                        errors.append(
                            f"{seg_ctx}: day_card [{dc_start:.2f}s, {dc_end:.2f}s] "
                            f"crosses segment boundary [0, {seg_dur:.2f}s]"
                        )
                    upper_left_titles.append((dc_start, dc_end, f"day_card:{unit.unit_id}"))

            upper_left_titles.sort(key=lambda item: (item[0], item[1]))
            for idx in range(1, len(upper_left_titles)):
                s1, e1, n1 = upper_left_titles[idx - 1]
                s2, e2, n2 = upper_left_titles[idx]
                if s2 < e1 - EPS:
                    errors.append(
                        f"{seg_ctx}: overlapping upper-left titles {n1} [{s1:.2f}s, {e1:.2f}s] "
                        f"and {n2} [{s2:.2f}s, {e2:.2f}s]"
                    )

    _check_subtitle_languages(film.language, used_subtitle_cues, warnings)

    for clip_id, usages in day_clip_usages.items():
        segs_seen = list(
            dict.fromkeys(f"{u_id}/{s_id}" for u_id, s_id, _, _, _, _ in usages)
        )
        if len(segs_seen) > 1:
            errors.append(
                f"Cross-segment clip reuse in Day units: clip {clip_id!r} appears in "
                f"{len(segs_seen)} segments ({', '.join(segs_seen)})"
            )

        by_seg: dict[tuple[str, str], list[tuple[str, str, float, float]]] = {}
        for u_id, s_id, b_id, kind, s_in, s_out in usages:
            if s_in is not None and s_out is not None and s_out > s_in + EPS:
                by_seg.setdefault((u_id, s_id), []).append((b_id, kind, s_in, s_out))

        for (u_id, s_id), seg_usages in by_seg.items():
            for i in range(len(seg_usages)):
                b1, k1, s1, e1 = seg_usages[i]
                for j in range(i + 1, len(seg_usages)):
                    b2, k2, s2, e2 = seg_usages[j]
                    overlap = min(e1, e2) - max(s1, s2)
                    if overlap > CLIP_OVERLAP_TOL_S:
                        errors.append(
                            f"{u_id}/{s_id}: overlapping source-window reuse of clip {clip_id!r} "
                            f"between {b1} ({k1}) [{s1:.2f}s, {e1:.2f}s] and "
                            f"{b2} ({k2}) [{s2:.2f}s, {e2:.2f}s] "
                            f"(overlap={overlap:.2f}s > {CLIP_OVERLAP_TOL_S:.2f}s)"
                        )

    probed_cache: dict[Path, float] = {}
    for cue in film.music_cues:
        if cue.id in seen_music:
            errors.append(f"Duplicate music cue id {cue.id!r}")
        seen_music.add(cue.id)

        start_t: float | None = None
        end_t: float | None = None

        for label, anchor in (("start_anchor", cue.start_anchor), ("end_anchor", cue.end_anchor)):
            key = (anchor.segment, anchor.beat)
            if key not in global_beats:
                errors.append(
                    f"music_cue {cue.id!r}: {label} references missing "
                    f"({anchor.segment!r}, {anchor.beat!r})"
                )
                continue
            b_start, b_end = global_beats[key]
            if anchor.edge == "start":
                resolved = b_start + anchor.offset_s
            elif anchor.edge == "end":
                resolved = b_end + anchor.offset_s
            else:
                errors.append(
                    f"music_cue {cue.id!r}: {label} has invalid edge {anchor.edge!r}"
                )
                continue
            if label == "start_anchor":
                start_t = resolved
            else:
                end_t = resolved

        if cue.start_offset_s < -EPS:
            errors.append(f"music_cue {cue.id!r}: start_offset_s < 0 ({cue.start_offset_s})")

        cue_dur: float | None = None
        if start_t is not None and end_t is not None:
            if start_t < -EPS or end_t > tl_cursor + EPS:
                errors.append(
                    f"music_cue {cue.id!r}: resolved range [{start_t:.2f}s, {end_t:.2f}s] "
                    f"outside timeline [0, {tl_cursor:.2f}s]"
                )
            if end_t <= start_t + EPS:
                errors.append(
                    f"music_cue {cue.id!r}: inverted or zero-length cue "
                    f"(end={end_t:.2f}s <= start={start_t:.2f}s)"
                )
            else:
                cue_dur = end_t - start_t

        if probe_music:
            music_path = _resolve_music_file(cue.file)
            if music_path is None:
                errors.append(f"music_cue {cue.id!r}: music file missing on disk ({cue.file!r})")
            else:
                if music_path not in probed_cache:
                    try:
                        probed_cache[music_path] = probe_audio_duration(music_path)
                    except RuntimeError as exc:
                        errors.append(f"music_cue {cue.id!r}: {exc}")
                        probed_cache[music_path] = -1.0
                track_dur = probed_cache[music_path]
                if track_dur > 0 and cue_dur is not None:
                    if cue.start_offset_s + cue_dur > track_dur + EPS:
                        errors.append(
                            f"music_cue {cue.id!r}: cue exceeds probed track duration "
                            f"({cue.start_offset_s:.2f}s + {cue_dur:.2f}s > {track_dur:.2f}s)"
                        )

    if len(film.target_runtime_min) == 2:
        min_m, max_m = film.target_runtime_min
        total_min = tl_cursor / 60.0
        if total_min < min_m - EPS or total_min > max_m + EPS:
            warnings.append(
                f"Full-film runtime {total_min:.2f} min is outside target_runtime_min "
                f"[{min_m}, {max_m}] min"
            )

    return ValidationReport(errors=errors, warnings=warnings)


def _format_report(report: ValidationReport) -> str:
    lines: list[str] = []
    if report.errors:
        lines.append(f"ERRORS ({len(report.errors)}):")
        lines.extend(f"  [ERROR] {e}" for e in report.errors)
    if report.warnings:
        lines.append(f"WARNINGS ({len(report.warnings)}):")
        lines.extend(f"  [WARN]  {w}" for w in report.warnings)
    status = "PASSED" if report.ok else "FAILED"
    lines.append(
        f"Validation {status}: {len(report.errors)} error(s), {len(report.warnings)} warning(s)."
    )
    return "\n".join(lines)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate project timeline and library.")
    parser.add_argument("--film", type=Path, default=None, help="Path to film.json")
    parser.add_argument(
        "--library-dir", type=Path, default=None, help="Path to library/ directory"
    )
    parser.add_argument(
        "--no-probe-music",
        action="store_true",
        help="Skip ffprobe duration check for music cues",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        film = models.load_film(args.film)
        paths.RAW_MEDIA_ROOT = paths.resolve_raw_media_root(film.raw_media_root)
        base_dir = args.film.parent if args.film is not None else None
        units = models.load_all_units(film, base_dir=base_dir)
        library = models.load_library(args.library_dir)
        selects = models.load_selects(
            args.library_dir / "selects.json" if args.library_dir is not None else None
        )
    except ValueError as exc:
        print(f"Validation FAILED (load error): {exc}", file=sys.stderr)
        return 1

    report = validate_project(
        film, units, library, probe_music=not args.no_probe_music, selects=selects
    )
    print(_format_report(report))
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
