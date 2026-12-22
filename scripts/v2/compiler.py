"""Deterministic scope compiler for the video-editing pipeline.

Resolves a requested scope ("full", "day", "segment", or "range") into a
frame-snapped CompiledPlan containing per-segment non-overlapping Video EDLs,
dual-track Audio Mix Plans (Track A speech + Track B ambience/cutaways with
J/L ducking windows and equal-power crossfade pairs), segment-local overlays,
and scope-clipped music cues.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from . import models, paths
from .models import (
    AudioSlice,
    Beat,
    ClippedMusicCue,
    CompiledPlan,
    CompiledSegment,
    CrossfadePair,
    Cutaway,
    DuckWindow,
    EditorialClip,
    FilmManifest,
    ProjectedOverlay,
    Segment,
    TechnicalClip,
    UnitTimeline,
    VideoSlice,
)

EPS = 1e-6
SAMPLE_RATE = 48000
DEFAULT_DUCK_DB = -10.0
DEFAULT_DUCK_RAMP_S = 0.35
VALID_SCOPES = frozenset({"full", "day", "segment", "range"})


def snap_frames(dur_s: float) -> tuple[int, float]:
    """Snap a duration in seconds to integer frames at the delivery frame rate (paths.FPS_STR)."""
    n_frames = max(1, round(dur_s * paths.FPS_VAL))
    return n_frames, n_frames / paths.FPS_VAL


def _safe_slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_") or "scope"


def _make_scope_slug(scope_kind: str, scope_value: str | None) -> str:
    if scope_kind == "full":
        return "full"
    if not scope_value:
        raise ValueError(f"scope_kind={scope_kind!r} requires a non-empty scope_value")
    if scope_kind == "day":
        return f"day_{_safe_slug(scope_value)}"
    if scope_kind == "segment":
        return f"seg_{_safe_slug(scope_value)}"
    if scope_kind == "range":
        parts = scope_value.split("..")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(
                f"Invalid range scope_value {scope_value!r}; expected 'UNIT_A..UNIT_B'"
            )
        return f"range_{_safe_slug(parts[0])}_to_{_safe_slug(parts[1])}"
    raise ValueError(f"Unsupported scope_kind {scope_kind!r}")


def _beat_raw_duration(beat: Beat) -> float:
    if beat.type in ("a_roll", "b_roll"):
        if beat.in_s is None or beat.out_s is None:
            raise ValueError(f"Beat {beat.id!r} ({beat.type}) missing 'in' or 'out'")
        if beat.speed <= 0:
            raise ValueError(f"Beat {beat.id!r} speed must be > 0 (got {beat.speed})")
        raw = (beat.out_s - beat.in_s) / beat.speed
    elif beat.type in ("still", "outro_card"):
        if beat.duration is None or beat.duration <= 0:
            raise ValueError(f"Beat {beat.id!r} ({beat.type}) duration must be > 0")
        raw = float(beat.duration)
    else:
        raise ValueError(f"Unknown beat type {beat.type!r} on beat {beat.id!r}")
    if raw <= 0:
        raise ValueError(f"Beat {beat.id!r} has non-positive duration {raw}")
    return raw


def _select_scope_segments(
    units: list[UnitTimeline],
    scope_kind: str,
    scope_value: str | None,
) -> list[tuple[UnitTimeline, Segment]]:
    if scope_kind not in VALID_SCOPES:
        raise ValueError(
            f"Invalid scope_kind {scope_kind!r}; expected one of {sorted(VALID_SCOPES)}"
        )

    if scope_kind == "full":
        selected: list[tuple[UnitTimeline, Segment]] = [
            (u, s) for u in units for s in u.segments
        ]
    elif scope_kind == "day":
        if not scope_value:
            raise ValueError("scope_kind='day' requires scope_value (unit_id)")
        matching = [u for u in units if u.unit_id == scope_value]
        if not matching:
            raise ValueError(f"Unit {scope_value!r} not found in film units")
        selected = [(u, s) for u in matching for s in u.segments]
    elif scope_kind == "segment":
        if not scope_value:
            raise ValueError("scope_kind='segment' requires scope_value (seg_id)")
        selected = [
            (u, s) for u in units for s in u.segments if s.id == scope_value
        ]
        if not selected:
            raise ValueError(f"Segment {scope_value!r} not found in film units")
    else:  # "range"
        if not scope_value or ".." not in scope_value:
            raise ValueError(
                f"scope_kind='range' requires 'UNIT_A..UNIT_B', got {scope_value!r}"
            )
        parts = scope_value.split("..")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(
                f"Invalid range {scope_value!r}; expected 'UNIT_A..UNIT_B'"
            )
        start_id, end_id = parts
        unit_ids = [u.unit_id for u in units]
        if start_id not in unit_ids:
            raise ValueError(f"Range start unit {start_id!r} not found")
        if end_id not in unit_ids:
            raise ValueError(f"Range end unit {end_id!r} not found")
        idx_a = unit_ids.index(start_id)
        idx_b = unit_ids.index(end_id)
        if idx_a > idx_b:
            raise ValueError(
                f"Range start {start_id!r} appears after end {end_id!r}"
            )
        selected = [
            (u, s) for u in units[idx_a : idx_b + 1] for s in u.segments
        ]

    if not selected:
        raise ValueError(f"Scope ({scope_kind!r}, {scope_value!r}) matched no segments")
    return selected


def _resolve_cutaway_frames(
    cw: Cutaway,
    beat_n_frames: int,
    prev_end_frame: int,
) -> tuple[int, int]:
    """Return beat-local integer [start_frame, end_frame) for a cutaway."""
    if isinstance(cw.dur, str):
        if cw.dur != "full":
            raise ValueError(f"Invalid cutaway dur {cw.dur!r}")
        return 0, beat_n_frames

    dur_f = float(cw.dur)
    if dur_f <= 0:
        raise ValueError(f"Cutaway dur must be > 0 (got {dur_f})")
    f_start = max(prev_end_frame, min(beat_n_frames, round(cw.at * paths.FPS_VAL)))
    f_end = max(f_start, min(beat_n_frames, round((cw.at + dur_f) * paths.FPS_VAL)))
    if f_start < beat_n_frames and f_end == f_start:
        f_end = min(beat_n_frames, f_start + 1)
    return f_start, f_end


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda item: (item[0], item[1]))
    merged: list[tuple[float, float]] = [ordered[0]]
    for start_s, end_s in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if start_s <= prev_e + EPS:
            merged[-1] = (prev_s, max(prev_e, end_s))
        else:
            merged.append((start_s, end_s))
    return merged


def _focus_x(own: float | None, editorial: EditorialClip | None) -> float:
    """Return a shot's horizontal framing: its own value, else the clip's, else the centre."""
    if own is not None:
        return own
    if editorial is not None and editorial.focus_x is not None:
        return editorial.focus_x
    return 0.5


def _compile_segment(
    unit: UnitTimeline,
    seg: Segment,
    scope_tl_start_frames: int,
    delivery_w: int,
    delivery_h: int,
    technical: dict[str, TechnicalClip],
    editorial: dict[str, EditorialClip],
) -> CompiledSegment:
    video_edl: list[VideoSlice] = []
    track_a: list[AudioSlice] = []
    track_b: list[AudioSlice] = []
    beats_meta: list[dict[str, Any]] = []

    beat_frames: list[tuple[Beat, int, int, int]] = []
    seg_frame_cursor = 0
    for beat in seg.beats:
        raw_dur = _beat_raw_duration(beat)
        n_frames, _ = snap_frames(raw_dur)
        beat_frames.append((beat, seg_frame_cursor, seg_frame_cursor + n_frames, n_frames))
        seg_frame_cursor += n_frames

    seg_n_frames = seg_frame_cursor
    seg_dur = seg_n_frames / paths.FPS_VAL
    seg_n_samples = round(seg_n_frames * SAMPLE_RATE / paths.FPS_VAL)
    beat_pos: dict[str, tuple[float, float]] = {}

    for beat, f_start, f_end, b_n_frames in beat_frames:
        p_start = f_start / paths.FPS_VAL
        p_end = f_end / paths.FPS_VAL
        b_dur = b_n_frames / paths.FPS_VAL
        beat_pos[beat.id] = (p_start, p_end)

        if beat.type in ("still", "outro_card"):
            video_edl.append(
                VideoSlice(
                    slice_id=f"{seg.id}_{beat.id}_v00",
                    beat_id=beat.id,
                    kind=beat.type,
                    clip_id=None,
                    rel_path=beat.source or "" if beat.type == "still" else "",
                    src_in=0.0,
                    src_out=b_dur,
                    speed=1.0,
                    n_frames=b_n_frames,
                    dur_s=b_dur,
                    tl_local_start=p_start,
                    tl_local_end=p_end,
                    width=delivery_w,
                    height=delivery_h,
                    is_hlg=False,
                    crop=None,
                    focus_x=_focus_x(beat.focus_x, None),
                    title=beat.title if beat.type == "outro_card" else None,
                    lines=list(beat.lines) if beat.type == "outro_card" else [],
                    note=beat.note,
                )
            )
            beats_meta.append(
                {
                    "beat_id": beat.id,
                    "type": beat.type,
                    "clip_id": None,
                    "p_start": p_start,
                    "p_end": p_end,
                    "n_frames": b_n_frames,
                    "dur_s": b_dur,
                    "src_in": 0.0,
                    "src_out": b_dur,
                    "speed": 1.0,
                    "a_start": None,
                    "a_end": None,
                    "audio_src_in": None,
                    "audio_src_out": None,
                    "j_cut_s": 0.0,
                    "l_cut_s": 0.0,
                    "suppress_subtitles": True,
                    "subtitle_ids": None,
                    "allow_speech_overlap": False,
                    "note": beat.note,
                }
            )
            continue

        if not beat.clip or beat.clip not in technical:
            raise ValueError(
                f"{unit.unit_id}/{seg.id}/{beat.id}: missing clip {beat.clip!r} in technical library"
            )
        tech = technical[beat.clip]
        ed = editorial.get(beat.clip)
        beat_crop = beat.crop if beat.crop is not None else (ed.crop if ed is not None else None)
        beat_focus = _focus_x(beat.focus_x, ed)
        assert beat.in_s is not None and beat.out_s is not None

        resolved_cutaways: list[tuple[int, Cutaway, int, int]] = []
        sorted_cws = sorted(
            enumerate(beat.cutaways),
            key=lambda pair: (0.0 if pair[1].dur == "full" else pair[1].at, pair[0]),
        )
        prev_cw_end = 0
        for cw_idx, cw in sorted_cws:
            cw_f0, cw_f1 = _resolve_cutaway_frames(cw, b_n_frames, prev_cw_end)
            if cw_f1 > cw_f0:
                resolved_cutaways.append((cw_idx, cw, cw_f0, cw_f1))
                prev_cw_end = cw_f1

        slice_seq = 0
        cursor = 0

        def _append_parent_slice(sub_f0: int, sub_f1: int) -> None:
            nonlocal slice_seq
            sub_n = sub_f1 - sub_f0
            if sub_n <= 0:
                return
            sub_dur = sub_n / paths.FPS_VAL
            dt0 = sub_f0 / paths.FPS_VAL
            dt1 = sub_f1 / paths.FPS_VAL
            src_in = beat.in_s + dt0 * beat.speed
            src_out = min(tech.src_dur, beat.in_s + dt1 * beat.speed)
            video_edl.append(
                VideoSlice(
                    slice_id=f"{seg.id}_{beat.id}_v{slice_seq:02d}",
                    beat_id=beat.id,
                    kind=beat.type,
                    clip_id=beat.clip,
                    rel_path=tech.rel_path,
                    src_in=src_in,
                    src_out=src_out,
                    speed=beat.speed,
                    n_frames=sub_n,
                    dur_s=sub_dur,
                    tl_local_start=(f_start + sub_f0) / paths.FPS_VAL,
                    tl_local_end=(f_start + sub_f1) / paths.FPS_VAL,
                    width=tech.width,
                    height=tech.height,
                    is_hlg=tech.is_hlg,
                    crop=beat_crop,
                    focus_x=beat_focus,
                    stabilize=beat.stabilize,
                    note=beat.note,
                )
            )
            slice_seq += 1

        for cw_idx, cw, cw_f0, cw_f1 in resolved_cutaways:
            if cw_f0 > cursor:
                _append_parent_slice(cursor, cw_f0)

            if cw.clip not in technical:
                raise ValueError(
                    f"{unit.unit_id}/{seg.id}/{beat.id}/cutaway[{cw_idx}]: "
                    f"missing clip {cw.clip!r} in technical library"
                )
            cw_tech = technical[cw.clip]
            cw_ed = editorial.get(cw.clip)
            cw_crop = (
                cw.crop
                if cw.crop is not None
                else (cw_ed.crop if cw_ed is not None else None)
            )
            cw_n = cw_f1 - cw_f0
            cw_dur_snapped = cw_n / paths.FPS_VAL
            cw_tl_start = (f_start + cw_f0) / paths.FPS_VAL
            cw_tl_end = (f_start + cw_f1) / paths.FPS_VAL
            cw_src_out = min(cw_tech.src_dur, cw.in_s + cw_dur_snapped * cw.speed)

            video_edl.append(
                VideoSlice(
                    slice_id=f"{seg.id}_{beat.id}_v{slice_seq:02d}",
                    beat_id=beat.id,
                    kind="cutaway",
                    clip_id=cw.clip,
                    rel_path=cw_tech.rel_path,
                    src_in=cw.in_s,
                    src_out=cw_src_out,
                    speed=cw.speed,
                    n_frames=cw_n,
                    dur_s=cw_dur_snapped,
                    tl_local_start=cw_tl_start,
                    tl_local_end=cw_tl_end,
                    width=cw_tech.width,
                    height=cw_tech.height,
                    is_hlg=cw_tech.is_hlg,
                    crop=cw_crop,
                    focus_x=_focus_x(cw.focus_x, cw_ed),
                    stabilize=cw.stabilize,
                )
            )
            slice_seq += 1
            cursor = cw_f1

            if cw.ambience_db is not None:
                cw_audio_in = cw.audio_in if cw.audio_in is not None else cw.in_s
                cw_audio_out = min(cw_tech.src_dur, cw_audio_in + cw_dur_snapped)
                cw_start_sample = round(cw_tl_start * SAMPLE_RATE)
                cw_end_sample = min(seg_n_samples, round(cw_tl_end * SAMPLE_RATE))
                track_b.append(
                    AudioSlice(
                        audio_id=f"{seg.id}_{beat.id}_cw{cw_idx}_b",
                        beat_id=beat.id,
                        track="B",
                        kind="cutaway",
                        clip_id=cw.clip,
                        rel_path=cw_tech.rel_path,
                        src_in=cw_audio_in,
                        src_out=cw_audio_out,
                        tl_local_start=cw_tl_start,
                        tl_local_end=cw_tl_end,
                        start_sample=cw_start_sample,
                        n_samples=max(1, cw_end_sample - cw_start_sample),
                        gain_db=float(cw.ambience_db),
                        is_slowmo_1x=abs(cw.speed - 1.0) > 1e-3,
                    )
                )

        if cursor < b_n_frames:
            _append_parent_slice(cursor, b_n_frames)

        a_start = max(0.0, p_start - beat.j_cut_s)
        a_end = min(seg_dur, p_end + beat.l_cut_s)
        base_audio_in = beat.audio_in if beat.audio_in is not None else beat.in_s
        audio_src_in = max(0.0, base_audio_in - beat.j_cut_s)
        audio_src_out = min(tech.src_dur, audio_src_in + (a_end - a_start))
        a_start_sample = round(a_start * SAMPLE_RATE)
        a_end_sample = min(seg_n_samples, round(a_end * SAMPLE_RATE))
        a_n_samples = max(1, a_end_sample - a_start_sample)
        is_slowmo_1x = abs(beat.speed - 1.0) > 1e-3

        if beat.type == "a_roll" and beat.audio_gain_db is not None:
            track_a.append(
                AudioSlice(
                    audio_id=f"{seg.id}_{beat.id}_a",
                    beat_id=beat.id,
                    track="A",
                    kind="speech",
                    clip_id=beat.clip,
                    rel_path=tech.rel_path,
                    src_in=audio_src_in,
                    src_out=audio_src_out,
                    tl_local_start=a_start,
                    tl_local_end=a_end,
                    start_sample=a_start_sample,
                    n_samples=a_n_samples,
                    gain_db=float(beat.audio_gain_db),
                    is_slowmo_1x=is_slowmo_1x,
                )
            )
        elif beat.type == "b_roll" and beat.audio_gain_db is not None:
            track_b.append(
                AudioSlice(
                    audio_id=f"{seg.id}_{beat.id}_b",
                    beat_id=beat.id,
                    track="B",
                    kind="ambience",
                    clip_id=beat.clip,
                    rel_path=tech.rel_path,
                    src_in=audio_src_in,
                    src_out=audio_src_out,
                    tl_local_start=a_start,
                    tl_local_end=a_end,
                    start_sample=a_start_sample,
                    n_samples=a_n_samples,
                    gain_db=float(beat.audio_gain_db),
                    is_slowmo_1x=is_slowmo_1x,
                )
            )

        beats_meta.append(
            {
                "beat_id": beat.id,
                "type": beat.type,
                "clip_id": beat.clip,
                "p_start": p_start,
                "p_end": p_end,
                "n_frames": b_n_frames,
                "dur_s": b_dur,
                "src_in": beat.in_s,
                "src_out": beat.out_s,
                "speed": beat.speed,
                "a_start": a_start,
                "a_end": a_end,
                "audio_src_in": audio_src_in,
                "audio_src_out": audio_src_out,
                "j_cut_s": beat.j_cut_s,
                "l_cut_s": beat.l_cut_s,
                "suppress_subtitles": beat.suppress_subtitles,
                "subtitle_ids": (
                    list(beat.subtitle_ids) if beat.subtitle_ids is not None else None
                ),
                "allow_speech_overlap": beat.allow_speech_overlap,
                "note": beat.note,
            }
        )

    track_a.sort(key=lambda sl: (sl.tl_local_start, sl.tl_local_end, sl.audio_id))
    track_b.sort(key=lambda sl: (sl.tl_local_start, sl.tl_local_end, sl.audio_id))

    duck_windows: list[DuckWindow] = []
    for b_sl in track_b:
        if b_sl.kind != "ambience":
            continue
        overlaps: list[tuple[float, float]] = []
        for a_sl in track_a:
            ov_s = max(b_sl.tl_local_start, a_sl.tl_local_start)
            ov_e = min(b_sl.tl_local_end, a_sl.tl_local_end)
            if ov_e - ov_s > EPS:
                overlaps.append((ov_s, ov_e))
        for ov_s, ov_e in _merge_intervals(overlaps):
            duck_windows.append(
                DuckWindow(
                    audio_id=b_sl.audio_id,
                    start_s=ov_s,
                    end_s=ov_e,
                    duck_db=DEFAULT_DUCK_DB,
                    ramp_s=DEFAULT_DUCK_RAMP_S,
                )
            )

    crossfade_pairs: list[CrossfadePair] = []
    for i in range(len(track_b)):
        s1 = track_b[i]
        for j in range(i + 1, len(track_b)):
            s2 = track_b[j]
            if s2.tl_local_start >= s1.tl_local_end - EPS:
                break
            ov_s = max(s1.tl_local_start, s2.tl_local_start)
            ov_e = min(s1.tl_local_end, s2.tl_local_end)
            if ov_e - ov_s > EPS:
                crossfade_pairs.append(
                    CrossfadePair(
                        outgoing_audio_id=s1.audio_id,
                        incoming_audio_id=s2.audio_id,
                        start_s=ov_s,
                        end_s=ov_e,
                        curve="qsin",
                    )
                )

    overlays: list[ProjectedOverlay] = []
    for ov in seg.overlays:
        if ov.beat not in beat_pos:
            raise ValueError(
                f"{unit.unit_id}/{seg.id}: overlay {ov.id!r} references missing beat {ov.beat!r}"
            )
        ov_start = beat_pos[ov.beat][0] + ov.offset_s
        ov_end = ov_start + ov.duration
        is_day_card = ov.type == "day_card"
        overlays.append(
            ProjectedOverlay(
                id=ov.id,
                type=ov.type,
                local_start=ov_start,
                local_end=ov_end,
                webm_filename=f"{ov.id}.webm",
                label=ov.label,
                title=ov.title,
                subtitle=ov.subtitle,
                day_number=unit.day_number if is_day_card else None,
                date=unit.date if is_day_card else None,
                stage_from=unit.stage_from if is_day_card else None,
                stage_to=unit.stage_to if is_day_card else None,
            )
        )

    if unit.day_card is not None and unit.day_card.segment == seg.id:
        dc = unit.day_card
        if dc.beat not in beat_pos:
            raise ValueError(
                f"{unit.unit_id}/{seg.id}: day_card references missing beat {dc.beat!r}"
            )
        dc_id = f"day{unit.day_number}" if unit.day_number is not None else unit.unit_id
        dc_start = beat_pos[dc.beat][0] + dc.offset_s
        dc_end = dc_start + dc.duration
        overlays.append(
            ProjectedOverlay(
                id=dc_id,
                type="day_card",
                local_start=dc_start,
                local_end=dc_end,
                webm_filename=f"{dc_id}.webm",
                day_number=unit.day_number,
                date=unit.date,
                stage_from=unit.stage_from,
                stage_to=unit.stage_to,
            )
        )

    overlays.sort(key=lambda item: (item.local_start, item.local_end, item.id))

    seg_tl_start = scope_tl_start_frames / paths.FPS_VAL
    seg_tl_end = (scope_tl_start_frames + seg_n_frames) / paths.FPS_VAL

    return CompiledSegment(
        seg_id=seg.id,
        unit_id=unit.unit_id,
        unit_kind=unit.kind,
        title=seg.title,
        day_number=unit.day_number,
        tl_start=seg_tl_start,
        tl_end=seg_tl_end,
        n_frames=seg_n_frames,
        dur_s=seg_dur,
        n_samples=seg_n_samples,
        fade_in_v=seg.fade_in_v,
        fade_out_v=seg.fade_out_v,
        fade_in_dur_s=seg.fade_in_dur_s,
        fade_out_dur_s=seg.fade_out_dur_s,
        video_edl=video_edl,
        track_a=track_a,
        track_b=track_b,
        duck_windows=duck_windows,
        crossfade_pairs=crossfade_pairs,
        overlays=overlays,
        subtitles=[],
        beats_meta=beats_meta,
    )


def _compute_full_timeline_positions(
    units: list[UnitTimeline],
) -> tuple[dict[tuple[str, str], tuple[float, float]], dict[str, tuple[float, float]]]:
    """Return full-film (tl_start, tl_end) for every (seg_id, beat_id) and seg_id."""
    global_beats: dict[tuple[str, str], tuple[float, float]] = {}
    global_segs: dict[str, tuple[float, float]] = {}
    frame_cursor = 0

    for unit in units:
        for seg in unit.segments:
            seg_f_start = frame_cursor
            for beat in seg.beats:
                raw_dur = _beat_raw_duration(beat)
                b_frames, _ = snap_frames(raw_dur)
                b_start = frame_cursor / paths.FPS_VAL
                frame_cursor += b_frames
                b_end = frame_cursor / paths.FPS_VAL
                global_beats[(seg.id, beat.id)] = (b_start, b_end)
            global_segs[seg.id] = (
                seg_f_start / paths.FPS_VAL,
                frame_cursor / paths.FPS_VAL,
            )

    return global_beats, global_segs


def _clip_music_cues(
    film: FilmManifest,
    global_beats: dict[tuple[str, str], tuple[float, float]],
    scope_start: float,
    scope_end: float,
    outro_in_scope: bool,
) -> list[ClippedMusicCue]:
    clipped: list[ClippedMusicCue] = []
    for cue in film.music_cues:
        start_key = (cue.start_anchor.segment, cue.start_anchor.beat)
        end_key = (cue.end_anchor.segment, cue.end_anchor.beat)
        if start_key not in global_beats:
            raise ValueError(
                f"music_cue {cue.id!r}: start_anchor references missing {start_key!r}"
            )
        if end_key not in global_beats:
            raise ValueError(
                f"music_cue {cue.id!r}: end_anchor references missing {end_key!r}"
            )

        sb_s, sb_e = global_beats[start_key]
        if cue.start_anchor.edge == "start":
            cue_start = sb_s + cue.start_anchor.offset_s
        elif cue.start_anchor.edge == "end":
            cue_start = sb_e + cue.start_anchor.offset_s
        else:
            raise ValueError(
                f"music_cue {cue.id!r}: invalid start_anchor edge {cue.start_anchor.edge!r}"
            )

        eb_s, eb_e = global_beats[end_key]
        if cue.end_anchor.edge == "start":
            cue_end = eb_s + cue.end_anchor.offset_s
        elif cue.end_anchor.edge == "end":
            cue_end = eb_e + cue.end_anchor.offset_s
        else:
            raise ValueError(
                f"music_cue {cue.id!r}: invalid end_anchor edge {cue.end_anchor.edge!r}"
            )

        ov_start = max(cue_start, scope_start)
        ov_end = min(cue_end, scope_end)
        if ov_end - ov_start <= EPS:
            continue

        clipped_start = cue_start < scope_start - EPS
        clipped_end = cue_end > scope_end + EPS
        advanced_offset = cue.start_offset_s + max(0.0, scope_start - cue_start)

        clipped.append(
            ClippedMusicCue(
                id=cue.id,
                label=cue.label,
                file=cue.file,
                credit=cue.credit,
                scope_start_s=ov_start - scope_start,
                scope_end_s=ov_end - scope_start,
                start_offset_s=advanced_offset,
                fade_in_s=cue.fade_in_s,
                fade_out_s=cue.fade_out_s,
                base_gain_db=cue.base_gain_db,
                duck_gain_db=cue.duck_gain_db,
                ambience_duck_db=cue.ambience_duck_db,
                outro_swell_db=cue.outro_swell_db,
                clipped_start=clipped_start,
                clipped_end=clipped_end,
                outro_in_scope=outro_in_scope,
            )
        )

    return clipped


def _build_unit_starts(
    units_by_id: dict[str, UnitTimeline],
    compiled_segments: list[CompiledSegment],
) -> list[dict[str, Any]]:
    unit_starts: list[dict[str, Any]] = []
    seen_order: list[str] = []
    grouped: dict[str, list[CompiledSegment]] = {}
    for seg in compiled_segments:
        if seg.unit_id not in grouped:
            seen_order.append(seg.unit_id)
            grouped[seg.unit_id] = []
        grouped[seg.unit_id].append(seg)

    for uid in seen_order:
        unit = units_by_id[uid]
        segs = grouped[uid]
        tl_start = segs[0].tl_start
        tl_end = segs[-1].tl_end
        unit_starts.append(
            {
                "unit_id": unit.unit_id,
                "kind": unit.kind,
                "day_number": unit.day_number,
                "date": unit.date,
                "stage_from": unit.stage_from,
                "stage_to": unit.stage_to,
                "tl_start": tl_start,
                "tl_end": tl_end,
                "dur_s": tl_end - tl_start,
                "n_frames": sum(s.n_frames for s in segs),
            }
        )
    return unit_starts


def compile_plan(
    film: FilmManifest,
    units: list[UnitTimeline],
    library: tuple,
    scope_kind: str,
    scope_value: str | None = None,
    *,
    save: bool = True,
    plans_dir: Path | str | None = None,
) -> CompiledPlan:
    """Compile a film scope into a frame-snapped deterministic CompiledPlan."""
    if len(library) != 3:
        raise ValueError(
            f"Expected 3-tuple library (technical, editorial, subtitles), got {len(library)}"
        )
    technical: dict[str, TechnicalClip] = library[0]
    editorial: dict[str, EditorialClip] = library[1]

    scope_slug = _make_scope_slug(scope_kind, scope_value)
    selected = _select_scope_segments(units, scope_kind, scope_value)
    global_beats, global_segs = _compute_full_timeline_positions(units)

    compiled_segments: list[CompiledSegment] = []
    scope_frame_cursor = 0
    for unit, seg in selected:
        c_seg = _compile_segment(
            unit=unit,
            seg=seg,
            scope_tl_start_frames=scope_frame_cursor,
            delivery_w=film.delivery.width,
            delivery_h=film.delivery.height,
            technical=technical,
            editorial=editorial,
        )
        compiled_segments.append(c_seg)
        scope_frame_cursor += c_seg.n_frames

    scope_start = global_segs[selected[0][1].id][0]
    scope_end = global_segs[selected[-1][1].id][1]
    outro_in_scope = any(
        seg.unit_kind == "outro" or seg.unit_id == "outro"
        for seg in compiled_segments
    )
    music_cues = _clip_music_cues(
        film=film,
        global_beats=global_beats,
        scope_start=scope_start,
        scope_end=scope_end,
        outro_in_scope=outro_in_scope,
    )

    total_n_frames = scope_frame_cursor
    total_dur_s = total_n_frames / paths.FPS_VAL
    total_samples = sum(seg.n_samples for seg in compiled_segments)
    units_by_id = {u.unit_id: u for u in units}
    unit_starts = _build_unit_starts(units_by_id, compiled_segments)

    plan = CompiledPlan(
        schema_version=models.SCHEMA_VERSION,
        project=film.project,
        scope_kind=scope_kind,
        scope_value=scope_value,
        scope_slug=scope_slug,
        delivery=film.delivery,
        total_n_frames=total_n_frames,
        total_dur_s=total_dur_s,
        total_samples=total_samples,
        segments=compiled_segments,
        music_cues=music_cues,
        unit_starts=unit_starts,
    )

    if save:
        target_dir = Path(plans_dir) if plans_dir is not None else paths.PLANS_CACHE_DIR
        models.save_compiled_plan(plan, target_dir / f"{scope_slug}.json")

    return plan
