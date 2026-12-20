"""Storyboard and YouTube description generator.

Generates editorial review markdown files from a CompiledPlan:
- `review/storyboard_full.md`: runtime budget, per-day breakdown, A/B-roll
  balance, music coverage & cue table, and global landmark checklist.
- `review/days/day01.md`..`dayNN.md` (plus any non-day unit present):
  per-segment 6-track ASCII A+B roll diagrams (V1, A1, A2, M, T, S) and beat
  tables with clip UIDs, trims, cutaways, J/L overhangs, and notes.
- `out/youtube_description.txt`: clickable MM:SS day chapters and CC-BY 4.0
  music attributions.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from . import paths
from .models import (
    ClippedMusicCue,
    CompiledPlan,
    CompiledSegment,
    FilmManifest,
    ProjectedOverlay,
    VideoSlice,
)

TRACK_WIDTH = 72
EPS = 1e-6


def fmt_mmss_int(sec: float) -> str:
    """Format seconds as integer MM:SS matching YouTube chapter timestamps."""
    total = max(0, round(sec))
    m = total // 60
    s = total % 60
    return f"{m:02d}:{s:02d}"


def fmt_mmss_dec(sec: float) -> str:
    """Format seconds as MM:SS.d for detailed timing tables."""
    sec = max(0.0, sec)
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:04.1f}"


def _md_escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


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


def _group_units(plan: CompiledPlan) -> list[dict[str, Any]]:
    """Return ordered unit summaries derived from plan.unit_starts and plan.segments."""
    segs_by_unit: dict[str, list[CompiledSegment]] = {}
    unit_order: list[str] = []
    for seg in plan.segments:
        if seg.unit_id not in segs_by_unit:
            segs_by_unit[seg.unit_id] = []
            unit_order.append(seg.unit_id)
        segs_by_unit[seg.unit_id].append(seg)

    starts_by_id = {
        str(entry["unit_id"]): entry
        for entry in plan.unit_starts
        if "unit_id" in entry
    }

    units: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in plan.unit_starts:
        uid = str(entry["unit_id"])
        seen.add(uid)
        segs = segs_by_unit.get(uid, [])
        units.append({**entry, "segments": segs})

    for uid in unit_order:
        if uid in seen:
            continue
        segs = segs_by_unit[uid]
        first = segs[0]
        last = segs[-1]
        entry = starts_by_id.get(uid, {})
        units.append(
            {
                "unit_id": uid,
                "kind": entry.get("kind", first.unit_kind),
                "day_number": entry.get("day_number", first.day_number),
                "date": entry.get("date"),
                "stage_from": entry.get("stage_from"),
                "stage_to": entry.get("stage_to"),
                "tl_start": first.tl_start,
                "tl_end": last.tl_end,
                "dur_s": last.tl_end - first.tl_start,
                "n_frames": sum(s.n_frames for s in segs),
                "segments": segs,
            }
        )
    return units


def _unit_label(unit: dict[str, Any]) -> str:
    day_num = unit.get("day_number")
    if unit.get("kind") == "day" and day_num is not None:
        return f"Day {day_num}"
    return str(unit.get("unit_id", ""))


def _unit_stage_title(unit: dict[str, Any]) -> str:
    stage_from = unit.get("stage_from")
    stage_to = unit.get("stage_to")
    date = unit.get("date")
    if stage_from and stage_to:
        base = f"{stage_from} → {stage_to}"
        return f"{base} ({date})" if date else base
    if stage_from or stage_to:
        base = str(stage_from or stage_to)
        return f"{base} ({date})" if date else base
    segs: list[CompiledSegment] = unit.get("segments", [])
    if segs:
        titles = [s.title for s in segs if s.title]
        if titles:
            return titles[0] if len(titles) == 1 else f"{titles[0]} (+{len(titles) - 1})"
    return str(unit.get("kind", unit.get("unit_id", "")))


def _unit_filename(unit: dict[str, Any]) -> str:
    day_num = unit.get("day_number")
    if unit.get("kind") == "day" and day_num is not None:
        return f"day{int(day_num):02d}.md"
    uid = str(unit.get("unit_id", "unit"))
    m = re.fullmatch(r"day0*(\d+)", uid)
    if m:
        return f"day{int(m.group(1)):02d}.md"
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", uid).strip("_") or "unit"
    return f"{safe}.md"


def _overlay_description(ov: ProjectedOverlay) -> str:
    if ov.type == "day_card" and ov.day_number is not None:
        stage = ""
        if ov.stage_from and ov.stage_to:
            stage = f"{ov.stage_from} → {ov.stage_to}"
        elif ov.stage_from or ov.stage_to:
            stage = str(ov.stage_from or ov.stage_to)
        parts = [f"Day {ov.day_number}"]
        if stage:
            parts.append(stage)
        if ov.date:
            parts.append(f"({ov.date})")
        return " ".join(parts)
    if ov.label:
        return ov.label
    if ov.title and ov.subtitle:
        return f"{ov.title} — {ov.subtitle}"
    if ov.title:
        return ov.title
    return ov.id


def _compute_ab_stats(plan: CompiledPlan) -> dict[str, float | int]:
    a_roll_pic_s = 0.0
    b_roll_pic_s = 0.0
    cutaway_pic_s = 0.0
    other_pic_s = 0.0
    cutaway_count = 0

    a_roll_spine_s = 0.0
    b_roll_spine_s = 0.0

    for seg in plan.segments:
        for vs in seg.video_edl:
            if vs.kind == "a_roll":
                a_roll_pic_s += vs.dur_s
            elif vs.kind == "b_roll":
                b_roll_pic_s += vs.dur_s
            elif vs.kind == "cutaway":
                cutaway_pic_s += vs.dur_s
                cutaway_count += 1
            else:
                other_pic_s += vs.dur_s

        for bm in seg.beats_meta:
            b_type = bm.get("type")
            b_dur = float(bm.get("dur_s", 0.0))
            if b_type == "a_roll":
                a_roll_spine_s += b_dur
            elif b_type == "b_roll":
                b_roll_spine_s += b_dur

    total = plan.total_dur_s
    b_total_pic_s = b_roll_pic_s + cutaway_pic_s
    ab_pic_total = a_roll_pic_s + b_total_pic_s

    return {
        "a_roll_pic_s": a_roll_pic_s,
        "b_roll_pic_s": b_roll_pic_s,
        "cutaway_pic_s": cutaway_pic_s,
        "b_total_pic_s": b_total_pic_s,
        "other_pic_s": other_pic_s,
        "cutaway_count": cutaway_count,
        "a_pct_total": (a_roll_pic_s / total * 100.0) if total > 0 else 0.0,
        "b_pct_total": (b_total_pic_s / total * 100.0) if total > 0 else 0.0,
        "other_pct_total": (other_pic_s / total * 100.0) if total > 0 else 0.0,
        "a_pct_ab": (a_roll_pic_s / ab_pic_total * 100.0) if ab_pic_total > 0 else 0.0,
        "b_pct_ab": (b_total_pic_s / ab_pic_total * 100.0) if ab_pic_total > 0 else 0.0,
        "a_roll_spine_s": a_roll_spine_s,
        "b_roll_spine_s": b_roll_spine_s,
    }


def _compute_music_stats(plan: CompiledPlan) -> tuple[float, float]:
    intervals: list[tuple[float, float]] = []
    for cue in plan.music_cues:
        s = max(0.0, cue.scope_start_s)
        e = min(plan.total_dur_s, cue.scope_end_s)
        if e - s > EPS:
            intervals.append((s, e))
    merged = _merge_intervals(intervals)
    music_dur_s = sum(e - s for s, e in merged)
    pct = (music_dur_s / plan.total_dur_s * 100.0) if plan.total_dur_s > 0 else 0.0
    return music_dur_s, pct


def _build_full_storyboard(
    plan: CompiledPlan,
    units: list[dict[str, Any]],
    film: FilmManifest | None = None,
) -> str:
    total_min = plan.total_dur_s / 60.0
    # Same rule as validator.py: a target applies only when film.json gives [min, max].
    if film is not None and len(film.target_runtime_min) == 2:
        target_lo, target_hi = float(film.target_runtime_min[0]), float(film.target_runtime_min[1])
        if target_lo <= total_min <= target_hi:
            budget_status = "on target"
        elif total_min < target_lo:
            budget_status = f"{target_lo - total_min:.1f} min under target"
        else:
            budget_status = f"{total_min - target_hi:.1f} min over target"
        target_line = f"- **Target range**: `{target_lo:g}–{target_hi:g} min` ({budget_status})"
    else:
        target_line = "- **Target range**: not set (`target_runtime_min` in film.json)"

    ab = _compute_ab_stats(plan)
    music_dur_s, music_pct = _compute_music_stats(plan)

    lines: list[str] = [
        f"# Storyboard Overview — {plan.project}",
        "",
        f"- **Scope**: `{plan.scope_kind}`"
        + (f" (`{plan.scope_value}`)" if plan.scope_value else "")
        + f" · slug `{plan.scope_slug}`",
        f"- **Total runtime**: **{fmt_mmss_int(plan.total_dur_s)}** "
        f"({total_min:.2f} min, {plan.total_dur_s:.2f}s, {plan.total_n_frames} frames @ {plan.delivery.fps})",
        target_line,
        "",
        "## Per-Day Runtime Budget",
        "",
        "| Unit | Stage / Title | Start MM:SS | Duration | Segments | Beats | Cutaways | Subtitles |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    tot_segs = 0
    tot_beats = 0
    tot_cutaways = 0
    tot_subs = 0

    for unit in units:
        segs: list[CompiledSegment] = unit.get("segments", [])
        n_segs = len(segs)
        n_beats = sum(len(s.beats_meta) for s in segs)
        n_cw = sum(1 for s in segs for vs in s.video_edl if vs.kind == "cutaway")
        n_subs = sum(len(s.subtitles) for s in segs)
        tot_segs += n_segs
        tot_beats += n_beats
        tot_cutaways += n_cw
        tot_subs += n_subs

        u_fname = _unit_filename(unit)
        u_lbl = _unit_label(unit)
        stage_title = _md_escape(_unit_stage_title(unit))
        lines.append(
            f"| [{u_lbl}](days/{u_fname}) | {stage_title} | "
            f"{fmt_mmss_int(float(unit['tl_start']))} | "
            f"{fmt_mmss_int(float(unit['dur_s']))} ({float(unit['dur_s']):.1f}s) | "
            f"{n_segs} | {n_beats} | {n_cw} | {n_subs} |"
        )

    lines.append(
        f"| **Total** | | **00:00** | **{fmt_mmss_int(plan.total_dur_s)}** "
        f"({plan.total_dur_s:.1f}s) | **{tot_segs}** | **{tot_beats}** | "
        f"**{tot_cutaways}** | **{tot_subs}** |"
    )

    lines += [
        "",
        "## A-Roll vs. B-Roll Balance",
        "",
        f"- **Picture (`V1`) A-roll**: {ab['a_pct_total']:.1f}% of total "
        f"({ab['a_pct_ab']:.1f}% of A+B picture, {ab['a_roll_pic_s']:.1f}s)",
        f"- **Picture (`V1`) B-roll (standalone + cutaways)**: {ab['b_pct_total']:.1f}% of total "
        f"({ab['b_pct_ab']:.1f}% of A+B picture, {ab['b_total_pic_s']:.1f}s = "
        f"{ab['b_roll_pic_s']:.1f}s standalone + {ab['cutaway_pic_s']:.1f}s cutaways)",
        f"- **Cutaways**: {ab['cutaway_count']} cutaways ({ab['cutaway_pic_s']:.1f}s)",
    ]
    if ab["other_pic_s"] > EPS:
        lines.append(
            f"- **Stills / Title Cards**: {ab['other_pct_total']:.1f}% of total ({ab['other_pic_s']:.1f}s)"
        )
    lines.append(
        f"- **Spine beats (before cutaway picture replacement)**: "
        f"A-roll {ab['a_roll_spine_s']:.1f}s · B-roll {ab['b_roll_spine_s']:.1f}s"
    )

    lines += [
        "",
        "## Music Coverage",
        "",
        f"- **Music coverage**: **{music_pct:.1f}%** ({fmt_mmss_int(music_dur_s)} / "
        f"{fmt_mmss_int(plan.total_dur_s)}, {music_dur_s:.1f}s across {len(plan.music_cues)} cue(s))",
        "",
    ]

    if plan.music_cues:
        lines += [
            "| Cue ID | Label | Start | End | Duration | Source Offset | Fades (in/out) | Gains (base/duck/amb) | Flags |",
            "|---|---|---:|---:|---:|---:|---|---|---|",
        ]
        for cue in plan.music_cues:
            dur = max(0.0, cue.scope_end_s - cue.scope_start_s)
            flags: list[str] = []
            if cue.clipped_start:
                flags.append("clipped_start")
            if cue.clipped_end:
                flags.append("clipped_end")
            if cue.outro_in_scope and cue.outro_swell_db is not None:
                flags.append(f"outro_swell={cue.outro_swell_db:+.1f}dB")
            flag_str = ", ".join(flags) if flags else "—"
            lines.append(
                f"| `{cue.id}` | {_md_escape(cue.label)} | "
                f"{fmt_mmss_int(cue.scope_start_s)} ({cue.scope_start_s:.1f}s) | "
                f"{fmt_mmss_int(cue.scope_end_s)} ({cue.scope_end_s:.1f}s) | "
                f"{dur:.1f}s | {cue.start_offset_s:.1f}s | "
                f"{cue.fade_in_s:.1f}s / {cue.fade_out_s:.1f}s | "
                f"{cue.base_gain_db:+.1f} / {cue.duck_gain_db:+.1f} / {cue.ambience_duck_db:+.1f} dB | "
                f"{flag_str} |"
            )
    else:
        lines.append("*No music cues in this scope.*")

    lines += [
        "",
        "## Landmark & Title Checklist",
        "",
    ]

    checklist_rows: list[str] = []
    for seg in plan.segments:
        for ov in sorted(seg.overlays, key=lambda o: (o.local_start, o.local_end, o.id)):
            tl_s = seg.tl_start + ov.local_start
            tl_e = seg.tl_start + ov.local_end
            desc = _overlay_description(ov)
            checklist_rows.append(
                f"- [ ] `{fmt_mmss_int(tl_s)}` ({tl_s:.1f}s–{tl_e:.1f}s) "
                f"[{ov.type}] **{desc}** (`{ov.id}`, `{seg.unit_id}/{seg.seg_id}`)"
            )
        for vs in seg.video_edl:
            if vs.kind == "outro_card":
                tl_s = seg.tl_start + vs.tl_local_start
                tl_e = seg.tl_start + vs.tl_local_end
                title_txt = vs.title or "Outro Card"
                checklist_rows.append(
                    f"- [ ] `{fmt_mmss_int(tl_s)}` ({tl_s:.1f}s–{tl_e:.1f}s) "
                    f"[outro_card] **{title_txt}** (`{vs.beat_id}`, `{seg.unit_id}/{seg.seg_id}`)"
                )

    if checklist_rows:
        lines.extend(checklist_rows)
    else:
        lines.append("*No overlays or landmarks in this scope.*")

    return "\n".join(lines) + "\n"


def _paint_span(
    buf: list[str],
    t0: float,
    t1: float,
    seg_dur: float,
    label: str,
    fill: str,
    *,
    brackets: bool = True,
) -> None:
    if seg_dur <= 0:
        return
    t0 = max(0.0, t0)
    t1 = min(seg_dur, t1)
    if t1 - t0 <= EPS:
        return
    width = len(buf)
    c0 = min(width - 1, max(0, round(t0 / seg_dur * width)))
    c1 = min(width, max(c0 + 1, round(t1 / seg_dur * width)))
    span = c1 - c0
    if span <= 0:
        return
    if not brackets:
        for idx in range(c0, c1):
            buf[idx] = fill
        if label and span >= 3:
            text = label[:span]
            for offset, ch in enumerate(text):
                buf[c0 + offset] = ch
        return

    if span == 1:
        buf[c0] = fill
        return
    if span == 2:
        buf[c0] = "["
        buf[c0 + 1] = "]"
        return

    buf[c0] = "["
    buf[c1 - 1] = "]"
    inner = span - 2
    for idx in range(c0 + 1, c1 - 1):
        buf[idx] = fill
    if label and inner >= 1:
        text = label[:inner]
        for offset, ch in enumerate(text):
            buf[c0 + 1 + offset] = ch


def _paint_overlay_chars(
    buf: list[str],
    t0: float,
    t1: float,
    seg_dur: float,
    marker: str,
) -> None:
    if seg_dur <= 0:
        return
    t0 = max(0.0, t0)
    t1 = min(seg_dur, t1)
    if t1 - t0 <= EPS:
        return
    width = len(buf)
    c0 = min(width - 1, max(0, round(t0 / seg_dur * width)))
    c1 = min(width, max(c0 + 1, round(t1 / seg_dur * width)))
    for idx in range(c0, c1):
        if buf[idx] not in ("[", "]"):
            buf[idx] = marker


def _render_time_ruler(seg_dur: float, width: int = TRACK_WIDTH) -> tuple[str, str]:
    header = [" "] * width
    start_lbl = "0.0s"
    end_lbl = f"{seg_dur:.1f}s"
    for i, ch in enumerate(start_lbl):
        if i < width:
            header[i] = ch
    end_pos = max(len(start_lbl) + 1, width - len(end_lbl))
    for i, ch in enumerate(end_lbl):
        if end_pos + i < width:
            header[end_pos + i] = ch

    ruler = ["-"] * width
    step = max(1, width // 8)
    for idx in range(0, width, step):
        ruler[idx] = "+"
    ruler[0] = "|"
    ruler[-1] = "|"
    return "".join(header), "".join(ruler)


def _render_segment_diagram(
    seg: CompiledSegment,
    music_cues: list[ClippedMusicCue],
    width: int = TRACK_WIDTH,
) -> list[str]:
    dur = seg.dur_s
    beats_by_id = {str(b["beat_id"]): b for b in seg.beats_meta}

    v1 = [" "] * width
    a1 = [" "] * width
    a2 = [" "] * width
    m_track = [" "] * width
    t_track = [" "] * width
    s_track = [" "] * width

    for vs in seg.video_edl:
        if vs.kind == "cutaway":
            lbl = f"cw:{vs.clip_id or ''}"
            fill = "~"
        elif vs.kind in ("still", "outro_card"):
            lbl = vs.kind
            fill = "="
        else:
            lbl = vs.clip_id or vs.beat_id
            fill = "-"
        _paint_span(v1, vs.tl_local_start, vs.tl_local_end, dur, lbl, fill)

    for sl in seg.track_a:
        bm = beats_by_id.get(sl.beat_id)
        if bm is not None:
            p_start = float(bm["p_start"])
            p_end = float(bm["p_end"])
            if sl.tl_local_start < p_start - EPS:
                _paint_span(
                    a1, sl.tl_local_start, p_start, dur, "", "<", brackets=False
                )
            core_s = max(sl.tl_local_start, p_start)
            core_e = min(sl.tl_local_end, p_end)
            if core_e - core_s > EPS:
                _paint_span(a1, core_s, core_e, dur, sl.clip_id, "=")
            if sl.tl_local_end > p_end + EPS:
                _paint_span(
                    a1, p_end, sl.tl_local_end, dur, "", ">", brackets=False
                )
        else:
            _paint_span(a1, sl.tl_local_start, sl.tl_local_end, dur, sl.clip_id, "=")

    for sl in seg.track_b:
        fill = "~" if sl.kind == "cutaway" else "-"
        _paint_span(a2, sl.tl_local_start, sl.tl_local_end, dur, sl.clip_id, fill)
    for dw in seg.duck_windows:
        _paint_overlay_chars(a2, dw.start_s, dw.end_s, dur, "v")
    for xf in seg.crossfade_pairs:
        _paint_overlay_chars(a2, xf.start_s, xf.end_s, dur, "X")

    active_music: list[str] = []
    for cue in music_cues:
        ov_s = max(0.0, cue.scope_start_s - seg.tl_start)
        ov_e = min(dur, cue.scope_end_s - seg.tl_start)
        if ov_e - ov_s > EPS:
            _paint_span(m_track, ov_s, ov_e, dur, cue.id, "=")
            active_music.append(f"`{cue.id}` ({ov_s:.1f}–{ov_e:.1f}s)")

    active_titles: list[str] = []
    for ov in seg.overlays:
        lbl = ov.label or ov.title or ov.id
        _paint_span(t_track, ov.local_start, ov.local_end, dur, lbl, "=")
        active_titles.append(
            f"`{ov.id}` [{ov.type}] {_overlay_description(ov)} ({ov.local_start:.1f}–{ov.local_end:.1f}s)"
        )

    for sub in seg.subtitles:
        _paint_span(s_track, sub.local_start, sub.local_end, dur, sub.cue_id, "=")

    t_hdr, t_ruler = _render_time_ruler(dur, width)
    out = [
        "```text",
        f"t   {t_hdr}",
        f"    {t_ruler}",
        f"V1  |{''.join(v1)}|  picture (- A/B, ~ cutaway, = card)",
        f"A1  |{''.join(a1)}|  speech (= core, < J-cut, > L-cut)",
        f"A2  |{''.join(a2)}|  ambience (- B-roll, ~ cw, v duck, X xfade)",
        f"M   |{''.join(m_track)}|  music",
        f"T   |{''.join(t_track)}|  titles / overlays",
        f"S   |{''.join(s_track)}|  captions ({len(seg.subtitles)} cues)",
        "```",
    ]
    if active_music:
        out.append(f"- **Music**: {', '.join(active_music)}")
    if active_titles:
        out.append(f"- **Titles**: {'; '.join(active_titles)}")
    return out


def _build_unit_markdown(
    unit: dict[str, Any],
    music_cues: list[ClippedMusicCue],
) -> str:
    segs: list[CompiledSegment] = unit.get("segments", [])
    u_lbl = _unit_label(unit)
    stage_title = _unit_stage_title(unit)
    tl_start = float(unit["tl_start"])
    tl_end = float(unit["tl_end"])
    dur_s = float(unit["dur_s"])
    n_beats = sum(len(s.beats_meta) for s in segs)
    n_cw = sum(1 for s in segs for vs in s.video_edl if vs.kind == "cutaway")
    n_subs = sum(len(s.subtitles) for s in segs)

    lines: list[str] = [
        f"# {u_lbl}: {stage_title}",
        "",
        f"- **Unit ID**: `{unit['unit_id']}` (`{unit.get('kind', '')}`)",
        f"- **Timeline**: `{fmt_mmss_int(tl_start)}`–`{fmt_mmss_int(tl_end)}` "
        f"({tl_start:.2f}s–{tl_end:.2f}s, duration **{fmt_mmss_int(dur_s)}** / {dur_s:.2f}s)",
        f"- **Counts**: {len(segs)} segment(s), {n_beats} beat(s), {n_cw} cutaway(s), {n_subs} subtitle cue(s)",
    ]

    for seg in segs:
        fade_flags = []
        if seg.fade_in_v:
            fade_flags.append("fade_in_v")
        if seg.fade_out_v:
            fade_flags.append("fade_out_v")
        fades_str = ", ".join(fade_flags) if fade_flags else "none"

        lines += [
            "",
            f"## `{seg.seg_id}` — {seg.title}",
            "",
            f"Timeline `{fmt_mmss_int(seg.tl_start)}`–`{fmt_mmss_int(seg.tl_end)}` "
            f"({seg.tl_start:.2f}s–{seg.tl_end:.2f}s) · Duration **{seg.dur_s:.2f}s** "
            f"({seg.n_frames} frames) · Fades: {fades_str}",
            "",
        ]
        lines.extend(_render_segment_diagram(seg, music_cues))

        cutaways_by_beat: dict[str, list[VideoSlice]] = {}
        slices_by_beat: dict[str, list[VideoSlice]] = {}
        for vs in seg.video_edl:
            slices_by_beat.setdefault(vs.beat_id, []).append(vs)
            if vs.kind == "cutaway":
                cutaways_by_beat.setdefault(vs.beat_id, []).append(vs)

        lines += [
            "",
            "| Beat | Role | Clip | Slot (local) | Trims (in–out) | Speed | Cutaways | J / L Overhangs | Notes |",
            "|---|---|---|---|---|---:|---|---|---|",
        ]

        for bm in seg.beats_meta:
            bid = str(bm["beat_id"])
            b_type = str(bm["type"])
            clip_id = bm.get("clip_id")
            if clip_id:
                clip_col = f"`{clip_id}`"
            else:
                v_slices = slices_by_beat.get(bid, [])
                rel = v_slices[0].rel_path if v_slices else ""
                clip_col = f"`{rel}`" if rel else "—"

            p_s = float(bm["p_start"])
            p_e = float(bm["p_end"])
            b_dur = float(bm["dur_s"])
            slot_col = f"{p_s:.2f}–{p_e:.2f}s ({b_dur:.2f}s)"

            src_in = float(bm.get("src_in", 0.0))
            src_out = float(bm.get("src_out", 0.0))
            trims_col = f"{src_in:.2f}–{src_out:.2f}s"

            speed = float(bm.get("speed", 1.0))
            speed_col = f"{speed:.2g}×"

            cws = cutaways_by_beat.get(bid, [])
            if cws:
                cw_parts = [
                    f"`{cw.clip_id}` ({cw.src_in:.2f}–{cw.src_out:.2f}s @ {cw.tl_local_start:.2f}–{cw.tl_local_end:.2f}s)"
                    for cw in cws
                ]
                cw_col = "; ".join(cw_parts)
            else:
                cw_col = "—"

            j_cut = float(bm.get("j_cut_s", 0.0))
            l_cut = float(bm.get("l_cut_s", 0.0))
            jl_parts: list[str] = []
            if j_cut > EPS:
                jl_parts.append(f"J -{j_cut:.2f}s")
            if l_cut > EPS:
                jl_parts.append(f"L +{l_cut:.2f}s")
            jl_col = ", ".join(jl_parts) if jl_parts else "—"

            note_parts: list[str] = []
            if bm.get("note"):
                note_parts.append(_md_escape(str(bm["note"])))
            if bm.get("suppress_subtitles") and b_type == "a_roll":
                note_parts.append("[subs suppressed]")
            elif bm.get("subtitle_ids") is not None:
                note_parts.append(f"[subs: {','.join(bm['subtitle_ids'])}]")
            if bm.get("allow_speech_overlap"):
                note_parts.append("[speech overlap allowed]")
            note_col = " ".join(note_parts) if note_parts else "—"

            lines.append(
                f"| `{bid}` | {b_type} | {clip_col} | {slot_col} | "
                f"{trims_col} | {speed_col} | {cw_col} | {jl_col} | {note_col} |"
            )

    return "\n".join(lines) + "\n"


def write_storyboards(
    plan: CompiledPlan,
    review_dir: Path | None = None,
    film: FilmManifest | None = None,
) -> list[Path]:
    """Write `storyboard_full.md` and per-unit `days/*.md` into `review_dir`."""
    review_root = Path(review_dir) if review_dir is not None else paths.REVIEW_DIR
    days_dir = review_root / "days"
    days_dir.mkdir(parents=True, exist_ok=True)

    units = _group_units(plan)
    written: list[Path] = []

    full_path = review_root / "storyboard_full.md"
    full_path.write_text(_build_full_storyboard(plan, units, film=film), encoding="utf-8")
    written.append(full_path)

    for unit in units:
        unit_path = days_dir / _unit_filename(unit)
        unit_path.write_text(
            _build_unit_markdown(unit, plan.music_cues),
            encoding="utf-8",
        )
        written.append(unit_path)

    return written


def _parse_credits_md(credits_path: Path) -> list[dict[str, Any]]:
    """Parse numbered music attribution blocks from assets/music/CREDITS.md."""
    if not credits_path.exists():
        return []
    text = credits_path.read_text(encoding="utf-8")
    entries: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        m_head = re.match(r"^\d+\.\s+\*\*(.+?)\*\*\s*$", line)
        if m_head:
            if current is not None:
                entries.append(current)
            current = {"header": m_head.group(1), "fields": []}
            continue
        if current is not None and line.startswith("- "):
            item = line[2:].strip()
            item_clean = re.sub(r"\*([^*]+)\*", r"\1", item)
            current["fields"].append(item_clean)

    if current is not None:
        entries.append(current)
    return entries


def _norm_tokens(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _match_credit_entry(
    cue: ClippedMusicCue,
    entries: list[dict[str, Any]],
) -> dict[str, Any] | None:
    cue_haystack = _norm_tokens(f"{cue.id} {cue.label} {cue.file} {cue.credit}")

    for entry in entries:
        for field in entry["fields"]:
            for quoted in re.findall(r'["\']([^"\']+)["\']', field):
                q_norm = _norm_tokens(quoted)
                if q_norm and q_norm in cue_haystack:
                    return entry

    m_cue = re.search(r"cue[_\s-]*(\d+)", f"{cue.id} {cue.label}", re.IGNORECASE)
    if m_cue:
        cue_num = m_cue.group(1)
        for entry in entries:
            if re.search(rf"\bcue\s*{cue_num}\b", entry["header"], re.IGNORECASE):
                return entry

    return None


def _format_cue_attribution(
    cue: ClippedMusicCue,
    credits_entries: list[dict[str, Any]],
) -> list[str]:
    matched = _match_credit_entry(cue, credits_entries)
    if matched is not None and matched["fields"]:
        out: list[str] = []
        has_cc_by = False
        for field in matched["fields"]:
            if ":" in field:
                key, val = field.split(":", 1)
                key_l = key.strip().lower()
                val_s = val.strip()
                if key_l == "track":
                    out.append(val_s)
                else:
                    out.append(f"{key.strip()}: {val_s}")
            else:
                out.append(field)
            if "cc-by" in field.lower() or "creative commons attribution" in field.lower():
                has_cc_by = True
        if not has_cc_by:
            out.append(
                "License: Creative Commons Attribution 4.0 (https://creativecommons.org/licenses/by/4.0/)"
            )
        return out

    credit_line = cue.credit.strip() if cue.credit else cue.label
    if "cc-by" not in credit_line.lower() and "creative commons" not in credit_line.lower():
        credit_line = (
            f"{credit_line} — Creative Commons Attribution 4.0 "
            "(https://creativecommons.org/licenses/by/4.0/)"
        )
    return [credit_line]


def write_youtube_description(
    plan: CompiledPlan,
    out_path: Path | None = None,
    film: FilmManifest | None = None,
) -> Path:
    """Write YouTube description with exact MM:SS day chapters and CC-BY 4.0 credits."""
    target = Path(out_path) if out_path is not None else (paths.OUT_DIR / "youtube_description.txt")
    target.parent.mkdir(parents=True, exist_ok=True)

    if film is not None and film.youtube_intro:
        lines: list[str] = list(film.youtube_intro)
    else:
        lines = [f"{plan.project}", ""]

    if lines and lines[-1] != "":
        lines.append("")

    lines.extend([
        "Chapters:",
        "00:00 Intro",
    ])

    units = _group_units(plan)
    day_units = [
        u for u in units if u.get("kind") == "day" and u.get("day_number") is not None
    ]
    day_units.sort(key=lambda u: (int(u["day_number"]), float(u["tl_start"])))

    for du in day_units:
        t0 = float(du["tl_start"])
        day_num = int(du["day_number"])
        stage_from = du.get("stage_from") or ""
        stage_to = du.get("stage_to") or ""
        if stage_from and stage_to:
            stage_text = f"{stage_from} → {stage_to}"
        else:
            stage_text = stage_from or stage_to or str(du.get("unit_id", ""))
        lines.append(f"{fmt_mmss_int(t0)} Day {day_num}: {stage_text}")

    if plan.music_cues:
        credits_entries = _parse_credits_md(paths.MUSIC_DIR / "CREDITS.md")
        lines += ["", "Music (CC-BY 4.0):"]
        seen_blocks: set[tuple[str, ...]] = set()
        for cue in plan.music_cues:
            block = _format_cue_attribution(cue, credits_entries)
            key = tuple(block)
            if key in seen_blocks:
                continue
            seen_blocks.add(key)
            lines.extend(block)
            lines.append("")
        if lines[-1] == "":
            lines.pop()

    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target
