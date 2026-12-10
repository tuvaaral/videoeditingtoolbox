#!/usr/bin/env python3
"""Continuity and acoustic audit for timeline cuts, J/L-cuts, cutaways, and rendered MP4 audio.

Checks performed:
  1. Cutaway-to-B-roll same-clip gain/ambience mismatches
  2. Cutaways covering speech-free stretches of A-roll
  3. Same-clip b_roll <-> a_roll J/L-cut ducking transitions
  4. J/L-cuts without speech on the overhanging edge
  5. Speech-less a_roll beats
  6. Rendered MP4 acoustic scan (single FFmpeg decode):
     - Non-faded cuts with |delta RMS| >= --jump-db
     - Non-music b_roll beats with mean RMS > --loud-broll-db
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from v2 import compiler, models, paths, subtitle_engine  # noqa: E402

AUDIT_SR = 16000
EPS = 1e-6
RMS_FLOOR_DB = -90.0


def _fmt_mmss(sec: float) -> str:
    sec = max(0.0, sec)
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def _intervals_overlap(s1: float, e1: float, s2: float, e2: float, tol: float = 0.0) -> bool:
    return min(e1, e2) - max(s1, s2) > tol


def _rms_db(samples: np.ndarray) -> float:
    if samples.size == 0:
        return RMS_FLOOR_DB
    val = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    if val <= 1e-9:
        return RMS_FLOOR_DB
    return 20.0 * math.log10(val)


def decode_mp4_mono_f32(mp4_path: Path, sr: int = AUDIT_SR) -> np.ndarray:
    """Decode an MP4's audio stream once into a 1-D mono float32 numpy array."""
    if not mp4_path.is_file():
        raise FileNotFoundError(f"MP4 file not found: {mp4_path}")
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(mp4_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg audio decode failed for {mp4_path}: {err}")
    return np.frombuffer(proc.stdout, dtype=np.float32)


def _auto_find_mp4() -> Path | None:
    if not paths.OUT_DIR.is_dir():
        return None
    nosubs = sorted(paths.OUT_DIR.glob("*_1080p_nosubs.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    if nosubs:
        return nosubs[0]
    finals = sorted(paths.OUT_DIR.glob("*_1080p*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    if finals:
        return finals[0]
    any_mp4 = sorted(paths.OUT_DIR.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    return any_mp4[0] if any_mp4 else None


def audit_timeline(
    plan: models.CompiledPlan,
    units: list[models.UnitTimeline],
    sub_library: dict[str, list[models.SourceSubtitleCue]],
) -> dict[str, list[str]]:
    """Run structural continuity & speech-coverage checks across the compiled plan."""
    findings: dict[str, list[str]] = {
        "cutaway_broll_gain_mismatch": [],
        "cutaway_over_silence": [],
        "same_clip_jl_duck": [],
        "jl_overhang_without_speech": [],
        "speechless_aroll": [],
    }

    seg_defs: dict[str, models.Segment] = {
        seg.id: seg for unit in units for seg in unit.segments
    }

    for seg in plan.segments:
        seg_def = seg_defs.get(seg.seg_id)
        beats_by_id = {str(bm["beat_id"]): bm for bm in seg.beats_meta}
        subs_by_beat: dict[str, list[models.ProjectedCue]] = {}
        for cue in seg.subtitles:
            subs_by_beat.setdefault(cue.beat_id, []).append(cue)

        # 1) Cutaway-to-B-roll same-clip gain/ambience mismatches
        broll_gains_by_clip: dict[str, list[tuple[str, float | None]]] = {}
        cw_gains_by_clip: dict[str, list[tuple[str, float | None]]] = {}
        if seg_def is not None:
            for beat in seg_def.beats:
                if beat.type == "b_roll" and beat.clip:
                    broll_gains_by_clip.setdefault(beat.clip, []).append(
                        (beat.id, beat.audio_gain_db)
                    )
                for cw_idx, cw in enumerate(beat.cutaways):
                    if cw.clip:
                        cw_gains_by_clip.setdefault(cw.clip, []).append(
                            (f"{beat.id}/cw{cw_idx}", cw.ambience_db)
                        )

        for clip_id, cw_entries in cw_gains_by_clip.items():
            b_entries = broll_gains_by_clip.get(clip_id, [])
            for cw_label, cw_db in cw_entries:
                for b_id, b_db in b_entries:
                    if cw_db is None and b_db is None:
                        continue
                    if (cw_db is None) != (b_db is None):
                        findings["cutaway_broll_gain_mismatch"].append(
                            f"{seg.seg_id}: clip {clip_id} muted mismatch between "
                            f"{cw_label} (ambience_db={cw_db}) and b_roll {b_id} (audio_gain_db={b_db})"
                        )
                    elif cw_db is not None and b_db is not None and abs(cw_db - b_db) > 3.0:
                        findings["cutaway_broll_gain_mismatch"].append(
                            f"{seg.seg_id}: clip {clip_id} gain mismatch "
                            f"{cw_label} (ambience_db={cw_db:+.1f}dB) vs b_roll {b_id} "
                            f"(audio_gain_db={b_db:+.1f}dB, diff={cw_db - b_db:+.1f}dB)"
                        )

        # 2) Cutaways covering speech-free stretches of A-roll
        for vs in seg.video_edl:
            if vs.kind != "cutaway":
                continue
            bm = beats_by_id.get(vs.beat_id)
            if bm is None or bm.get("type") != "a_roll":
                continue
            beat_subs = subs_by_beat.get(vs.beat_id, [])
            overlapping = [
                c
                for c in beat_subs
                if _intervals_overlap(vs.tl_local_start, vs.tl_local_end, c.local_start, c.local_end, tol=0.05)
            ]
            if not overlapping:
                tl_abs = seg.tl_start + vs.tl_local_start
                findings["cutaway_over_silence"].append(
                    f"{seg.seg_id}/{vs.beat_id} @{_fmt_mmss(tl_abs)}: cutaway {vs.clip_id} "
                    f"[{vs.tl_local_start:.2f}–{vs.tl_local_end:.2f}s] covers speech-free A-roll"
                )

        # 3) Same-clip b_roll <-> a_roll J/L-cut ducking transitions
        track_b_by_id = {sl.audio_id: sl for sl in seg.track_b}
        reported_duck_pairs: set[tuple[str, str]] = set()
        for dw in seg.duck_windows:
            b_sl = track_b_by_id.get(dw.audio_id)
            if b_sl is None or b_sl.kind != "ambience":
                continue
            for a_sl in seg.track_a:
                if a_sl.clip_id != b_sl.clip_id:
                    continue
                if _intervals_overlap(dw.start_s, dw.end_s, a_sl.tl_local_start, a_sl.tl_local_end, tol=EPS):
                    pair = (b_sl.beat_id, a_sl.beat_id)
                    if pair not in reported_duck_pairs:
                        reported_duck_pairs.add(pair)
                        tl_abs = seg.tl_start + dw.start_s
                        findings["same_clip_jl_duck"].append(
                            f"{seg.seg_id} @{_fmt_mmss(tl_abs)}: same-clip ({b_sl.clip_id}) "
                            f"b_roll {b_sl.beat_id} ducked by a_roll {a_sl.beat_id} "
                            f"over [{dw.start_s:.2f}–{dw.end_s:.2f}s]"
                        )

        # 4) J/L-cuts without speech on the overhanging edge & 5) Speech-less a_roll beats
        for bm in seg.beats_meta:
            if bm.get("type") != "a_roll":
                continue
            bid = str(bm["beat_id"])
            cid = str(bm.get("clip_id") or "")
            p_start = float(bm["p_start"])
            p_end = float(bm["p_end"])
            a_start = float(bm["a_start"]) if bm.get("a_start") is not None else p_start
            a_end = float(bm["a_end"]) if bm.get("a_end") is not None else p_end
            j_cut = float(bm.get("j_cut_s", 0.0))
            l_cut = float(bm.get("l_cut_s", 0.0))
            beat_subs = subs_by_beat.get(bid, [])

            if j_cut > EPS:
                has_j_speech = any(
                    _intervals_overlap(a_start, p_start, c.local_start, c.local_end, tol=0.05)
                    for c in beat_subs
                )
                if not has_j_speech:
                    tl_abs = seg.tl_start + a_start
                    findings["jl_overhang_without_speech"].append(
                        f"{seg.seg_id}/{bid} @{_fmt_mmss(tl_abs)}: J-cut (-{j_cut:.2f}s) on {cid} "
                        f"has no subtitle cue in overhang [{a_start:.2f}–{p_start:.2f}s]"
                    )

            if l_cut > EPS:
                has_l_speech = any(
                    _intervals_overlap(p_end, a_end, c.local_start, c.local_end, tol=0.05)
                    for c in beat_subs
                )
                if not has_l_speech:
                    tl_abs = seg.tl_start + p_end
                    findings["jl_overhang_without_speech"].append(
                        f"{seg.seg_id}/{bid} @{_fmt_mmss(tl_abs)}: L-cut (+{l_cut:.2f}s) on {cid} "
                        f"has no subtitle cue in overhang [{p_end:.2f}–{a_end:.2f}s]"
                    )

            # Check whether any cue exists either projected or in source window
            src_in = bm.get("audio_src_in")
            src_out = bm.get("audio_src_out")
            src_cues = sub_library.get(cid, [])
            has_src_cue = (
                src_in is not None
                and src_out is not None
                and any(
                    _intervals_overlap(float(src_in), float(src_out), c.src_in, c.src_out, tol=0.05)
                    for c in src_cues
                )
            )
            if not beat_subs and not has_src_cue:
                tl_abs = seg.tl_start + p_start
                findings["speechless_aroll"].append(
                    f"{seg.seg_id}/{bid} @{_fmt_mmss(tl_abs)}: a_roll beat on {cid} "
                    f"({p_end - p_start:.2f}s) has no speech/subtitle cues"
                )

    return findings


def audit_mp4_acoustics(
    plan: models.CompiledPlan,
    samples: np.ndarray,
    *,
    sr: int = AUDIT_SR,
    jump_db: float = 9.0,
    loud_broll_db: float = -18.0,
    window_s: float = 0.5,
) -> dict[str, list[str]]:
    """Scan decoded mono float32 audio for abrupt non-faded cut jumps and loud B-roll."""
    findings: dict[str, list[str]] = {
        "cut_rms_jumps": [],
        "loud_non_music_broll": [],
    }
    n_total = samples.size
    if n_total == 0:
        return findings

    win_n = max(1, int(round(window_s * sr)))

    # Flatten all video slices with segment fade boundary flags
    flat_slices: list[tuple[models.CompiledSegment, models.VideoSlice, bool, bool]] = []
    for seg in plan.segments:
        n_edl = len(seg.video_edl)
        for idx, sl in enumerate(seg.video_edl):
            is_seg_start = idx == 0
            is_seg_end = idx == n_edl - 1
            flat_slices.append((seg, sl, is_seg_start, is_seg_end))

    for idx in range(1, len(flat_slices)):
        prev_seg, prev_sl, _, prev_is_end = flat_slices[idx - 1]
        curr_seg, curr_sl, curr_is_start, _ = flat_slices[idx]
        if prev_is_end and prev_seg.fade_out_v:
            continue
        if curr_is_start and curr_seg.fade_in_v:
            continue

        cut_t = curr_seg.tl_start + curr_sl.tl_local_start
        cut_idx = int(round(cut_t * sr))
        if cut_idx - win_n < 0 or cut_idx + win_n > n_total:
            continue

        rms_before = _rms_db(samples[cut_idx - win_n : cut_idx])
        rms_after = _rms_db(samples[cut_idx : cut_idx + win_n])
        delta = rms_after - rms_before
        if abs(delta) >= jump_db:
            findings["cut_rms_jumps"].append(
                f"@{_fmt_mmss(cut_t)} ({prev_seg.seg_id}/{prev_sl.beat_id} -> "
                f"{curr_seg.seg_id}/{curr_sl.beat_id}): "
                f"{rms_before:+.1f} dBFS -> {rms_after:+.1f} dBFS (delta {delta:+.1f} dB)"
            )

    # Non-music b_roll beats exceeding loud_broll_db
    music_spans = [(c.scope_start_s, c.scope_end_s) for c in plan.music_cues]
    for seg in plan.segments:
        for bm in seg.beats_meta:
            if bm.get("type") != "b_roll":
                continue
            t0 = seg.tl_start + float(bm["p_start"])
            t1 = seg.tl_start + float(bm["p_end"])
            if any(_intervals_overlap(t0, t1, ms, me, tol=0.05) for ms, me in music_spans):
                continue
            i0 = max(0, min(n_total, int(round(t0 * sr))))
            i1 = max(i0, min(n_total, int(round(t1 * sr))))
            if i1 <= i0:
                continue
            mean_db = _rms_db(samples[i0:i1])
            if mean_db > loud_broll_db:
                findings["loud_non_music_broll"].append(
                    f"@{_fmt_mmss(t0)} ({seg.seg_id}/{bm['beat_id']}, clip={bm.get('clip_id')}): "
                    f"mean RMS {mean_db:+.1f} dBFS > {loud_broll_db:+.1f} dBFS"
                )

    return findings


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit timeline continuity (cutaways, J/L-cuts, speech) and rendered MP4 acoustics."
    )
    parser.add_argument(
        "--mp4",
        type=Path,
        default=None,
        help="Rendered MP4 to audit acoustically (auto-detected under out/ if omitted).",
    )
    parser.add_argument(
        "--no-mp4",
        action="store_true",
        help="Skip acoustic MP4 scan and run timeline continuity checks only.",
    )
    parser.add_argument(
        "--jump-db",
        type=float,
        default=9.0,
        help="Flag non-faded cuts with |delta RMS| >= this dB threshold (default: 9.0).",
    )
    parser.add_argument(
        "--loud-broll-db",
        type=float,
        default=-18.0,
        help="Flag non-music b_roll beats with mean RMS > this dBFS threshold (default: -18.0).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any audit finding is reported.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        film = models.load_film()
        paths.RAW_MEDIA_ROOT = paths.resolve_raw_media_root(film.raw_media_root)
        units = models.load_all_units(film)
        library = models.load_library()
        plan = compiler.compile_plan(film, units, library, "full", save=False)
        subtitle_engine.project_plan_subtitles(plan, library[2])
    except Exception as exc:
        print(f"Audit FAILED (load/compile error): {exc}", file=sys.stderr)
        return 1

    tl_findings = audit_timeline(plan, units, library[2])

    mp4_path: Path | None = None
    if not args.no_mp4:
        mp4_path = args.mp4 if args.mp4 is not None else _auto_find_mp4()

    ac_findings: dict[str, list[str]] = {
        "cut_rms_jumps": [],
        "loud_non_music_broll": [],
    }
    if mp4_path is not None:
        if not mp4_path.is_file():
            print(f"Audit FAILED: --mp4 not found: {mp4_path}", file=sys.stderr)
            return 1
        samples = decode_mp4_mono_f32(mp4_path, sr=AUDIT_SR)
        ac_findings = audit_mp4_acoustics(
            plan,
            samples,
            sr=AUDIT_SR,
            jump_db=args.jump_db,
            loud_broll_db=args.loud_broll_db,
        )

    sections = [
        ("1. Cutaway-to-B-roll same-clip gain/ambience mismatches", tl_findings["cutaway_broll_gain_mismatch"]),
        ("2. Cutaways covering speech-free A-roll", tl_findings["cutaway_over_silence"]),
        ("3. Same-clip b_roll <-> a_roll J/L-cut ducking transitions", tl_findings["same_clip_jl_duck"]),
        ("4. J/L-cuts without speech on overhanging edge", tl_findings["jl_overhang_without_speech"]),
        ("5. Speech-less a_roll beats", tl_findings["speechless_aroll"]),
    ]
    if mp4_path is not None:
        sections.extend([
            (f"6a. Non-faded cuts with |delta RMS| >= {args.jump_db:.1f} dB ({mp4_path.name})", ac_findings["cut_rms_jumps"]),
            (f"6b. Non-music b_roll beats with mean RMS > {args.loud_broll_db:.1f} dBFS ({mp4_path.name})", ac_findings["loud_non_music_broll"]),
        ])
    else:
        sections.append(("6. Acoustic MP4 audit", []))

    total_findings = 0
    print(f"Audio & Continuity Audit — {plan.project}")
    print("=" * 68)
    for title, items in sections:
        if title.startswith("6. Acoustic") and mp4_path is None:
            print(f"\n{title}: SKIPPED (no rendered MP4 found under out/; pass --mp4)")
            continue
        print(f"\n{title}: {len(items)} finding(s)")
        for item in items:
            print(f"  - {item}")
        total_findings += len(items)

    print(f"\nSummary: {total_findings} total finding(s).")
    if args.strict and total_findings > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
