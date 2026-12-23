#!/usr/bin/env python3
"""Main pipeline CLI: validate, storyboard, preview, seam-check, and 1080p master."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from v2 import (  # noqa: E402
    audio_engine,
    compiler,
    media,
    models,
    paths,
    storyboard,
    styles,
    subtitle_engine,
    titles_engine,  # noqa: F401
    validator,
    video_engine,
)


def _fmt_mmss(sec: float) -> str:
    total = max(0, round(sec))
    m, s = divmod(total, 60)
    return f"{m:02d}:{s:02d}"


def _load_project() -> tuple[
    models.FilmManifest,
    list[models.UnitTimeline],
    tuple[
        dict[str, models.TechnicalClip],
        dict[str, models.EditorialClip],
        dict[str, list[models.SourceSubtitleCue]],
    ],
]:
    film = models.load_film()
    if str(paths.parse_fps(film.delivery.fps)) != paths.FPS_STR:
        raise ValueError(
            f"film.json delivery.fps is {film.delivery.fps!r}, but the pipeline loaded with "
            f"{paths.FPS_STR!r}; run the command again"
        )
    paths.RAW_MEDIA_ROOT = paths.resolve_raw_media_root(film.raw_media_root)
    units = models.load_all_units(film)
    library = models.load_library()
    return film, units, library


def _print_validation_report(report: validator.ValidationReport) -> None:
    print(validator._format_report(report))


def _print_style_check(plan: models.CompiledPlan, film: models.FilmManifest) -> None:
    """Compare the full film with the style and target chosen in film.json, if any."""
    if not film.style and not film.target:
        return
    for line in styles.check_plan(plan, film, styles.load_styles()):
        print(line)


def _resolve_scope(args: argparse.Namespace) -> tuple[str, str | None]:
    if args.segment is not None:
        return "segment", args.segment
    if args.day is not None:
        return "day", args.day
    if args.range is not None:
        return "range", args.range
    return "full", None


def _render_audio_slices_only(
    plan: models.CompiledPlan,
    max_workers: int = 4,
) -> dict[str, Path]:
    """Render Stage 1 audio slices without touching or re-encoding video slices."""
    audio_slices = [
        sl for seg in plan.segments for sl in (*seg.track_a, *seg.track_b)
    ]
    audio_paths: dict[str, Path] = {}
    audio_targets: dict[str, Path] = {}
    audio_jobs: dict[Path, models.AudioSlice] = {}

    for sl in audio_slices:
        hsh = media.audio_slice_hash(sl)
        target = paths.AUDIO_CLIPS_DIR / f"{sl.audio_id}_{hsh}.flac"
        audio_targets[sl.audio_id] = target
        if target.is_file() and target.stat().st_size > media.MIN_CACHE_BYTES:
            audio_paths[sl.audio_id] = target
        else:
            audio_jobs.setdefault(target, sl)

    if audio_jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(media.render_audio_slice, sl) for sl in audio_jobs.values()]
            for fut in concurrent.futures.as_completed(futures):
                fut.result()

    for au_id, target in audio_targets.items():
        audio_paths[au_id] = target
    return audio_paths


def _probe_has_subtitle_stream(mp4_path: Path) -> bool:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "s",
            "-show_entries",
            "stream=index",
            "-of",
            "json",
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return False
    try:
        info = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return False
    return bool(info.get("streams"))


def _remux_audio_only(
    out_mp4: Path,
    audio_master: Path,
) -> Path:
    """Replace audio track in an existing scope MP4 without re-encoding video or subs."""
    if not out_mp4.is_file():
        raise FileNotFoundError(
            f"Cannot run --audio-only: existing MP4 not found at {out_mp4}"
        )
    if not audio_master.is_file():
        raise FileNotFoundError(f"Missing mastered audio: {audio_master}")

    has_subs = _probe_has_subtitle_stream(out_mp4)
    tmp_mp4 = out_mp4.parent / f".tmp_{os.getpid()}_{out_mp4.name}"
    if tmp_mp4.exists():
        tmp_mp4.unlink()

    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(out_mp4),
        "-i",
        str(audio_master),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
    ]
    if has_subs:
        cmd.extend(["-map", "0:s"])
    cmd.extend(["-c:v", "copy", "-c:a", "copy"])
    if has_subs:
        cmd.extend(["-c:s", "copy"])
    cmd.extend(
        [
            "-video_track_timescale",
            str(video_engine.TIMESCALE),
            "-movflags",
            "+faststart",
            str(tmp_mp4),
        ]
    )

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        if tmp_mp4.exists():
            tmp_mp4.unlink()
        raise RuntimeError(
            f"Lossless audio-only remux failed for {out_mp4}:\n{proc.stderr.strip()}"
        )
    os.replace(tmp_mp4, out_mp4)
    return out_mp4


def _scope_output_paths(
    mode: str,
    plan: models.CompiledPlan,
    film: models.FilmManifest | None = None,
    *,
    burn_subs: bool = True,
) -> dict[str, Path]:
    suffix = "" if burn_subs else "_nosubs"
    # A vertical version of the same edit must not overwrite the 16:9 files.
    shape = "_vertical" if paths.VERTICAL else ""
    lang = models.sanitize_slug(film.language, "fi") if film is not None else "fi"
    if lang == "en":
        # The English translation track already owns *_en.srt.
        lang = "primary"
    if mode == "preview":
        return {
            "mp4": paths.OUT_PREVIEWS_DIR / f"{plan.scope_slug}{shape}_720p{suffix}.mp4",
            "en_srt": paths.OUT_PREVIEWS_DIR / f"{plan.scope_slug}{shape}_en.srt",
            "fi_srt": paths.OUT_PREVIEWS_DIR / f"{plan.scope_slug}{shape}_{lang}.srt",
            "audio_m4a": paths.PLANS_CACHE_DIR / f"{plan.scope_slug}{shape}_preview_audio.m4a",
        }
    if plan.scope_kind == "full":
        slug = (
            film.resolved_output_slug()
            if film is not None
            else models.sanitize_slug(plan.project)
        )
        return {
            "mp4": paths.OUT_DIR / f"{slug}{shape}_1080p{suffix}.mp4",
            "en_srt": paths.OUT_DIR / f"{slug}{shape}_en.srt",
            "fi_srt": paths.OUT_DIR / f"{slug}{shape}_{lang}.srt",
            "audio_m4a": paths.PLANS_CACHE_DIR / f"{plan.scope_slug}{shape}_final_audio.m4a",
        }
    return {
        "mp4": paths.OUT_PREVIEWS_DIR / f"{plan.scope_slug}{shape}_1080p{suffix}.mp4",
        "en_srt": paths.OUT_PREVIEWS_DIR / f"{plan.scope_slug}{shape}_en.srt",
        "fi_srt": paths.OUT_PREVIEWS_DIR / f"{plan.scope_slug}{shape}_{lang}.srt",
        "audio_m4a": paths.PLANS_CACHE_DIR / f"{plan.scope_slug}{shape}_final_audio.m4a",
    }


SEAM_MAX_PROBED_CLIPS = 40
SEAM_MIN_LUFS = -45.0
SEAM_MAX_CREST_DB = 20.0


def _seam_sound_ok(src: Path) -> bool:
    """Tell whether the part of a clip used by the seam fixture can reach delivery loudness."""
    proc = subprocess.run(
        [
            "ffmpeg", "-v", "info", "-ss", "0.2", "-t", "2.0", "-i", str(src),
            "-map", "0:a:0", "-af", "ebur128=peak=true", "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
    )  # fmt: skip
    summary = proc.stderr[proc.stderr.rfind("Summary:") :]
    loudness = re.search(r"\bI:\s*(-?\d+(?:\.\d+)?)\s*LUFS", summary)
    peak = re.search(r"\bPeak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", summary)
    if proc.returncode != 0 or not loudness or not peak:
        return False
    lufs = float(loudness.group(1))
    return lufs >= SEAM_MIN_LUFS and float(peak.group(1)) - lufs <= SEAM_MAX_CREST_DB


def _build_seam_fixture(
    library: tuple[
        dict[str, models.TechnicalClip],
        dict[str, models.EditorialClip],
        dict[str, list[models.SourceSubtitleCue]],
    ],
    raw_media_root: str | None = None,
) -> tuple[models.FilmManifest, list[models.UnitTimeline], bool]:
    """Build a short 2-segment seam verification timeline from the first usable clips.

    Prefers clips whose sound can be mastered to the delivery loudness: a nearly silent
    clip, or one with a single loud transient, misses the target however correct the
    pipeline is. The third return value is False when no such pair was found, in which
    case the loudness target says nothing about the seam.
    """
    technical, editorial, _ = library
    eligible = [
        (cid, technical[cid])
        for cid in sorted(technical.keys(), key=lambda c: technical[c].idx)
        if cid in editorial and technical[cid].src_dur >= 3.0
    ]
    if not eligible:
        raise ValueError(
            "Cannot build --verify-seam fixture: need at least one clip >= 3.0s in library/technical.json"
        )

    n_wanted = min(2, len(eligible))
    chosen = []
    for item in eligible[:SEAM_MAX_PROBED_CLIPS]:
        if _seam_sound_ok(paths.resolve_media_path(item[1].rel_path)):
            chosen.append(item)
            if len(chosen) == n_wanted:
                break
    loudness_checkable = len(chosen) == n_wanted
    if not loudness_checkable:
        chosen += [item for item in eligible if item not in chosen][: n_wanted - len(chosen)]

    c1_id, c1 = chosen[0]
    c2_id, c2 = chosen[-1]

    seg1_beats: list[models.Beat] = [
        models.Beat(
            id="s1_b1",
            type="b_roll",
            clip=c1_id,
            in_s=0.2,
            out_s=min(c1.src_dur - 0.1, 2.2),
            audio_gain_db=0.0,
            note="Seam segment 1 opener",
        )
    ]

    if c2_id != c1_id:
        seg2_in = 0.2
        seg2_dur = min(1.5, (c2.src_dur - seg2_in) / 2.0)
        seg2_out = seg2_in + max(1.0, seg2_dur)
        if seg2_in + (seg2_out - seg2_in) * 2.0 <= c2.src_dur:
            seg2_speed = 0.5
        else:
            seg2_speed = 1.0
        seg2_beats = [
            models.Beat(
                id="s2_b1",
                type="b_roll",
                clip=c2_id,
                in_s=seg2_in,
                out_s=min(c2.src_dur - 0.1, seg2_out),
                speed=seg2_speed,
                audio_in=seg2_in,
                audio_gain_db=0.0,
                note="Seam segment 2 clip",
            )
        ]
    else:
        seg2_beats = [
            models.Beat(
                id="s2_b1",
                type="b_roll",
                clip=c1_id,
                in_s=min(1.5, c1.src_dur - 1.2),
                out_s=min(c1.src_dur - 0.1, 2.9),
                audio_gain_db=0.0,
                note="Seam segment 2 continuation",
            )
        ]

    units = [
        models.UnitTimeline(
            unit_id="seam_verify",
            kind="opening",
            segments=[
                models.Segment(
                    id="seam_seg1",
                    title="Seam 1",
                    fade_in_v=True,
                    beats=seg1_beats,
                ),
                models.Segment(
                    id="seam_seg2",
                    title="Seam 2",
                    fade_out_v=True,
                    beats=seg2_beats,
                ),
            ],
        )
    ]

    film = models.FilmManifest(
        project="seam_verify",
        output_slug="seam_verify",
        raw_media_root=raw_media_root,
        delivery=models.DeliverySpec(
            width=1920,
            height=1080,
            fps=paths.FPS_STR,
            target_lufs=-14.0,
            max_tp_db=-1.0,
        ),
        target_runtime_min=[],
        units=["seam_verify"],
        music_cues=[],
    )
    return film, units, loudness_checkable


def _run_validate() -> int:
    film, units, library = _load_project()
    report = validator.validate_project(
        film, units, library, selects=models.load_selects()
    )
    _print_validation_report(report)
    if report.ok:
        plan = compiler.compile_plan(film, units, library, "full", save=False)
        print(
            f"Compiled full runtime: {_fmt_mmss(plan.total_dur_s)} "
            f"({plan.total_dur_s / 60.0:.2f} min, {plan.total_dur_s:.2f}s, "
            f"{plan.total_n_frames} frames across {len(plan.segments)} segment(s))"
        )
        _print_style_check(plan, film)
    return 0 if report.ok else 1


def _run_storyboard() -> int:
    paths.ensure_dirs()
    film, units, library = _load_project()
    report = validator.validate_project(
        film, units, library, selects=models.load_selects()
    )
    _print_validation_report(report)
    if not report.ok:
        return 1

    plan = compiler.compile_plan(film, units, library, "full", save=True)
    subtitle_engine.project_plan_subtitles(plan, library[2], film.language)
    sb_paths = storyboard.write_storyboards(plan, paths.REVIEW_DIR, film=film)
    sub_review = subtitle_engine.write_subtitles_review(
        library[2], paths.REVIEW_DIR / "subtitles_review.md", plan=plan
    )
    generated = [*sb_paths, sub_review]
    print(
        f"Generated {len(generated)} review file(s) "
        f"(runtime {_fmt_mmss(plan.total_dur_s)}, {plan.total_n_frames} frames):"
    )
    for p in generated:
        print(f"  - {p}")
    _print_style_check(plan, film)
    return 0


def _run_verify_seam(no_music: bool = False, fast_audio: bool = False) -> int:
    paths.ensure_dirs()
    raw_media_root: str | None = None
    if paths.FILM_JSON.is_file():
        existing_film = models.load_film()
        raw_media_root = existing_film.raw_media_root
        paths.RAW_MEDIA_ROOT = paths.resolve_raw_media_root(raw_media_root)

    library = models.load_library()
    film, units, loudness_checkable = _build_seam_fixture(
        library, raw_media_root=raw_media_root
    )

    report = validator.validate_project(
        film, units, library, selects=models.load_selects()
    )
    _print_validation_report(report)
    if not report.ok:
        return 1

    plan = compiler.compile_plan(film, units, library, "full", save=False)
    subtitle_engine.project_plan_subtitles(plan, library[2], film.language)
    models.save_compiled_plan(plan, paths.PLANS_CACHE_DIR / "seam_verify.json")

    fi_srt = paths.PLANS_CACHE_DIR / "seam_verify_fi.srt"
    en_srt = paths.PLANS_CACHE_DIR / "seam_verify_en.srt"
    subtitle_engine.write_scope_srts(plan, fi_srt, en_srt)

    video_paths, audio_paths = media.render_all_slices(
        plan, "1080p", preview_fallback=False
    )
    seg_videos = [
        video_engine.render_segment_video(seg, video_paths, "1080p", preview_hud=False)
        for seg in plan.segments
    ]
    stem_pairs = [
        audio_engine.render_segment_stems(seg, audio_paths) for seg in plan.segments
    ]
    audio_m4a, master_meta = audio_engine.build_scope_audio_master(
        plan,
        stem_pairs,
        paths.PLANS_CACHE_DIR / "seam_verify_audio.m4a",
        fast_preview=False,
        no_music=no_music,
        fast_audio=fast_audio,
    )

    out_mp4 = paths.PLANS_CACHE_DIR / "seam_verify.mp4"
    video_engine.mux_scope(plan, seg_videos, audio_m4a, en_srt, out_mp4)

    v_info = video_engine.verify_muxed_video(
        out_mp4, plan.total_n_frames, check_frame_pts=True
    )
    a_info = audio_engine.verify_loudness(
        out_mp4,
        target_lufs=plan.delivery.target_lufs,
        max_tp_db=plan.delivery.max_tp_db,
        expect_silent=bool(master_meta.get("silent", False)) or not loudness_checkable,
    )

    if not loudness_checkable:
        print(
            "Warning: found no two clips with enough steady sound; "
            "loudness was measured but not checked.",
            file=sys.stderr,
        )
    print("Seam verification PASS:")
    print(f"  MP4:        {out_mp4}")
    print(f"  SRTs:       {', '.join(str(p) for p in (en_srt, fi_srt) if p.is_file()) or '(none)'}")
    print(
        f"  Streams:    video={v_info['video_codec']} ({v_info['time_base']}), "
        f"audio={v_info['audio_codec']}, sub={v_info['subtitle_codec']}"
    )
    print(
        f"  Frames/PTS: nb_frames={v_info['nb_frames']}/{v_info['expected_n_frames']}, "
        f"pts_count={v_info['pts_count']}, pts_step_ok={v_info['pts_step_ok']}"
    )
    print(
        f"  Timing:     start_time={v_info['start_time']:.6f}s, "
        f"|v-a|={v_info['av_diff_s']:.4f}s "
        f"(v={v_info['video_dur']:.3f}s, a={v_info['audio_dur']:.3f}s)"
    )
    print(
        f"  Loudness:   I={a_info['integrated_lufs']:.2f} LUFS "
        f"(target {a_info['target_lufs']:.1f} ± {a_info['tol_lufs']:.1f}), "
        f"TP={a_info['true_peak_db']:.2f} dBFS (max {a_info['max_tp_db']:.1f})"
    )
    return 0


def _run_render_mode(
    mode: str,
    scope_kind: str,
    scope_value: str | None,
    *,
    audio_only: bool = False,
    no_music: bool = False,
    fast_audio: bool = False,
    burn_subs: bool = True,
) -> int:
    paths.ensure_dirs()
    film, units, library = _load_project()
    report = validator.validate_project(
        film, units, library, selects=models.load_selects()
    )
    _print_validation_report(report)
    if not report.ok:
        return 1

    plan = compiler.compile_plan(film, units, library, scope_kind, scope_value, save=True)
    subtitle_engine.project_plan_subtitles(plan, library[2], film.language)

    out_paths = _scope_output_paths(mode, plan, film=film, burn_subs=burn_subs)
    out_mp4 = out_paths["mp4"]
    en_srt = out_paths["en_srt"]
    fi_srt = out_paths["fi_srt"]
    audio_m4a = out_paths["audio_m4a"]

    is_preview = mode == "preview"
    quality = "720p" if is_preview else "1080p"

    if audio_only:
        if not out_mp4.is_file():
            print(
                f"Error: --audio-only target does not exist: {out_mp4}",
                file=sys.stderr,
            )
            return 1
        audio_paths = _render_audio_slices_only(plan)
        stem_pairs = [
            audio_engine.render_segment_stems(seg, audio_paths)
            for seg in plan.segments
        ]
        audio_m4a, master_meta = audio_engine.build_scope_audio_master(
            plan,
            stem_pairs,
            audio_m4a,
            fast_preview=is_preview,
            no_music=no_music,
            fast_audio=fast_audio,
        )
        _remux_audio_only(out_mp4, audio_m4a)
    else:
        subtitle_engine.write_scope_srts(plan, fi_srt, en_srt)
        video_paths, audio_paths = media.render_all_slices(
            plan, quality, preview_fallback=is_preview
        )
        seg_videos = [
            video_engine.render_segment_video(
                seg,
                video_paths,
                quality,
                preview_hud=is_preview,
                burn_subs=burn_subs,
            )
            for seg in plan.segments
        ]
        stem_pairs = [
            audio_engine.render_segment_stems(seg, audio_paths)
            for seg in plan.segments
        ]
        audio_m4a, master_meta = audio_engine.build_scope_audio_master(
            plan,
            stem_pairs,
            audio_m4a,
            fast_preview=is_preview,
            no_music=no_music,
            fast_audio=fast_audio,
        )
        video_engine.mux_scope(
            plan,
            seg_videos,
            audio_m4a,
            en_srt,
            out_mp4,
            fi_srt=None if burn_subs else fi_srt,
            primary_language=film.language,
        )

    v_info = video_engine.verify_muxed_video(out_mp4, plan.total_n_frames)
    a_info: dict[str, Any] | None = None
    if not is_preview:
        a_info = audio_engine.verify_loudness(
            out_mp4,
            target_lufs=plan.delivery.target_lufs,
            max_tp_db=plan.delivery.max_tp_db,
            expect_silent=bool(master_meta.get("silent", False)),
        )

    yt_desc: Path | None = None
    if not is_preview and not audio_only and plan.scope_kind == "full":
        desc_name = "youtube_description_vertical.txt" if paths.VERTICAL else "youtube_description.txt"
        yt_desc = storyboard.write_youtube_description(
            plan, paths.OUT_DIR / desc_name, film=film
        )

    label = "Preview" if is_preview else "Final"
    if audio_only:
        label += " (audio-only remux)"
    print(f"{label} PASS ({plan.scope_slug}, {quality}):")
    print(f"  MP4:      {out_mp4}")
    if not audio_only:
        written = [p for p in (en_srt, fi_srt) if p.is_file()]
        print(f"  SRTs:     {', '.join(str(p) for p in written) or '(none)'}")
        if not en_srt.is_file():
            print("  No English subtitle track: no cue has English text.")
    if yt_desc is not None:
        print(f"  YouTube:  {yt_desc}")
    print(
        f"  Streams:  video={v_info['video_codec']}, audio={v_info['audio_codec']}, "
        f"sub={v_info['subtitle_codec']}, frames={v_info['nb_frames']}/{v_info['expected_n_frames']}, "
        f"|v-a|={v_info['av_diff_s']:.4f}s"
    )
    if a_info is not None:
        print(
            f"  Loudness: I={a_info['integrated_lufs']:.2f} LUFS, "
            f"TP={a_info['true_peak_db']:.2f} dBFS"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build, validate, storyboard, preview, and master a documentary video project."
    )

    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--validate",
        action="store_true",
        help="Validate film.json, days/*.json, and library/ and print compiled runtime.",
    )
    mode_group.add_argument(
        "--verify-seam",
        action="store_true",
        help="Render and verify a 1080p concat seam fixture using the first clips in library/technical.json with usable sound.",
    )
    mode_group.add_argument(
        "--storyboard",
        action="store_true",
        help="Generate review/storyboard_full.md, review/days/*.md, and review/subtitles_review.md.",
    )
    mode_group.add_argument(
        "--preview",
        action="store_true",
        help="Render 720p HUD preview MP4 + SRTs for the selected scope.",
    )
    mode_group.add_argument(
        "--final",
        action="store_true",
        help="Render 1080p master MP4 + SRTs (+ YouTube description on --full) and verify loudness.",
    )

    scope_group = parser.add_mutually_exclusive_group()
    scope_group.add_argument(
        "--segment",
        metavar="ID",
        help="Compile and render a single segment ID.",
    )
    scope_group.add_argument(
        "--day",
        metavar="UNIT",
        help="Compile and render a single unit ID (e.g. day1, opening).",
    )
    scope_group.add_argument(
        "--range",
        metavar="A..B",
        help="Compile and render an inclusive unit range UNIT_A..UNIT_B.",
    )
    scope_group.add_argument(
        "--full",
        action="store_true",
        help="Compile and render the full film scope (default).",
    )

    parser.add_argument(
        "--audio-only",
        action="store_true",
        help="Re-master Stage 3 audio and remux losslessly into existing scope MP4.",
    )
    parser.add_argument(
        "--no-music",
        action="store_true",
        help="Suppress music cues during Stage 3 audio mastering.",
    )
    parser.add_argument(
        "--fast-audio",
        action="store_true",
        help="Skip DeepFilterNet speech denoising during Stage 3 audio mastering.",
    )
    parser.add_argument(
        "--no-burn-subs",
        action="store_true",
        help="Do not burn primary subtitles into video; write *_nosubs.mp4 with soft FI+EN tracks.",
    )
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    has_partial_scope = any(
        x is not None for x in (args.segment, args.day, args.range)
    )
    if args.audio_only and not (args.preview or args.final):
        parser.error("--audio-only requires --preview or --final")
    if has_partial_scope and not (args.preview or args.final):
        parser.error("--segment, --day, and --range require --preview or --final")

    try:
        if args.validate:
            return _run_validate()
        if args.storyboard:
            return _run_storyboard()
        if args.verify_seam:
            return _run_verify_seam(no_music=args.no_music, fast_audio=args.fast_audio)

        scope_kind, scope_value = _resolve_scope(args)
        mode = "preview" if args.preview else "final"
        return _run_render_mode(
            mode,
            scope_kind,
            scope_value,
            audio_only=args.audio_only,
            no_music=args.no_music,
            fast_audio=args.fast_audio,
            burn_subs=not args.no_burn_subs,
        )
    except Exception as exc:
        print(f"Build FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
