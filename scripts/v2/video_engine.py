"""Stage 2/3 video compositing, lossless concat mux, and seam verifier."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from . import paths, subtitle_engine
from .models import CompiledPlan, CompiledSegment, ProjectedOverlay

__all__ = [
    "segment_video_hash",
    "render_segment_video",
    "mux_scope",
    "verify_muxed_video",
]

MIN_CACHE_BYTES = 1000
FADE_DUR_S = 0.45
TIMESCALE = paths.VIDEO_TIMESCALE
FRAME_PTS_STEP = paths.FRAME_PTS_STEP
MAX_AV_DRIFT_S = 0.033
MAX_START_TIME_S = 0.001

_X264_PARAMS = paths.X264_PARAMS


def _quality_spec(quality: str) -> tuple[int, int, str, str, Path]:
    w, h = paths.frame_size(quality)
    if quality == "1080p":
        return (w, h, "18", "medium", paths.SEGMENTS_1080P_DIR)
    return (w, h, "23", "veryfast", paths.SEGMENTS_720P_DIR)


def _is_cached(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > MIN_CACHE_BYTES


def _esc_drawtext(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("%", "\\%")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )


def _esc_filter_path(path: Path) -> str:
    return (
        str(path)
        .replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )


def _esc_concat_path(path: Path) -> str:
    return str(path.resolve()).replace("'", "'\\''")


def _font_path(bold: bool = True) -> str:
    primary = paths.FONT_BOLD if bold else paths.FONT_MED
    fallback = paths.FONT_MED if bold else paths.FONT_BOLD
    if Path(primary).is_file():
        return primary
    return fallback


def _overlay_asset_path(ov: ProjectedOverlay) -> Path:
    return paths.TITLES_CACHE_DIR / ov.webm_filename


def _overlay_available(ov_path: Path) -> bool:
    return ov_path.is_file() and ov_path.stat().st_size > 0


def _preview_overlay_fallback_filters(
    ov: ProjectedOverlay,
    start_s: float,
    end_s: float,
) -> list[str]:
    """Return drawtext fallback filters when preview_hud=True and an overlay is missing."""
    font_bold = _esc_filter_path(Path(_font_path(bold=True)))
    font_med = _esc_filter_path(Path(_font_path(bold=False)))
    enable = f"enable='between(t,{start_s:.3f},{end_s:.3f})'"
    # The vertical HUD takes two lines, and a vertical picture fits less text on a line.
    top = 92 if paths.VERTICAL else 56
    title_size = 26 if paths.VERTICAL else 38

    if ov.type == "opening_card":
        title = _esc_drawtext(ov.title or "DOCUMENTARY TITLE")
        filters = [
            f"drawtext=fontfile='{font_bold}':text='{title}'"
            f":x=(w-text_w)/2:y=(h-text_h)/2-20:fontsize={title_size}:fontcolor=white"
            f":shadowcolor=black@0.75:shadowx=2:shadowy=2:{enable}"
        ]
        if ov.subtitle:
            sub = _esc_drawtext(ov.subtitle)
            filters.append(
                f"drawtext=fontfile='{font_med}':text='{sub}'"
                f":x=(w-text_w)/2:y=(h-text_h)/2+26:fontsize=20:fontcolor=white@0.9"
                f":shadowcolor=black@0.75:shadowx=2:shadowy=2:{enable}"
            )
        return filters

    if ov.type == "day_card":
        day_str = (
            ov.title
            if ov.title is not None
            else f"DAY {ov.day_number if ov.day_number is not None else ''}  ·  {ov.date or ''}".strip()
        )
        route_str = (
            ov.subtitle
            if ov.subtitle is not None
            else (
                ov.label
                if ov.label is not None
                else f"{ov.stage_from or ''} -> {ov.stage_to or ''}".strip()
            )
        )
        filters = [
            f"drawtext=fontfile='{font_bold}':text='{_esc_drawtext(day_str)}'"
            f":x=28:y={top}:fontsize=18:fontcolor=#93c5fd"
            f":box=1:boxcolor=black@0.65:boxborderw=6:{enable}"
        ]
        if route_str:
            filters.append(
                f"drawtext=fontfile='{font_bold}':text='{_esc_drawtext(route_str)}'"
                f":x=28:y={top + 28}:fontsize=24:fontcolor=white"
                f":box=1:boxcolor=black@0.65:boxborderw=6:{enable}"
            )
        return filters

    label = ov.label or ov.title or ov.id
    return [
        f"drawtext=fontfile='{font_med}':text='{_esc_drawtext(f'[{label}]')}'"
        f":x=28:y={top}:fontsize=20:fontcolor=white"
        f":box=1:boxcolor=black@0.65:boxborderw=6:{enable}"
    ]


def _preview_hud_filters(seg: CompiledSegment) -> list[str]:
    """Build semi-transparent yellow top-left/top-right HUD drawtext filters."""
    font_bold = _esc_filter_path(Path(_font_path(bold=True)))
    font_med = _esc_filter_path(Path(_font_path(bold=False)))

    filters = [
        f"drawtext=fontfile='{font_bold}'"
        f":text='{_esc_drawtext(seg.seg_id)}  %{{pts\\:gmtime\\:0\\:%M\\\\\\:%S}}'"
        f":x=20:y=16:fontsize=20:fontcolor=yellow@0.92"
        f":box=1:boxcolor=black@0.55:boxborderw=5"
    ]

    # A vertical picture is too narrow for both texts on one line.
    beat_pos = "x=20:y=48" if paths.VERTICAL else "x=w-tw-20:y=16"
    n_slices = len(seg.video_edl)
    for idx, sl in enumerate(seg.video_edl):
        s = float(sl.tl_local_start)
        e = float(sl.tl_local_end)
        if e <= s:
            continue
        if idx == n_slices - 1:
            enable = f"enable='gte(t,{s:.4f})'"
        else:
            enable = f"enable='gte(t,{s:.4f})*lt(t,{e:.4f})'"

        if sl.clip_id:
            if abs(float(sl.speed) - 1.0) <= 1e-3:
                offset = float(sl.src_in) - s
                txt = (
                    f"{_esc_drawtext(sl.beat_id)} | "
                    f"{_esc_drawtext(sl.clip_id)} %{{pts\\:flt\\:{offset:.2f}}}s"
                )
            else:
                txt = _esc_drawtext(
                    f"{sl.beat_id} | {sl.clip_id} {float(sl.src_in):.1f}s ({float(sl.speed):g}x)"
                )
        else:
            txt = _esc_drawtext(f"{sl.beat_id} | {sl.kind}")

        filters.append(
            f"drawtext=fontfile='{font_med}':text='{txt}'"
            f":{beat_pos}:fontsize=20:fontcolor=yellow@0.92"
            f":box=1:boxcolor=black@0.55:boxborderw=5:{enable}"
        )

    return filters


def segment_video_hash(
    seg: CompiledSegment,
    slice_paths: dict[str, Path],
    quality: str,
    *,
    preview_hud: bool = False,
    burn_subs: bool = True,
) -> str:
    """Compute the deterministic 10-char SHA-1 content hash for a Stage 2 segment video."""
    w, h, crf, preset, _ = _quality_spec(quality)

    slices_sig: list[dict[str, Any]] = []
    for sl in seg.video_edl:
        p = slice_paths.get(sl.slice_id)
        if p is None:
            raise KeyError(
                f"Segment {seg.seg_id!r}: missing slice_paths entry for {sl.slice_id!r}"
            )
        p_obj = Path(p)
        if not p_obj.is_file():
            raise FileNotFoundError(
                f"Segment {seg.seg_id!r}: missing rendered slice file {p_obj}"
            )
        st = p_obj.stat()
        slices_sig.append(
            {
                "slice_id": sl.slice_id,
                "path": str(p_obj),
                "mtime_ns": st.st_mtime_ns,
                "size": st.st_size,
            }
        )

    overlays_sig: list[dict[str, Any]] = []
    for ov in seg.overlays:
        ov_path = _overlay_asset_path(ov)
        exists = _overlay_available(ov_path)
        entry: dict[str, Any] = {
            "id": ov.id,
            "type": ov.type,
            "local_start": round(float(ov.local_start), 6),
            "local_end": round(float(ov.local_end), 6),
            "path": str(ov_path),
            "exists": exists,
            "label": ov.label,
            "title": ov.title,
            "subtitle": ov.subtitle,
            "day_number": ov.day_number,
            "date": ov.date,
            "stage_from": ov.stage_from,
            "stage_to": ov.stage_to,
        }
        if exists:
            st = ov_path.stat()
            entry["mtime_ns"] = st.st_mtime_ns
            entry["size"] = st.st_size
        overlays_sig.append(entry)

    subs_sig = (
        [
            [
                c.cue_id,
                round(float(c.local_start), 6),
                round(float(c.local_end), 6),
                c.fi,
            ]
            for c in seg.subtitles
        ]
        if burn_subs
        else []
    )

    payload: dict[str, Any] = {
        "v": 1,
        "seg_id": seg.seg_id,
        "n_frames": int(seg.n_frames),
        "quality": quality,
        "w": w,
        "h": h,
        "crf": crf,
        "preset": preset,
        "preview_hud": bool(preview_hud),
        "fade_in_v": bool(seg.fade_in_v),
        "fade_out_v": bool(seg.fade_out_v),
        "fade_in_dur_s": round(float(seg.fade_in_dur_s), 6),
        "fade_out_dur_s": round(float(seg.fade_out_dur_s), 6),
        "slices": slices_sig,
        "overlays": overlays_sig,
        "subtitles": subs_sig,
    }
    if preview_hud:
        payload["hud_slices"] = [
            [
                sl.beat_id,
                sl.kind,
                sl.clip_id,
                round(float(sl.src_in), 4),
                round(float(sl.src_out), 4),
                round(float(sl.speed), 4),
                round(float(sl.tl_local_start), 4),
                round(float(sl.tl_local_end), 4),
            ]
            for sl in seg.video_edl
        ]

    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:10]


def render_segment_video(
    seg: CompiledSegment,
    slice_paths: dict[str, Path],
    quality: str,
    preview_hud: bool = False,
    burn_subs: bool = True,
) -> Path:
    """Composite Stage 1 slices, HyperFrames overlays, optional ASS subs, fades, and optional HUD."""
    if seg.n_frames <= 0:
        raise ValueError(f"Segment {seg.seg_id!r} must have n_frames > 0")
    if not seg.video_edl:
        raise ValueError(f"Segment {seg.seg_id!r} has empty video_edl")

    w, h, crf, preset, cache_dir = _quality_spec(quality)
    hsh = segment_video_hash(
        seg, slice_paths, quality, preview_hud=preview_hud, burn_subs=burn_subs
    )
    out_name = f"{seg.seg_id}_{hsh}.mp4"
    out_path = cache_dir / out_name
    if _is_cached(out_path):
        return out_path

    seg_dur = seg.n_frames / paths.FPS_VAL
    pid = os.getpid()
    cache_dir.mkdir(parents=True, exist_ok=True)
    concat_txt = cache_dir / f".tmp_{pid}_{seg.seg_id}_{hsh}_slices.txt"
    fc_file = cache_dir / f".tmp_{pid}_{seg.seg_id}_{hsh}.fc"
    tmp_ass = cache_dir / f".tmp_{pid}_{seg.seg_id}_{hsh}.ass"
    tmp_mp4 = cache_dir / f".tmp_{pid}_{out_name}"

    try:
        concat_lines = [
            f"file '{_esc_concat_path(Path(slice_paths[sl.slice_id]))}'"
            for sl in seg.video_edl
        ]
        concat_txt.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

        ov_inputs: list[str] = []
        fc_lines: list[str] = []
        fallback_filters: list[str] = []
        prev_v = "0:v"
        input_idx = 1

        for ov in seg.overlays:
            ov_path = _overlay_asset_path(ov)
            has_ov = _overlay_available(ov_path)
            if not has_ov and not preview_hud:
                raise FileNotFoundError(
                    f"Missing HyperFrames overlay for segment {seg.seg_id!r} ({ov.id}): "
                    f"{ov_path}"
                )

            s = max(0.0, float(ov.local_start))
            e = min(seg_dur, float(ov.local_end))
            if e <= s:
                continue

            if has_ov:
                ov_inputs.extend(
                    [
                        "-c:v",
                        "libvpx-vp9",
                        "-itsoffset",
                        f"{float(ov.local_start):.3f}",
                        "-i",
                        str(ov_path),
                    ]
                )
                if (w, h) != paths.frame_size("1080p"):
                    ov_lbl = f"ov{input_idx}"
                    fc_lines.append(
                        f"[{input_idx}:v]scale={w}:{h}:flags=lanczos[{ov_lbl}]"
                    )
                else:
                    ov_lbl = f"{input_idx}:v"
                nxt = f"v{input_idx}"
                fc_lines.append(
                    f"[{prev_v}][{ov_lbl}]overlay=0:0:eof_action=pass"
                    f":enable='between(t,{s:.3f},{e:.3f})'[{nxt}]"
                )
                prev_v = nxt
                input_idx += 1
            else:
                fallback_filters.extend(_preview_overlay_fallback_filters(ov, s, e))

        post_filters: list[str] = [*fallback_filters]

        if burn_subs and seg.subtitles:
            subtitle_engine.write_segment_ass(seg.subtitles, tmp_ass)
            ass_esc = _esc_filter_path(tmp_ass)
            post_filters.append(f"ass='{ass_esc}'")

        fade_in_d = max(0.0, float(seg.fade_in_dur_s)) if seg.fade_in_v else 0.0
        fade_out_d = max(0.0, float(seg.fade_out_dur_s)) if seg.fade_out_v else 0.0
        if seg.fade_in_v and seg.fade_out_v:
            total_fade = fade_in_d + fade_out_d
            if total_fade > seg_dur and total_fade > 0.0:
                scale = seg_dur / total_fade
                fade_in_d *= scale
                fade_out_d *= scale
        else:
            fade_in_d = min(fade_in_d, seg_dur)
            fade_out_d = min(fade_out_d, seg_dur)

        if seg.fade_in_v and fade_in_d > 0.001:
            post_filters.append(f"fade=t=in:st=0:d={fade_in_d:.3f}")
        if seg.fade_out_v and fade_out_d > 0.001:
            st_out = max(0.0, seg_dur - fade_out_d)
            post_filters.append(f"fade=t=out:st={st_out:.3f}:d={fade_out_d:.3f}")

        if preview_hud:
            post_filters.extend(_preview_hud_filters(seg))

        post_filters.append("format=yuv420p")
        fc_lines.append(f"[{prev_v}]{','.join(post_filters)}[vout]")
        fc_file.write_text(";\n".join(fc_lines) + "\n", encoding="utf-8")

        if tmp_mp4.exists():
            tmp_mp4.unlink()

        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_txt),
            *ov_inputs,
            "-filter_complex_script",
            str(fc_file),
            "-map",
            "[vout]",
            "-an",
            "-frames:v",
            str(seg.n_frames),
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            crf,
            "-bf",
            "0",
            "-fps_mode",
            "cfr",
            "-r",
            paths.FPS_STR,
            "-video_track_timescale",
            str(TIMESCALE),
            "-profile:v",
            "high",
            "-level",
            paths.H264_LEVEL,
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
            "-pix_fmt",
            "yuv420p",
            "-x264-params",
            _X264_PARAMS,
            str(tmp_mp4),
        ]

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            if tmp_mp4.exists():
                tmp_mp4.unlink()
            raise RuntimeError(
                f"Failed compositing segment {seg.seg_id!r}:\n{proc.stderr.strip()}"
            )

        os.replace(tmp_mp4, out_path)
        return out_path
    finally:
        for artifact in (concat_txt, fc_file, tmp_ass):
            if artifact.exists():
                artifact.unlink()


# ISO 639-1 code -> (ISO 639-2 tag for the MP4 track, track title).
_SUBTITLE_LANGS = {
    "fi": ("fin", "Finnish"),
    "sv": ("swe", "Swedish"),
    "no": ("nor", "Norwegian"),
    "da": ("dan", "Danish"),
    "de": ("deu", "German"),
    "fr": ("fra", "French"),
    "es": ("spa", "Spanish"),
    "it": ("ita", "Italian"),
    "nl": ("nld", "Dutch"),
    "pt": ("por", "Portuguese"),
    "et": ("est", "Estonian"),
    "en": ("eng", "English"),
}


def _subtitle_track_tag(language: str) -> tuple[str, str]:
    """Return the MP4 language tag and title for a film.json language code."""
    code = (language or "").strip().lower()
    if code in _SUBTITLE_LANGS:
        return _SUBTITLE_LANGS[code]
    if len(code) == 3 and code.isalpha():
        return code, code
    return "und", code or "Primary"


_SRT_TIMING = re.compile(r"\d+:\d\d:\d\d[,.]\d+\s*-->")


def _srt_has_text(path: Path) -> bool:
    """True when an SRT file has at least one cue with text (no blank track is muxed)."""
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.isdigit() and not _SRT_TIMING.match(line):
            return True
    return False


def mux_scope(
    plan: CompiledPlan,
    seg_videos: list[Path],
    audio_master: Path,
    en_srt: Path | None,
    out_mp4: Path,
    fi_srt: Path | None = None,
    primary_language: str = "fi",
) -> Path:
    """Losslessly concat stitchable segment MP4s and mux mastered AAC + optional soft SRTs."""
    if not seg_videos:
        raise ValueError("seg_videos must not be empty")
    if plan.segments and len(seg_videos) != len(plan.segments):
        raise ValueError(
            f"seg_videos count ({len(seg_videos)}) does not match plan segments ({len(plan.segments)})"
        )

    for seg_path in seg_videos:
        if not Path(seg_path).is_file():
            raise FileNotFoundError(f"Missing segment video: {seg_path}")

    audio_path = Path(audio_master)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Missing mastered audio: {audio_path}")

    soft_srts: list[tuple[Path, str, str]] = []
    for candidate_raw, lang, title in (
        (fi_srt, *_subtitle_track_tag(primary_language)),
        (en_srt, "eng", "English"),
    ):
        if candidate_raw is not None:
            candidate = Path(candidate_raw)
            if candidate.is_file() and _srt_has_text(candidate):
                soft_srts.append((candidate, lang, title))

    target = Path(out_mp4)
    target.parent.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    concat_txt = target.parent / f".tmp_{pid}_{target.stem}_concat.txt"
    tmp_mp4 = target.parent / f".tmp_{pid}_{target.name}"

    try:
        concat_txt.write_text(
            "\n".join(f"file '{_esc_concat_path(Path(p))}'" for p in seg_videos) + "\n",
            encoding="utf-8",
        )
        if tmp_mp4.exists():
            tmp_mp4.unlink()

        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_txt),
            "-i",
            str(audio_path),
        ]
        for srt_path, _, _ in soft_srts:
            cmd.extend(["-i", str(srt_path)])

        cmd.extend(["-map", "0:v:0", "-map", "1:a:0"])
        for s_idx, (_, lang, title) in enumerate(soft_srts):
            cmd.extend(["-map", f"{2 + s_idx}:s:0"])
        if soft_srts:
            cmd.extend(["-c:s", "mov_text"])
            for s_idx, (_, lang, title) in enumerate(soft_srts):
                cmd.extend(
                    [
                        f"-metadata:s:s:{s_idx}",
                        f"language={lang}",
                        f"-metadata:s:s:{s_idx}",
                        f"title={title}",
                    ]
                )

        cmd.extend(
            [
                "-c:v",
                "copy",
                "-c:a",
                "copy",
                "-video_track_timescale",
                str(TIMESCALE),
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
                f"Failed muxing scope {plan.scope_slug!r}:\n{proc.stderr.strip()}"
            )

        os.replace(tmp_mp4, target)
        return target
    finally:
        if concat_txt.exists():
            concat_txt.unlink()


def verify_muxed_video(
    mp4_path: Path,
    expected_n_frames: int,
    check_frame_pts: bool = False,
) -> dict[str, Any]:
    """Verify muxed MP4 stream codecs, start_time, frame parity, A/V duration, and optional PTS steps."""
    target = Path(mp4_path)
    if not target.is_file():
        raise FileNotFoundError(f"Missing muxed MP4 to verify: {target}")

    probe_cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(target),
    ]
    proc = subprocess.run(probe_cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {target}:\n{proc.stderr.strip()}")

    try:
        info = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe returned invalid JSON for {target}: {exc}") from exc

    streams = info.get("streams", [])
    fmt = info.get("format", {})

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    s_stream = next((s for s in streams if s.get("codec_type") == "subtitle"), None)

    errors: list[str] = []
    if v_stream is None:
        errors.append("missing video stream")
    if a_stream is None:
        errors.append("missing audio stream")
    if errors:
        raise RuntimeError(f"Verification failed for {target}: {'; '.join(errors)}")

    v_codec = str(v_stream.get("codec_name", ""))
    a_codec = str(a_stream.get("codec_name", ""))
    s_codec = str(s_stream.get("codec_name", "")) if s_stream is not None else None

    if v_codec != "h264":
        errors.append(f"video_codec={v_codec!r} (expected 'h264')")
    if a_codec != "aac":
        errors.append(f"audio_codec={a_codec!r} (expected 'aac')")

    v_start = float(v_stream.get("start_time", 0.0))
    a_start = float(a_stream.get("start_time", 0.0))
    fmt_start = float(fmt.get("start_time", 0.0))

    if abs(v_start) >= MAX_START_TIME_S:
        errors.append(f"video start_time={v_start:.6f} (expected |start_time| < {MAX_START_TIME_S})")
    if abs(a_start) >= MAX_START_TIME_S:
        errors.append(f"audio start_time={a_start:.6f} (expected |start_time| < {MAX_START_TIME_S})")
    if abs(fmt_start) >= MAX_START_TIME_S:
        errors.append(f"format start_time={fmt_start:.6f} (expected |start_time| < {MAX_START_TIME_S})")

    raw_nb_frames = v_stream.get("nb_frames")
    nb_frames = int(raw_nb_frames) if raw_nb_frames is not None else -1
    if nb_frames != int(expected_n_frames):
        errors.append(f"nb_frames={nb_frames} (expected {expected_n_frames})")

    v_dur = float(v_stream.get("duration", 0.0))
    a_dur = float(a_stream.get("duration", 0.0))
    av_diff = abs(v_dur - a_dur)
    if av_diff >= MAX_AV_DRIFT_S:
        errors.append(
            f"|video_dur - audio_dur|={av_diff:.4f}s "
            f"(v={v_dur:.4f}s, a={a_dur:.4f}s, limit < {MAX_AV_DRIFT_S}s)"
        )

    v_time_base = str(v_stream.get("time_base", ""))

    pts_count: int | None = None
    if check_frame_pts:
        if v_time_base != f"1/{TIMESCALE}":
            errors.append(f"video time_base={v_time_base!r} (expected '1/{TIMESCALE}')")

        pts_cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=best_effort_timestamp",
            "-of",
            "csv=p=0",
            str(target),
        ]
        pts_proc = subprocess.run(pts_cmd, capture_output=True, text=True)
        if pts_proc.returncode != 0:
            raise RuntimeError(
                f"ffprobe frame PTS check failed on {target}:\n{pts_proc.stderr.strip()}"
            )

        pts_list: list[int] = []
        for raw_line in pts_proc.stdout.splitlines():
            cleaned = raw_line.strip().split(",")[0].strip()
            if not cleaned:
                continue
            pts_list.append(int(cleaned))

        pts_count = len(pts_list)
        if pts_count != int(expected_n_frames):
            errors.append(
                f"decoded frame PTS count={pts_count} (expected {expected_n_frames})"
            )
        elif pts_list:
            if pts_list[0] != 0:
                errors.append(f"first frame PTS={pts_list[0]} (expected 0)")
            bad_steps: list[str] = []
            for idx in range(1, pts_count):
                delta = pts_list[idx] - pts_list[idx - 1]
                if delta != FRAME_PTS_STEP:
                    bad_steps.append(
                        f"frame {idx}: {pts_list[idx - 1]} -> {pts_list[idx]} (delta={delta})"
                    )
                    if len(bad_steps) >= 5:
                        break
            if bad_steps:
                errors.append(
                    f"non-{FRAME_PTS_STEP} PTS deltas: {', '.join(bad_steps)}"
                )

    if errors:
        raise RuntimeError(f"Verification failed for {target}: {'; '.join(errors)}")

    return {
        "path": str(target),
        "video_codec": v_codec,
        "audio_codec": a_codec,
        "subtitle_codec": s_codec,
        "start_time": v_start,
        "audio_start_time": a_start,
        "format_start_time": fmt_start,
        "nb_frames": nb_frames,
        "expected_n_frames": int(expected_n_frames),
        "video_dur": v_dur,
        "audio_dur": a_dur,
        "av_diff_s": av_diff,
        "time_base": v_time_base,
        "checked_frame_pts": check_frame_pts,
        "pts_count": pts_count,
        "pts_step_ok": True if check_frame_pts else None,
    }
