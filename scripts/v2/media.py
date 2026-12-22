"""Stage 1 atomic video and audio slice cache renderer."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import subprocess
from pathlib import Path

from . import paths
from .models import AudioSlice, CompiledPlan, VideoSlice

__all__ = [
    "resolve_video_source",
    "video_slice_hash",
    "audio_slice_hash",
    "render_video_slice",
    "render_audio_slice",
    "render_all_slices",
]

SAMPLE_RATE = 48000
MIN_CACHE_BYTES = 1000
OUTRO_FALLBACK_TEXT = "END CREDITS (PREVIEW)"

_X264_PARAMS = paths.X264_PARAMS


def _quality_spec(quality: str) -> tuple[int, int, str, str, Path, int]:
    w, h = paths.frame_size(quality)
    if quality == "1080p":
        return (w, h, "16", "medium", paths.VIDEO_1080P_DIR, 3)
    return (w, h, "23", "veryfast", paths.VIDEO_720P_DIR, 4)


def _vertical_crop_filter(focus_x: float) -> str:
    """Cut a 9:16 window out of the picture; focus_x moves it from left (0) to right (1).

    "sar" keeps the cut correct for sources with non-square pixels.
    """
    return (
        "crop=w='min(iw,ih*9/16/sar)':h='min(ih,iw*sar*16/9)'"
        f":x='(iw-ow)*{focus_x:.4f}':y='(ih-oh)/2'"
    )


def _video_source_kind(sl: VideoSlice) -> str:
    if sl.kind in ("a_roll", "b_roll", "cutaway"):
        return "clip"
    if sl.kind in ("still", "outro_card"):
        return sl.kind
    raise ValueError(f"Unsupported VideoSlice kind {sl.kind!r} on {sl.slice_id!r}")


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


def _resolve_media_path(rel_path: str) -> Path:
    return paths.resolve_media_path(rel_path)


def _is_cached(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > MIN_CACHE_BYTES


def resolve_video_source(rel_path: str) -> Path:
    """Resolve a clip's video source, preferring a cached Gyroflow-stabilized MP4 if valid."""
    raw_path = _resolve_media_path(rel_path)
    stab_path = paths.GYROFLOW_CACHE_DIR / f"{raw_path.stem}_stabilized.mp4"
    if _is_cached(stab_path):
        return stab_path
    return raw_path


def _outro_card_source(preview_fallback: bool) -> tuple[bool, Path | None]:
    outro_mp4 = paths.TITLES_CACHE_DIR / "outro.mp4"
    if not preview_fallback and _is_cached(outro_mp4):
        return True, outro_mp4
    return False, None


def _hlg_or_sdr_filter(is_hlg: bool) -> str:
    if is_hlg:
        return (
            "zscale=t=linear:npl=300,format=gbrpf32le,"
            "zscale=p=bt709,tonemap=tonemap=hable:desat=0,"
            "zscale=t=bt709:m=bt709:r=tv,format=yuv420p,"
            "eq=contrast=1.03:brightness=0.02:saturation=0.95"
        )
    return "eq=contrast=1.03:saturation=1.04"


def _run_ffmpeg(cmd: list[str], tmp_path: Path, out_path: Path, label: str) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if tmp_path.exists():
        tmp_path.unlink()
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        if tmp_path.exists():
            tmp_path.unlink()
        raise RuntimeError(f"Failed rendering {label}:\n{result.stderr.strip()}")
    os.replace(tmp_path, out_path)
    return out_path


def video_slice_hash(
    sl: VideoSlice,
    quality: str,
    *,
    preview_fallback: bool = False,
) -> str:
    """Return the deterministic 10-char SHA-1 content hash for a Stage 1 video slice."""
    w, h, crf, preset, _, _ = _quality_spec(quality)
    source_kind = _video_source_kind(sl)
    payload: dict[str, object] = {
        "v": 1,
        "fps": paths.FPS_STR,
        "quality": quality,
        "w": w,
        "h": h,
        "crf": crf,
        "preset": preset,
        "source_kind": source_kind,
        "rel_path": sl.rel_path,
        "src_in": round(float(sl.src_in), 6),
        "src_out": round(float(sl.src_out), 6),
        "speed": round(float(sl.speed), 6),
        "n_frames": int(sl.n_frames),
        "is_hlg": bool(sl.is_hlg),
        "crop": sl.crop,
        "stabilize": bool(sl.stabilize),
    }
    if paths.VERTICAL and source_kind in ("clip", "still"):
        payload["focus_x"] = round(float(sl.focus_x), 4)
    if source_kind == "clip" and sl.rel_path:
        src_path = resolve_video_source(sl.rel_path)
        try:
            is_gyroflow = src_path.resolve().parent == paths.GYROFLOW_CACHE_DIR.resolve()
        except OSError:
            is_gyroflow = False
        if is_gyroflow:
            st = src_path.stat()
            payload["gyroflow"] = True
            payload["src_path"] = str(src_path)
            payload["src_size"] = st.st_size
            payload["src_mtime_ns"] = st.st_mtime_ns
    if source_kind == "outro_card":
        use_outro, outro_path = _outro_card_source(preview_fallback)
        payload["use_outro_mp4"] = use_outro
        if use_outro and outro_path is not None:
            st = outro_path.stat()
            payload["outro_mtime"] = int(st.st_mtime)
            payload["outro_size"] = st.st_size
        else:
            payload["fallback_text"] = sl.title or OUTRO_FALLBACK_TEXT

    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:10]


def audio_slice_hash(sl: AudioSlice) -> str:
    """Return the deterministic 10-char SHA-1 content hash for a Stage 1 audio slice."""
    if sl.kind not in ("speech", "ambience", "cutaway"):
        raise ValueError(f"Unsupported AudioSlice kind {sl.kind!r} on {sl.audio_id!r}")
    payload = {
        "v": 1,
        "kind": sl.kind,
        "rel_path": sl.rel_path,
        "src_in": round(float(sl.src_in), 6),
        "src_out": round(float(sl.src_out), 6),
        "n_samples": int(sl.n_samples),
        "is_slowmo_1x": bool(sl.is_slowmo_1x),
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:10]


def _vidstab_detect_cmd(sl: VideoSlice, trf_path: Path) -> list[str]:
    if not sl.rel_path:
        raise ValueError(f"Clip VideoSlice {sl.slice_id!r} missing rel_path")
    src_abs = resolve_video_source(sl.rel_path)
    if not src_abs.is_file():
        raise FileNotFoundError(f"Missing source clip {src_abs} for {sl.slice_id!r}")
    src_span = max(0.0, float(sl.src_out) - float(sl.src_in))
    return [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-ss",
        f"{float(sl.src_in):.6f}",
        "-t",
        f"{max(0.05, src_span + 0.25):.6f}",
        "-i",
        str(src_abs),
        "-an",
        "-vf",
        f"vidstabdetect=shakiness=8:accuracy=15:result='{_esc_filter_path(trf_path)}'",
        "-f",
        "null",
        "-",
    ]


def _video_slice_cmd(
    sl: VideoSlice,
    quality: str,
    tmp_path: Path,
    *,
    preview_fallback: bool = False,
    trf_path: Path | None = None,
) -> list[str]:
    if sl.n_frames <= 0:
        raise ValueError(f"VideoSlice {sl.slice_id!r} must have n_frames > 0")

    w, h, crf, preset, _, _ = _quality_spec(quality)
    source_kind = _video_source_kind(sl)

    if source_kind == "outro_card":
        use_outro, outro_path = _outro_card_source(preview_fallback)
        dur_s = sl.n_frames / paths.FPS_VAL
        if use_outro and outro_path is not None:
            pad_dur = max(2.0, dur_s)
            in_args = ["-i", str(outro_path)]
            vf = (
                f"scale={w}:{h}:flags=lanczos,"
                f"tpad=stop_mode=clone:stop_duration={pad_dur:.3f},"
                f"fps={paths.FPS_STR},setsar=1,format=yuv420p"
            )
        else:
            font_path = (
                paths.FONT_BOLD if Path(paths.FONT_BOLD).is_file() else paths.FONT_MED
            )
            fontsize = 42 if quality == "1080p" else 28
            fallback_text = sl.title or OUTRO_FALLBACK_TEXT
            in_args = [
                "-f",
                "lavfi",
                "-i",
                f"color=c=#0d1117:s={w}x{h}:r={paths.FPS_STR}:d={dur_s + 0.5:.4f}",
            ]
            vf = (
                f"drawtext=fontfile='{font_path}':text='{_esc_drawtext(fallback_text)}'"
                f":x=(w-text_w)/2:y=(h-text_h)/2:fontsize={fontsize}:fontcolor=white@0.92,"
                "setsar=1,format=yuv420p"
            )
    elif source_kind == "still":
        if not sl.rel_path:
            raise ValueError(f"Still VideoSlice {sl.slice_id!r} missing rel_path")
        src_abs = _resolve_media_path(sl.rel_path)
        if not src_abs.is_file():
            raise FileNotFoundError(f"Missing still image {src_abs} for {sl.slice_id!r}")
        in_args = ["-i", str(src_abs)]
        still_x = f":x='(iw-ow)*{float(sl.focus_x):.4f}'" if paths.VERTICAL else ""
        vf = (
            f"scale={w * 2}:{h * 2}:force_original_aspect_ratio=increase,"
            f"crop={w * 2}:{h * 2}{still_x},"
            f"zoompan=z='1+0.06*on/{sl.n_frames}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
            f":d={sl.n_frames}:s={w}x{h}:fps={paths.FPS_STR},"
            "eq=brightness=-0.06:contrast=1.04,setsar=1,format=yuv420p"
        )
    else:  # "clip"
        if not sl.rel_path:
            raise ValueError(f"Clip VideoSlice {sl.slice_id!r} missing rel_path")
        src_abs = resolve_video_source(sl.rel_path)
        if not src_abs.is_file():
            raise FileNotFoundError(f"Missing source clip {src_abs} for {sl.slice_id!r}")
        src_span = max(0.0, float(sl.src_out) - float(sl.src_in))
        in_args = [
            "-ss",
            f"{float(sl.src_in):.6f}",
            "-t",
            f"{max(0.05, src_span + 0.25):.6f}",
            "-i",
            str(src_abs),
        ]
        chain = [_hlg_or_sdr_filter(sl.is_hlg)]
        if trf_path is not None:
            trf_esc = _esc_filter_path(trf_path)
            chain.extend(
                [
                    f"vidstabtransform=input='{trf_esc}':smoothing=20:optzoom=1:interpol=bicubic",
                    "unsharp=5:5:0.4:3:3:0.0",
                ]
            )
        if sl.crop:
            chain.append(f"crop={sl.crop}")
        if paths.VERTICAL:
            chain.append(_vertical_crop_filter(float(sl.focus_x)))
        if abs(float(sl.speed) - 1.0) > 1e-3:
            chain.append(f"setpts={1.0 / float(sl.speed):.6f}*(PTS-STARTPTS)")
        chain.extend(
            [
                f"scale={w}:{h}:flags=lanczos",
                f"fps={paths.FPS_STR}",
                "setsar=1",
                "format=yuv420p",
            ]
        )
        vf = ",".join(chain)

    return [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        *in_args,
        "-map",
        "0:v:0",
        "-vf",
        vf,
        "-an",
        "-frames:v",
        str(sl.n_frames),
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
        str(paths.VIDEO_TIMESCALE),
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
        str(tmp_path),
    ]


def _audio_slice_cmd(sl: AudioSlice, tmp_path: Path) -> list[str]:
    if sl.n_samples <= 0:
        raise ValueError(f"AudioSlice {sl.audio_id!r} must have n_samples > 0")
    if sl.kind not in ("speech", "ambience", "cutaway"):
        raise ValueError(f"Unsupported AudioSlice kind {sl.kind!r} on {sl.audio_id!r}")
    if not sl.rel_path:
        raise ValueError(f"AudioSlice {sl.audio_id!r} missing rel_path")

    src_abs = _resolve_media_path(sl.rel_path)
    if not src_abs.is_file():
        raise FileNotFoundError(f"Missing source clip {src_abs} for {sl.audio_id!r}")

    dur_s = sl.n_samples / float(SAMPLE_RATE)
    src_span = max(0.0, float(sl.src_out) - float(sl.src_in))

    if sl.kind == "speech":
        chain = [
            "highpass=f=85",
            "acompressor=threshold=-20dB:ratio=2.5:attack=15:release=180:makeup=1.5",
            "loudnorm=I=-16:TP=-2.0:LRA=11",
        ]
        target_fade = 0.04
    else:
        chain = ["highpass=f=85"]
        if sl.is_slowmo_1x:
            chain.append("volume=-4dB")
        chain.append("alimiter=limit=-6dB:attack=5:release=80")
        target_fade = 0.06

    # loudnorm upsamples internally to 192 kHz; resample back to 48 kHz before sample-exact pad/trim.
    chain.extend(
        [
            f"aresample={SAMPLE_RATE}",
            "aformat=sample_fmts=fltp:channel_layouts=stereo",
            f"apad=whole_len={sl.n_samples}",
            f"atrim=start_sample=0:end_sample={sl.n_samples}",
            "asetpts=PTS-STARTPTS",
        ]
    )

    fade_d = min(target_fade, dur_s / 2.0)
    if fade_d > 0.001:
        fade_out_st = max(0.0, dur_s - fade_d)
        chain.append(f"afade=t=in:st=0:d={fade_d:.6f}")
        chain.append(f"afade=t=out:st={fade_out_st:.6f}:d={fade_d:.6f}")

    return [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-ss",
        f"{float(sl.src_in):.6f}",
        "-t",
        f"{max(0.05, src_span + 0.25):.6f}",
        "-i",
        str(src_abs),
        "-map",
        "0:a:0",
        "-vn",
        "-af",
        ",".join(chain),
        "-ar",
        str(SAMPLE_RATE),
        "-ac",
        "2",
        "-c:a",
        "flac",
        "-sample_fmt",
        "s32",
        "-bits_per_raw_sample",
        "24",
        str(tmp_path),
    ]


def render_video_slice(
    sl: VideoSlice,
    quality: str,
    *,
    preview_fallback: bool = False,
) -> Path:
    """Render and atomically cache one Stage 1 video-only slice."""
    _, _, _, _, cache_dir, _ = _quality_spec(quality)
    hsh = video_slice_hash(sl, quality, preview_fallback=preview_fallback)
    out_name = f"{sl.slice_id}_{hsh}.mp4"
    out_path = cache_dir / out_name
    if _is_cached(out_path):
        return out_path

    tmp_path = cache_dir / f".tmp_{os.getpid()}_{out_name}"
    use_stabilize = bool(sl.stabilize) and _video_source_kind(sl) == "clip"
    trf_path = (
        cache_dir / f".tmp_{os.getpid()}_{sl.slice_id}_{hsh}.trf"
        if use_stabilize
        else None
    )
    try:
        if trf_path is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            if trf_path.exists():
                trf_path.unlink()
            detect_cmd = _vidstab_detect_cmd(sl, trf_path)
            result = subprocess.run(detect_cmd, capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(
                    f"Failed vidstabdetect for video slice {sl.slice_id}:\n{result.stderr.strip()}"
                )
        cmd = _video_slice_cmd(
            sl,
            quality,
            tmp_path,
            preview_fallback=preview_fallback,
            trf_path=trf_path,
        )
        return _run_ffmpeg(cmd, tmp_path, out_path, f"video slice {sl.slice_id}")
    finally:
        if trf_path is not None and trf_path.exists():
            trf_path.unlink()


def render_audio_slice(sl: AudioSlice) -> Path:
    """Render and atomically cache one Stage 1 audio-only 48 kHz 24-bit stereo FLAC slice."""
    hsh = audio_slice_hash(sl)
    out_name = f"{sl.audio_id}_{hsh}.flac"
    out_path = paths.AUDIO_CLIPS_DIR / out_name
    if _is_cached(out_path):
        return out_path

    tmp_path = paths.AUDIO_CLIPS_DIR / f".tmp_{os.getpid()}_{out_name}"
    cmd = _audio_slice_cmd(sl, tmp_path)
    return _run_ffmpeg(cmd, tmp_path, out_path, f"audio slice {sl.audio_id}")


def render_all_slices(
    plan: CompiledPlan,
    quality: str,
    max_workers: int | None = None,
    *,
    preview_fallback: bool = False,
) -> tuple[dict[str, Path], dict[str, Path]]:
    """Render all Stage 1 video and audio slices for a CompiledPlan with bounded workers."""
    _, _, _, _, cache_dir, default_workers = _quality_spec(quality)
    workers = default_workers if max_workers is None else int(max_workers)
    if workers < 1:
        raise ValueError(f"max_workers must be >= 1 (got {workers})")

    video_slices = [sl for seg in plan.segments for sl in seg.video_edl]
    audio_slices = [
        sl for seg in plan.segments for sl in (*seg.track_a, *seg.track_b)
    ]

    video_paths: dict[str, Path] = {}
    audio_paths: dict[str, Path] = {}
    video_jobs: dict[Path, VideoSlice] = {}
    audio_jobs: dict[Path, AudioSlice] = {}
    video_targets: dict[str, Path] = {}
    audio_targets: dict[str, Path] = {}

    for sl in video_slices:
        hsh = video_slice_hash(sl, quality, preview_fallback=preview_fallback)
        target = cache_dir / f"{sl.slice_id}_{hsh}.mp4"
        video_targets[sl.slice_id] = target
        if _is_cached(target):
            video_paths[sl.slice_id] = target
        else:
            video_jobs.setdefault(target, sl)

    for sl in audio_slices:
        hsh = audio_slice_hash(sl)
        target = paths.AUDIO_CLIPS_DIR / f"{sl.audio_id}_{hsh}.flac"
        audio_targets[sl.audio_id] = target
        if _is_cached(target):
            audio_paths[sl.audio_id] = target
        else:
            audio_jobs.setdefault(target, sl)

    if video_jobs or audio_jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures: list[concurrent.futures.Future[Path]] = []
            for sl in video_jobs.values():
                futures.append(
                    pool.submit(
                        render_video_slice,
                        sl,
                        quality,
                        preview_fallback=preview_fallback,
                    )
                )
            for sl in audio_jobs.values():
                futures.append(pool.submit(render_audio_slice, sl))
            for fut in concurrent.futures.as_completed(futures):
                fut.result()

    for sl_id, target in video_targets.items():
        video_paths[sl_id] = target
    for au_id, target in audio_targets.items():
        audio_paths[au_id] = target

    return video_paths, audio_paths
