"""Stage 2/3 dual-stem audio mixer, two-tier DeepFilterNet3 denoise, EBU R128 master, and loudness verifier."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from . import paths
from .models import (
    AudioSlice,
    ClippedMusicCue,
    CompiledPlan,
    CompiledSegment,
    CrossfadePair,
    DuckWindow,
)

__all__ = [
    "SAMPLE_RATE",
    "MIN_CACHE_BYTES",
    "DENOISE_MIX",
    "DENOISE_MIX_MUSIC",
    "render_segment_stems",
    "denoise_stem_a",
    "build_stage3_filtergraph",
    "build_scope_audio_master",
    "verify_loudness",
]

SAMPLE_RATE = 48000
MIN_CACHE_BYTES = 1000
# Share of the DeepFilterNet3 output in the speech stem: 0.45 limits noise reduction to
# about 5 dB, 0.72 (under music) to about 11 dB. The rest is the untouched stem.
DENOISE_MIX = 0.45
DENOISE_MIX_MUSIC = 0.72
# Part of the cache name of a denoised stem: change it when the denoiser or its flags change.
DENOISE_TAG = "dfn3"
# deep-filter with --compensate-delay returns the input time-aligned but this much shorter.
DEEP_FILTER_TAIL_SAMPLES = 1440
HALF_PI = 1.5707963268
CLIPPED_EDGE_FADE_S = 0.25
MUSIC_DUCK_RAMP_S = 0.55
MUSIC_DENOISE_IN_S = 1.50
MUSIC_DENOISE_OUT_S = 2.00
SPEECH_MERGE_GAP_S = 0.40


def _is_cached(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > MIN_CACHE_BYTES


def _resolve_media_path(rel_path: str) -> Path:
    return paths.resolve_media_path(rel_path, prefer_project=True)


def _escape_filter_path(path: Path | str) -> str:
    return (
        str(path)
        .replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
    )


def _concat_line(path: Path) -> str:
    escaped = str(path.resolve()).replace("'", "'\\''")
    return f"file '{escaped}'"


def _db_to_lin(db: float) -> float:
    return 10.0 ** (float(db) / 20.0)


def _run_ffmpeg_atomic(
    cmd: list[str],
    tmp_path: Path,
    out_path: Path,
    label: str,
) -> Path:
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


def _segment_samples(seg: CompiledSegment) -> int:
    if seg.n_frames <= 0:
        raise ValueError(f"CompiledSegment {seg.seg_id!r} must have n_frames > 0")
    return round(seg.n_frames * SAMPLE_RATE / paths.FPS_VAL)


def _stem_hash(
    seg: CompiledSegment,
    seg_samples: int,
    audio_paths: dict[str, Path],
) -> str:
    def _slice_entry(sl: AudioSlice) -> dict[str, Any]:
        src_path = Path(audio_paths[sl.audio_id])
        st = src_path.stat()
        return {
            "audio_id": sl.audio_id,
            "kind": sl.kind,
            "start_sample": int(sl.start_sample),
            "n_samples": int(sl.n_samples),
            "gain_db": round(float(sl.gain_db), 6),
            "tl_local_start": round(float(sl.tl_local_start), 6),
            "tl_local_end": round(float(sl.tl_local_end), 6),
            "src": str(src_path),
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
        }

    payload = {
        "v": 1,
        "seg_id": seg.seg_id,
        "seg_samples": seg_samples,
        "track_a": [_slice_entry(sl) for sl in seg.track_a],
        "track_b": [_slice_entry(sl) for sl in seg.track_b],
        "duck_windows": [
            {
                "audio_id": dw.audio_id,
                "start_s": round(float(dw.start_s), 6),
                "end_s": round(float(dw.end_s), 6),
                "duck_db": round(float(dw.duck_db), 6),
                "ramp_s": round(float(dw.ramp_s), 6),
            }
            for dw in seg.duck_windows
        ],
        "crossfade_pairs": [
            {
                "out": cp.outgoing_audio_id,
                "in": cp.incoming_audio_id,
                "start_s": round(float(cp.start_s), 6),
                "end_s": round(float(cp.end_s), 6),
                "curve": cp.curve,
            }
            for cp in seg.crossfade_pairs
        ],
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:10]


def _build_track_b_volume_expr(
    sl: AudioSlice,
    duck_windows: list[DuckWindow],
    crossfade_pairs: list[CrossfadePair],
) -> str | None:
    base_lin = _db_to_lin(sl.gain_db)
    expr_parts: list[str] = []

    # Ducking strictly on standalone B-roll ("ambience"); cutaways are never ducked.
    matching_ducks = (
        [
            dw
            for dw in duck_windows
            if dw.audio_id == sl.audio_id and dw.end_s > dw.start_s
        ]
        if sl.kind == "ambience"
        else []
    )
    if matching_ducks:
        duck_dbs = {round(float(dw.duck_db), 4) for dw in matching_ducks}
        if len(duck_dbs) == 1:
            duck_lin = _db_to_lin(sl.gain_db + matching_ducks[0].duck_db)
            traps = []
            for dw in matching_ducks:
                ramp = max(0.01, float(dw.ramp_s))
                traps.append(
                    f"min(1,max(0,(t-{dw.start_s - ramp:.4f})/{ramp:.4f}))"
                    f"*min(1,max(0,({dw.end_s + ramp:.4f}-t)/{ramp:.4f}))"
                )
            duck_amt = f"min(1,{'+'.join(traps)})"
            expr_parts.append(
                f"({base_lin:.6f}-({base_lin - duck_lin:.6f})*({duck_amt}))"
            )
        else:
            weighted_traps = []
            min_ratio = 1.0
            for dw in matching_ducks:
                ratio = _db_to_lin(dw.duck_db)
                min_ratio = min(min_ratio, ratio)
                ramp = max(0.01, float(dw.ramp_s))
                trap = (
                    f"min(1,max(0,(t-{dw.start_s - ramp:.4f})/{ramp:.4f}))"
                    f"*min(1,max(0,({dw.end_s + ramp:.4f}-t)/{ramp:.4f}))"
                )
                weighted_traps.append(f"({1.0 - ratio:.6f})*({trap})")
            loss = f"min({1.0 - min_ratio:.6f},{'+'.join(weighted_traps)})"
            expr_parts.append(f"({base_lin:.6f}*(1-({loss})))")

    # Equal-power sin/cos crossfade multipliers for overlapping Track B pairs.
    xfade_factors: list[str] = []
    for cp in crossfade_pairs:
        ov_dur = float(cp.end_s) - float(cp.start_s)
        if ov_dur <= 1e-6:
            continue
        p = f"min(1,max(0,(t-{float(cp.start_s):.6f})/{ov_dur:.6f}))"
        if cp.outgoing_audio_id == sl.audio_id:
            xfade_factors.append(f"cos({HALF_PI:.10f}*{p})")
        if cp.incoming_audio_id == sl.audio_id:
            xfade_factors.append(f"sin({HALF_PI:.10f}*{p})")

    if not expr_parts and not xfade_factors:
        return None

    if not expr_parts:
        expr_parts.append(f"{base_lin:.6f}")
    expr_parts.extend(xfade_factors)
    return "*".join(expr_parts)


def _render_stem(
    slices: list[AudioSlice],
    audio_paths: dict[str, Path],
    seg_samples: int,
    out_path: Path,
    label: str,
    *,
    duck_windows: list[DuckWindow] = (),
    crossfade_pairs: list[CrossfadePair] = (),
) -> Path:
    tmp_path = out_path.parent / f".tmp_{os.getpid()}_{out_path.name}"
    flac_args = [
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
    ]

    if not slices:
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=r={SAMPLE_RATE}:cl=stereo",
            "-af",
            f"atrim=start_sample=0:end_sample={seg_samples},asetpts=PTS-STARTPTS",
            *flac_args,
            str(tmp_path),
        ]
        return _run_ffmpeg_atomic(cmd, tmp_path, out_path, label)

    input_args: list[str] = []
    fc_parts: list[str] = []
    mix_labels: list[str] = []

    for idx, sl in enumerate(slices):
        src_path = Path(audio_paths[sl.audio_id])
        input_args.extend(["-i", str(src_path)])

        chain = [
            f"aresample={SAMPLE_RATE}",
            "aformat=sample_fmts=fltp:channel_layouts=stereo",
            f"atrim=start_sample=0:end_sample={int(sl.n_samples)}",
            "asetpts=PTS-STARTPTS",
        ]
        delay_samples = max(0, int(sl.start_sample))
        if delay_samples > 0:
            chain.append(f"adelay={delay_samples}S|{delay_samples}S")

        vol_expr = _build_track_b_volume_expr(
            sl, list(duck_windows), list(crossfade_pairs)
        )
        if vol_expr is not None:
            chain.append(f"volume='{vol_expr}':eval=frame")
        elif abs(float(sl.gain_db)) > 1e-4:
            chain.append(f"volume={float(sl.gain_db):.4f}dB")

        lbl = f"[s{idx}]"
        if len(slices) == 1:
            chain.extend(
                [
                    f"apad=whole_len={seg_samples}",
                    f"atrim=start_sample=0:end_sample={seg_samples}",
                    "asetpts=PTS-STARTPTS",
                ]
            )
            fc_parts.append(f"[{idx}:a]{','.join(chain)}[out]")
        else:
            fc_parts.append(f"[{idx}:a]{','.join(chain)}{lbl}")
            mix_labels.append(lbl)

    if len(slices) > 1:
        fc_parts.append(
            f"{''.join(mix_labels)}amix=inputs={len(slices)}:duration=longest:normalize=0,"
            f"apad=whole_len={seg_samples},"
            f"atrim=start_sample=0:end_sample={seg_samples},"
            f"asetpts=PTS-STARTPTS[out]"
        )

    fc_script: Path | None = None
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".fc",
            prefix=f".tmp_{os.getpid()}_",
            dir=out_path.parent,
            delete=False,
        ) as fh:
            fh.write(";\n".join(fc_parts) + "\n")
            fc_script = Path(fh.name)

        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            *input_args,
            "-filter_complex_script",
            str(fc_script),
            "-map",
            "[out]",
            *flac_args,
            str(tmp_path),
        ]
        return _run_ffmpeg_atomic(cmd, tmp_path, out_path, label)
    finally:
        if fc_script is not None and fc_script.exists():
            fc_script.unlink()


def render_segment_stems(
    seg: CompiledSegment,
    audio_paths: dict[str, Path],
) -> tuple[Path, Path]:
    """Mix and cache separate 48 kHz 24-bit stereo FLAC stems (stem_a speech, stem_b ambience)."""
    seg_samples = _segment_samples(seg)

    for sl in (*seg.track_a, *seg.track_b):
        if sl.audio_id not in audio_paths:
            raise KeyError(
                f"Missing audio_paths entry for {sl.audio_id!r} in segment {seg.seg_id!r}"
            )
        src_path = Path(audio_paths[sl.audio_id])
        if not src_path.is_file():
            raise FileNotFoundError(
                f"Missing Stage 1 audio slice {src_path} for {sl.audio_id!r}"
            )

    hsh = _stem_hash(seg, seg_samples, audio_paths)
    stem_a = paths.AUDIO_STEMS_DIR / f"{seg.seg_id}_{hsh}_a.flac"
    stem_b = paths.AUDIO_STEMS_DIR / f"{seg.seg_id}_{hsh}_b.flac"

    if not _is_cached(stem_a):
        _render_stem(
            seg.track_a,
            audio_paths,
            seg_samples,
            stem_a,
            f"stem_a {seg.seg_id}",
        )
    if not _is_cached(stem_b):
        _render_stem(
            seg.track_b,
            audio_paths,
            seg_samples,
            stem_b,
            f"stem_b {seg.seg_id}",
            duck_windows=seg.duck_windows,
            crossfade_pairs=seg.crossfade_pairs,
        )

    return stem_a, stem_b


def denoise_stem_a(stem_a: Path, n_samples: int) -> Path:
    """Return the cached, fully denoised copy of a speech stem (DeepFilterNet3, same length)."""
    stem_a = Path(stem_a)
    out_flac = stem_a.with_name(f"{stem_a.stem}_{DENOISE_TAG}.flac")
    if _is_cached(out_flac):
        return out_flac

    df_bin = Path(paths.DEEP_FILTER_BIN)
    if not df_bin.is_file():
        raise FileNotFoundError(
            f"Missing DeepFilterNet binary: {df_bin}. Install it (see README.md), "
            "set DEEP_FILTER_BIN, or pass --fast-audio to skip denoising."
        )

    with tempfile.TemporaryDirectory(
        prefix=f".tmp_denoise_{os.getpid()}_", dir=out_flac.parent
    ) as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        in_wav = tmp_dir / "stem.wav"
        df_out_dir = tmp_dir / "out"
        tmp_flac = tmp_dir / "stem.flac"

        # deep-filter reads only 48 kHz 16-bit WAV and drops the last samples: pad the tail first.
        res_in = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(stem_a),
                "-af",
                f"aresample={SAMPLE_RATE},aformat=sample_fmts=s16:channel_layouts=stereo,"
                f"apad=pad_len={DEEP_FILTER_TAIL_SAMPLES}",
                "-c:a",
                "pcm_s16le",
                str(in_wav),
            ],
            capture_output=True,
            text=True,
        )
        if res_in.returncode != 0:
            raise RuntimeError(
                f"Failed preparing {stem_a.name} for denoising:\n{res_in.stderr.strip()}"
            )

        res_df = subprocess.run(
            [str(df_bin), "--compensate-delay", "-o", str(df_out_dir), str(in_wav)],
            capture_output=True,
            text=True,
        )
        df_wav = df_out_dir / in_wav.name
        if res_df.returncode != 0 or not df_wav.is_file():
            raise RuntimeError(
                f"DeepFilterNet failed on {stem_a.name}:\n{res_df.stderr.strip()}"
            )

        _run_ffmpeg_atomic(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(df_wav),
                "-af",
                f"apad=whole_len={n_samples},atrim=start_sample=0:end_sample={n_samples},"
                "asetpts=PTS-STARTPTS",
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                "2",
                # Same FLAC format as the stems: the concat demuxer drops files that differ.
                "-c:a",
                "flac",
                "-sample_fmt",
                "s32",
                "-bits_per_raw_sample",
                "24",
                str(tmp_flac),
            ],
            tmp_flac,
            out_flac,
            f"denoised stem {out_flac.name}",
        )
    return out_flac


def _collect_speech_windows(plan: CompiledPlan) -> list[tuple[float, float]]:
    windows: list[tuple[float, float]] = []
    for seg in plan.segments:
        for sl in seg.track_a:
            s = seg.tl_start + sl.tl_local_start
            e = seg.tl_start + sl.tl_local_end
            if e > s:
                windows.append((s, e))
    if not windows:
        return []
    windows.sort(key=lambda item: (item[0], item[1]))
    merged: list[tuple[float, float]] = [windows[0]]
    for s, e in windows[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e + SPEECH_MERGE_GAP_S:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def _cue_envelope_expr(cue: ClippedMusicCue) -> str:
    """Build 1.5s-in / 2.0s-out cue envelope, suppressing ramps on clipped scope edges."""
    if cue.clipped_start and cue.clipped_end:
        return "1"
    factors: list[str] = []
    if not cue.clipped_start:
        factors.append(
            f"min(1,max(0,(t-{cue.scope_start_s:.4f})/{MUSIC_DENOISE_IN_S:.2f}))"
        )
    if not cue.clipped_end:
        factors.append(
            f"min(1,max(0,({cue.scope_end_s:.4f}-t)/{MUSIC_DENOISE_OUT_S:.2f}))"
        )
    return "*".join(factors) if factors else "1"


def _find_outro_tl_start(plan: CompiledPlan) -> float | None:
    for seg in plan.segments:
        for sl in seg.video_edl:
            if sl.kind == "outro_card":
                return seg.tl_start + sl.tl_local_start
        if seg.unit_kind == "outro" or seg.unit_id == "outro":
            return seg.tl_start
    for u in plan.unit_starts:
        if u.get("kind") == "outro" or u.get("unit_id") == "outro":
            return float(u["tl_start"])
    return None


def build_stage3_filtergraph(
    plan: CompiledPlan,
    *,
    no_music: bool = False,
    fast_audio: bool = False,
    active_cues: list[tuple[int, ClippedMusicCue]] | None = None,
) -> str:
    """Build the pure Stage 3 FFmpeg filtergraph string for stem_a, stem_b, and music cues.

    Inputs: 0 = stem_a, 1 = stem_b, then the music cues, then (unless fast_audio) the
    denoised stem_a as the last input.
    """
    if not plan.segments:
        raise ValueError("CompiledPlan has no segments")

    scope_samples = sum(_segment_samples(seg) for seg in plan.segments)

    if active_cues is None:
        cues_with_idx: list[tuple[int, ClippedMusicCue]] = (
            []
            if no_music
            else [(2 + idx, cue) for idx, cue in enumerate(plan.music_cues)]
        )
    else:
        cues_with_idx = [] if no_music else list(active_cues)

    wet_idx = 2 + len(cues_with_idx)
    stem_fmt = f"aresample={SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo"
    stem_a_tail = (
        "[a_dry][a_wet]amix=inputs=2:duration=first:normalize=0,"
        f"apad=whole_len={scope_samples},"
        f"atrim=start_sample=0:end_sample={scope_samples},"
        "asetpts=PTS-STARTPTS[stem_a]"
    )

    fc_parts: list[str] = []
    cue_traps = [_cue_envelope_expr(cue) for _, cue in cues_with_idx]
    in_music_expr = (
        cue_traps[0]
        if len(cue_traps) == 1
        else f"min(1,{'+'.join(cue_traps)})"
        if cue_traps
        else "0"
    )

    # Stem A: dry speech blended with its DeepFilterNet3 copy (unless fast_audio=True).
    # The copy is sample-aligned, so the blend equals the denoiser's own attenuation limit.
    if fast_audio:
        fc_parts.append(
            f"[0:a]{stem_fmt},"
            f"apad=whole_len={scope_samples},"
            f"atrim=start_sample=0:end_sample={scope_samples},"
            f"asetpts=PTS-STARTPTS[stem_a]"
        )
    elif cues_with_idx:
        mix_expr = (
            f"{DENOISE_MIX:.4f}+{DENOISE_MIX_MUSIC - DENOISE_MIX:.4f}*({in_music_expr})"
        )
        fc_parts.extend(
            [
                f"[0:a]{stem_fmt},volume='1-({mix_expr})':eval=frame[a_dry]",
                f"[{wet_idx}:a]{stem_fmt},volume='{mix_expr}':eval=frame[a_wet]",
                stem_a_tail,
            ]
        )
    else:
        fc_parts.extend(
            [
                f"[0:a]{stem_fmt},volume={1.0 - DENOISE_MIX:.4f}[a_dry]",
                f"[{wet_idx}:a]{stem_fmt},volume={DENOISE_MIX:.4f}[a_wet]",
                stem_a_tail,
            ]
        )

    # Stem B: never denoised. Clean smooth ambience_duck_db attenuation during music cues.
    if cues_with_idx:
        amb_losses: list[str] = []
        min_amb_lin = 1.0
        for (_, cue), trap in zip(cues_with_idx, cue_traps):
            amb_lin = _db_to_lin(cue.ambience_duck_db)
            min_amb_lin = min(min_amb_lin, amb_lin)
            amb_losses.append(f"({1.0 - amb_lin:.6f})*({trap})")
        loss_expr = (
            amb_losses[0]
            if len(amb_losses) == 1
            else f"min({1.0 - min_amb_lin:.6f},{'+'.join(amb_losses)})"
        )
        stem_b_vol = f"1-({loss_expr})"
        fc_parts.append(
            f"[1:a]aresample={SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"volume='{stem_b_vol}':eval=frame,"
            f"apad=whole_len={scope_samples},"
            f"atrim=start_sample=0:end_sample={scope_samples},"
            f"asetpts=N/SR/TB[stem_b]"
        )
    else:
        fc_parts.append(
            f"[1:a]aresample={SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"apad=whole_len={scope_samples},"
            f"atrim=start_sample=0:end_sample={scope_samples},"
            f"asetpts=N/SR/TB[stem_b]"
        )

    mix_labels = ["[stem_a]", "[stem_b]"]
    speech_windows = _collect_speech_windows(plan) if cues_with_idx else []
    outro_tl_start = _find_outro_tl_start(plan) if cues_with_idx else None

    for mc_idx, (input_idx, cue) in enumerate(cues_with_idx):
        dur = max(0.05, float(cue.scope_end_s) - float(cue.scope_start_s))
        fin = CLIPPED_EDGE_FADE_S if cue.clipped_start else float(cue.fade_in_s)
        fout = CLIPPED_EDGE_FADE_S if cue.clipped_end else float(cue.fade_out_s)
        if fin + fout > dur:
            scale = dur / (fin + fout) if (fin + fout) > 0 else 1.0
            fin *= scale
            fout *= scale

        base_lin = _db_to_lin(cue.base_gain_db)
        duck_lin = _db_to_lin(cue.duck_gain_db)

        local_sw: list[tuple[float, float]] = []
        for ss, ee in speech_windows:
            if ee > cue.scope_start_s and ss < cue.scope_end_s:
                local_sw.append(
                    (max(0.0, ss - cue.scope_start_s), min(dur, ee - cue.scope_start_s))
                )

        if local_sw:
            traps = [
                f"min(1,max(0,(t-{s - MUSIC_DUCK_RAMP_S:.4f})/{MUSIC_DUCK_RAMP_S:.2f}))"
                f"*min(1,max(0,({e + MUSIC_DUCK_RAMP_S:.4f}-t)/{MUSIC_DUCK_RAMP_S:.2f}))"
                for s, e in local_sw
            ]
            duck_amt = traps[0] if len(traps) == 1 else f"min(1,{'+'.join(traps)})"
            vol_expr = f"{base_lin:.4f}-({base_lin - duck_lin:.4f})*({duck_amt})"
        else:
            vol_expr = f"{base_lin:.4f}"

        if cue.outro_in_scope and cue.outro_swell_db is not None:
            outro_st = (
                max(0.0, outro_tl_start - cue.scope_start_s)
                if outro_tl_start is not None
                else max(0.0, dur - 1.5)
            )
            outro_lin = _db_to_lin(cue.outro_swell_db)
            swell = f"min(1,max(0,(t-{outro_st - 2.5:.4f})/2.50))"
            vol_expr = f"({vol_expr})+({outro_lin - base_lin:.4f})*({swell})"

        delay_samples = max(0, round(float(cue.scope_start_s) * SAMPLE_RATE))
        delay_filter = (
            f"adelay={delay_samples}S|{delay_samples}S,"
            if delay_samples > 0
            else ""
        )
        fade_out_st = max(0.0, dur - fout)
        mc_lbl = f"[mc{mc_idx}]"
        fc_parts.append(
            f"[{input_idx}:a]atrim=0:{dur:.6f},asetpts=PTS-STARTPTS,"
            f"loudnorm=I=-16:TP=-2:LRA=11,"
            f"aresample={SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"volume='{vol_expr}':eval=frame,"
            f"afade=t=in:st=0:d={fin:.4f},"
            f"afade=t=out:st={fade_out_st:.4f}:d={fout:.4f},"
            f"{delay_filter}apad=whole_len={scope_samples},"
            f"atrim=start_sample=0:end_sample={scope_samples},"
            f"asetpts=N/SR/TB{mc_lbl}"
        )
        mix_labels.append(mc_lbl)

    fc_parts.append(
        f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0,"
        f"apad=whole_len={scope_samples},"
        f"atrim=start_sample=0:end_sample={scope_samples},"
        f"asetpts=N/SR/TB[mixed]"
    )
    return ";\n".join(fc_parts)


def _parse_loudnorm_json(stderr: str) -> dict[str, Any]:
    js_start = stderr.rfind("{")
    js_end = stderr.rfind("}") + 1
    if js_start == -1 or js_end <= js_start:
        raise RuntimeError(f"Failed to parse loudnorm JSON from FFmpeg output:\n{stderr.strip()}")
    try:
        data = json.loads(stderr[js_start:js_end])
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid loudnorm JSON ({exc}):\n{stderr[js_start:js_end]}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"Expected JSON object from loudnorm, got {type(data).__name__}")
    return data


def _is_silent_loudnorm(stats: dict[str, Any]) -> bool:
    return str(stats.get("input_i", "")).strip() == "-inf"


def _render_silent_aac(scope_samples: int, tmp_m4a: Path, out_m4a: Path) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"anullsrc=r={SAMPLE_RATE}:cl=stereo",
        "-af",
        f"atrim=start_sample=0:end_sample={scope_samples},asetpts=PTS-STARTPTS",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-ar",
        str(SAMPLE_RATE),
        "-ac",
        "2",
        "-movflags",
        "+faststart",
        str(tmp_m4a),
    ]
    return _run_ffmpeg_atomic(cmd, tmp_m4a, out_m4a, f"silent audio master {out_m4a.name}")


def build_scope_audio_master(
    plan: CompiledPlan,
    stem_pairs: list[tuple[Path, Path]],
    out_m4a: Path,
    fast_preview: bool = False,
    no_music: bool = False,
    fast_audio: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Run Stage 3 decode-concat filtering and EBU R128 mastering to 48 kHz stereo AAC 256k."""
    if not plan.segments:
        raise ValueError("CompiledPlan has no segments")
    if len(stem_pairs) != len(plan.segments):
        raise ValueError(
            f"stem_pairs length ({len(stem_pairs)}) does not match segments ({len(plan.segments)})"
        )

    for seg, (sa, sb) in zip(plan.segments, stem_pairs):
        if not Path(sa).is_file():
            raise FileNotFoundError(f"Missing stem_a for {seg.seg_id}: {sa}")
        if not Path(sb).is_file():
            raise FileNotFoundError(f"Missing stem_b for {seg.seg_id}: {sb}")

    # Segments without speech have a silent stem_a: reuse it instead of denoising silence.
    wet_stems: list[Path] = []
    if not fast_audio:
        wet_stems = [
            denoise_stem_a(Path(sa), _segment_samples(seg)) if seg.track_a else Path(sa)
            for seg, (sa, _) in zip(plan.segments, stem_pairs)
        ]

    cue_inputs: list[str] = []
    active_cues: list[tuple[int, ClippedMusicCue]] = []
    if not no_music:
        for idx, cue in enumerate(plan.music_cues):
            mpath = _resolve_media_path(cue.file)
            if not mpath.is_file():
                raise FileNotFoundError(
                    f"Missing music track {mpath} for cue {cue.id!r}"
                )
            cue_inputs.extend(["-ss", f"{float(cue.start_offset_s):.6f}", "-i", str(mpath)])
            active_cues.append((2 + idx, cue))

    scope_samples = sum(_segment_samples(seg) for seg in plan.segments)
    out_m4a = Path(out_m4a)
    out_m4a.parent.mkdir(parents=True, exist_ok=True)
    tmp_m4a = out_m4a.parent / f".tmp_{os.getpid()}_{out_m4a.name}"

    fc_text = build_stage3_filtergraph(
        plan,
        no_music=no_music,
        fast_audio=fast_audio,
        active_cues=active_cues,
    )

    with tempfile.TemporaryDirectory(
        prefix=f".tmp_stage3_{os.getpid()}_", dir=out_m4a.parent
    ) as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        stems_a_txt = tmp_dir / "stems_a.txt"
        stems_b_txt = tmp_dir / "stems_b.txt"
        fc_path = tmp_dir / "stage3.fc"
        mixed_wav = tmp_dir / "mixed.wav"

        stems_a_txt.write_text(
            "\n".join(_concat_line(Path(sa)) for sa, _ in stem_pairs) + "\n",
            encoding="utf-8",
        )
        stems_b_txt.write_text(
            "\n".join(_concat_line(Path(sb)) for _, sb in stem_pairs) + "\n",
            encoding="utf-8",
        )
        fc_path.write_text(fc_text + "\n", encoding="utf-8")

        wet_inputs: list[str] = []
        if wet_stems:
            stems_wet_txt = tmp_dir / "stems_a_denoised.txt"
            stems_wet_txt.write_text(
                "\n".join(_concat_line(wet) for wet in wet_stems) + "\n",
                encoding="utf-8",
            )
            wet_inputs = ["-f", "concat", "-safe", "0", "-i", str(stems_wet_txt)]

        stage3_cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(stems_a_txt),
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(stems_b_txt),
            *cue_inputs,
            *wet_inputs,
            "-filter_complex_script",
            str(fc_path),
            "-map",
            "[mixed]",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "2",
            "-c:a",
            "pcm_s24le",
            str(mixed_wav),
        ]
        res3 = subprocess.run(stage3_cmd, capture_output=True, text=True)
        if res3.returncode != 0:
            raise RuntimeError(f"Stage 3 audio mix failed:\n{res3.stderr.strip()}")

        if fast_preview:
            p_fast = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "info",
                    "-i",
                    str(mixed_wav),
                    "-af",
                    f"loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json,aresample={SAMPLE_RATE},"
                    f"asetpts=N/SR/TB,atrim=start_sample=0:end_sample={scope_samples},asetpts=N/SR/TB",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "256k",
                    "-ar",
                    str(SAMPLE_RATE),
                    "-ac",
                    "2",
                    "-movflags",
                    "+faststart",
                    str(tmp_m4a),
                ],
                capture_output=True,
                text=True,
            )
            stats = _parse_loudnorm_json(p_fast.stderr) if "{" in p_fast.stderr else {}
            if _is_silent_loudnorm(stats):
                if tmp_m4a.exists():
                    tmp_m4a.unlink()
                _render_silent_aac(scope_samples, tmp_m4a, out_m4a)
                return out_m4a, {
                    "silent": True,
                    "mode": "silent",
                    "scope_samples": scope_samples,
                    "scope_dur_s": scope_samples / float(SAMPLE_RATE),
                    "fast_preview": fast_preview,
                    "no_music": no_music,
                    "fast_audio": fast_audio,
                    "input_i": stats.get("input_i", "-inf"),
                    "input_tp": stats.get("input_tp", "-inf"),
                    "loudnorm": stats,
                }
            if p_fast.returncode != 0:
                if tmp_m4a.exists():
                    tmp_m4a.unlink()
                raise RuntimeError(
                    f"Fast-preview loudnorm failed:\n{p_fast.stderr.strip()}"
                )
            os.replace(tmp_m4a, out_m4a)
            return out_m4a, {
                "silent": False,
                "mode": "single_pass",
                "scope_samples": scope_samples,
                "scope_dur_s": scope_samples / float(SAMPLE_RATE),
                "fast_preview": fast_preview,
                "no_music": no_music,
                "fast_audio": fast_audio,
                "input_i": stats.get("input_i"),
                "input_tp": stats.get("input_tp"),
                "loudnorm": stats,
            }

        # Pass 1 EBU R128 analysis
        p1 = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "info",
                "-i",
                str(mixed_wav),
                "-af",
                "loudnorm=I=-14:TP=-2.0:LRA=11:print_format=json",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
        )
        if p1.returncode != 0:
            raise RuntimeError(f"Pass-1 loudnorm failed:\n{p1.stderr.strip()}")
        stats = _parse_loudnorm_json(p1.stderr)

        if _is_silent_loudnorm(stats):
            _render_silent_aac(scope_samples, tmp_m4a, out_m4a)
            return out_m4a, {
                "silent": True,
                "mode": "silent",
                "scope_samples": scope_samples,
                "scope_dur_s": scope_samples / float(SAMPLE_RATE),
                "fast_preview": fast_preview,
                "no_music": no_music,
                "fast_audio": fast_audio,
                "input_i": stats.get("input_i", "-inf"),
                "input_tp": stats.get("input_tp", "-inf"),
                "loudnorm": stats,
            }

        ln2 = (
            f"loudnorm=I=-14:TP=-2.0:LRA=11:linear=true:"
            f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
            f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
            f"offset={stats['target_offset']},"
            f"aresample={SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"alimiter=limit=-2.0dB:attack=2:release=50:level=disabled:latency=true,"
            f"asetpts=N/SR/TB,atrim=start_sample=0:end_sample={scope_samples},asetpts=N/SR/TB"
        )
        p2_cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(mixed_wav),
            "-af",
            ln2,
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(tmp_m4a),
        ]
        _run_ffmpeg_atomic(p2_cmd, tmp_m4a, out_m4a, f"pass-2 loudnorm {out_m4a.name}")
        return out_m4a, {
            "silent": False,
            "mode": "two_pass",
            "scope_samples": scope_samples,
            "scope_dur_s": scope_samples / float(SAMPLE_RATE),
            "fast_preview": fast_preview,
            "no_music": no_music,
            "fast_audio": fast_audio,
            "input_i": stats.get("input_i"),
            "input_tp": stats.get("input_tp"),
            "loudnorm": stats,
        }


def verify_loudness(
    media_path: Path,
    target_lufs: float = -14.0,
    tol_lufs: float = 0.5,
    max_tp_db: float = -1.0,
    expect_silent: bool = False,
) -> dict[str, Any]:
    """Measure integrated LUFS and true peak via FFmpeg ebur128 and assert delivery targets."""
    media_path = Path(media_path)
    if not media_path.is_file():
        raise FileNotFoundError(f"Missing media file for loudness check: {media_path}")

    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "info",
            "-i",
            str(media_path),
            "-vn",
            "-af",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ebur128 measurement failed for {media_path}:\n{proc.stderr.strip()}"
        )

    summary_idx = proc.stderr.rfind("Summary:")
    tail = proc.stderr[summary_idx:] if summary_idx != -1 else proc.stderr
    i_match = re.search(r"\bI:\s*(-?\d+(?:\.\d+)?|-?inf)\s*LUFS", tail)
    tp_match = re.search(r"\bPeak:\s*(-?\d+(?:\.\d+)?|-?inf)\s*dBFS", tail)
    if not i_match or not tp_match:
        raise RuntimeError(
            f"Could not parse ebur128 summary for {media_path}:\n{tail.strip()}"
        )

    integrated_lufs = float(i_match.group(1))
    true_peak_db = float(tp_match.group(1))

    if not expect_silent:
        if (
            not math.isfinite(integrated_lufs)
            or abs(integrated_lufs - target_lufs) > tol_lufs
        ):
            raise RuntimeError(
                f"Loudness out of range for {media_path}: "
                f"I={integrated_lufs:.2f} LUFS (expected {target_lufs:.2f} ± {tol_lufs:.2f} LUFS)"
            )
        if true_peak_db > max_tp_db:
            raise RuntimeError(
                f"True peak too high for {media_path}: "
                f"TP={true_peak_db:.2f} dBFS (max {max_tp_db:.2f} dBFS)"
            )

    return {
        "media_path": str(media_path),
        "integrated_lufs": integrated_lufs,
        "true_peak_db": true_peak_db,
        "target_lufs": target_lufs,
        "tol_lufs": tol_lufs,
        "max_tp_db": max_tp_db,
        "expect_silent": expect_silent,
        "passed": True,
    }
