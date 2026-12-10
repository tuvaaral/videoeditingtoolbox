#!/usr/bin/env python3
"""Generate per-day contact sheets and 1 fps visual vetting strips.

Reads raw media strictly read-only, applies HLG->Rec.709 tonemapping on HLG
clips, skips existing outputs unless --force is passed, and cleans up all
temporary frame JPEGs under cache/vetting/_tmp/.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from v2 import models, paths  # noqa: E402

THUMB_W = 320
THUMB_H = 180
STRIP_COLS = 6
STRIP_HEADER_H = 44
CONTACT_INFO_W = 340
CONTACT_BANNER_H = 52
CONTACT_ROW_GAP = 6
BATCH_INPUTS = 16
LONG_USED_THRESHOLD_S = 18.0


def hlg_tonemap_filter(is_hlg: bool) -> str:
    """Return the FFmpeg color/tonemap filter for HLG or SDR clips."""
    if is_hlg:
        return (
            "zscale=t=linear:npl=300,format=gbrpf32le,"
            "zscale=p=bt709,tonemap=tonemap=hable:desat=0,"
            "zscale=t=bt709:m=bt709:r=tv,format=yuv420p,"
            "eq=contrast=1.03:brightness=0.02:saturation=0.95"
        )
    return "eq=contrast=1.03:saturation=1.04"


def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(path, size=size)
    except OSError:
        return ImageFont.load_default()


def _format_tod(tod: str) -> str:
    if len(tod) == 6 and tod.isdigit():
        return f"{tod[0:2]}:{tod[2:4]}:{tod[4:6]}"
    return tod


def _format_date(date: str) -> str:
    if len(date) == 8 and date.isdigit():
        return f"{date[0:4]}-{date[4:6]}-{date[6:8]}"
    return date


def _draw_badge(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.ImageFont,
    fg: tuple[int, int, int],
    bg: tuple[int, int, int],
    pad_x: int = 6,
    pad_y: int = 3,
) -> int:
    """Draw a filled rectangular label badge and return its right x coordinate."""
    x, y = xy
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    rect = [x, y, x + tw + pad_x * 2, y + th + pad_y * 2]
    draw.rectangle(rect, fill=bg)
    draw.text((x + pad_x - bbox[0], y + pad_y - bbox[1]), text, font=font, fill=fg)
    return rect[2]


def _extract_single_frame(
    src_path: Path,
    ts: float,
    dur: float,
    vf: str,
    out_jpg: Path,
) -> bool:
    """Extract a single frame at ts (with safe EOF fallback) via FFmpeg."""
    candidates = [ts, max(0.0, dur - 0.35), 0.0]
    seen: set[float] = set()
    for cand in candidates:
        t = round(max(0.0, cand), 3)
        if t in seen:
            continue
        seen.add(t)
        cmd = [
            "ffmpeg",
            "-y",
            "-threads",
            "2",
            "-ss",
            f"{t:.3f}",
            "-i",
            str(src_path),
            "-frames:v",
            "1",
            "-vf",
            vf,
            "-q:v",
            "3",
            str(out_jpg),
        ]
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if res.returncode == 0 and out_jpg.exists() and out_jpg.stat().st_size > 0:
            return True
    return False


def _extract_frames_batched(
    src_path: Path,
    times: list[float],
    dur: float,
    is_hlg: bool,
    tmp_dir: Path,
    prefix: str,
) -> list[Path | None]:
    """Extract frames for all timestamps using batched multi-input FFmpeg calls."""
    if not src_path.exists():
        raise FileNotFoundError(f"Raw media file not found: {src_path}")

    vf = f"{hlg_tonemap_filter(is_hlg)},scale={THUMB_W}:{THUMB_H}:flags=lanczos"
    outputs: list[Path] = [tmp_dir / f"{prefix}_{idx:04d}.jpg" for idx in range(len(times))]

    for start in range(0, len(times), BATCH_INPUTS):
        chunk_t = times[start : start + BATCH_INPUTS]
        chunk_out = outputs[start : start + BATCH_INPUTS]
        cmd = ["ffmpeg", "-y", "-threads", "2"]
        for ts in chunk_t:
            cmd.extend(["-ss", f"{ts:.3f}", "-i", str(src_path)])
        for idx, out_jpg in enumerate(chunk_out):
            cmd.extend(
                [
                    "-map",
                    f"{idx}:v:0",
                    "-frames:v",
                    "1",
                    "-vf",
                    vf,
                    "-q:v",
                    "3",
                    str(out_jpg),
                ]
            )
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        for ts, out_jpg in zip(chunk_t, chunk_out):
            if not out_jpg.exists() or out_jpg.stat().st_size == 0:
                _extract_single_frame(src_path, ts, dur, vf, out_jpg)

    return [p if p.exists() and p.stat().st_size > 0 else None for p in outputs]


def _strip_timestamps(dur: float, step: float) -> list[float]:
    times: list[float] = []
    max_t = max(0.0, dur - 0.15)
    t = 0.0
    while t <= max_t + 1e-6:
        times.append(round(t, 3))
        t += step
    if not times:
        times = [0.0]
    return times


def _contact_timestamps(dur: float) -> list[float]:
    if dur <= 0.6:
        return [0.0, round(dur * 0.5, 3), round(max(0.0, dur - 0.1), 3)]
    max_t = max(0.0, dur - 0.25)
    return [round(max(0.0, min(max_t, dur * frac)), 3) for frac in (0.15, 0.50, 0.85)]


def render_strip(
    cid: str,
    tech: models.TechnicalClip,
    ed: models.EditorialClip,
    cues: list[models.SourceSubtitleCue],
    step: float,
    tmp_root: Path,
    force: bool = False,
) -> tuple[str, Path, bool]:
    """Render one labeled multi-row strip JPEG for a clip. Returns (cid, out_path, rendered)."""
    out_path = paths.VETTING_STRIPS_DIR / f"{cid}_1fps.jpg"
    if out_path.exists() and out_path.stat().st_size > 0 and not force:
        return cid, out_path, False

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"strip_{cid}_", dir=tmp_root))

    try:
        times = _strip_timestamps(tech.src_dur, step)
        src_path = paths.resolve_media_path(tech.rel_path)
        frames = _extract_frames_batched(
            src_path=src_path,
            times=times,
            dur=tech.src_dur,
            is_hlg=tech.is_hlg,
            tmp_dir=tmp_dir,
            prefix=cid,
        )

        cols = min(STRIP_COLS, len(times))
        rows = math.ceil(len(times) / cols)
        canvas_w = max(cols * THUMB_W, 640)
        canvas_h = STRIP_HEADER_H + rows * THUMB_H
        canvas = Image.new("RGB", (canvas_w, canvas_h), (16, 18, 22))
        draw = ImageDraw.Draw(canvas)

        font_header = _load_font(paths.FONT_BOLD, 17)
        font_ts = _load_font(paths.FONT_BOLD, 15)

        draw.rectangle([0, 0, canvas_w, STRIP_HEADER_H], fill=(24, 27, 34))
        has_speech = tech.has_speech_raw or bool(cues)
        hdr_tag = "HLG" if tech.is_hlg else "SDR"
        used_tag = "USED" if ed.used_in_v1 else "NEW"
        speech_tag = f"SPEECH({len(cues)})" if has_speech else "no speech"
        header_text = (
            f"{cid}  |  {tech.src_dur:.1f}s  |  {tech.cam}  |  {hdr_tag}  |  "
            f"{used_tag}  |  {speech_tag}  |  step={step:g}s  |  {tech.filename}"
        )
        draw.text((12, 12), header_text, font=font_header, fill=(235, 240, 248))

        for idx, (ts, frame_path) in enumerate(zip(times, frames)):
            row, col = divmod(idx, cols)
            x0 = col * THUMB_W
            y0 = STRIP_HEADER_H + row * THUMB_H
            if frame_path is not None:
                with Image.open(frame_path) as im:
                    canvas.paste(im.convert("RGB"), (x0, y0))
            else:
                draw.rectangle([x0, y0, x0 + THUMB_W, y0 + THUMB_H], fill=(35, 20, 20))
            _draw_badge(
                draw,
                (x0 + 5, y0 + 5),
                f"{ts:.1f}s",
                font_ts,
                fg=(255, 240, 95),
                bg=(10, 12, 16),
                pad_x=6,
                pad_y=3,
            )

        canvas.save(out_path, quality=88, optimize=True)
        return cid, out_path, True
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _extract_day_clip_frames(
    cid: str,
    tech: models.TechnicalClip,
    tmp_dir: Path,
) -> tuple[str, list[float], list[Path | None]]:
    times = _contact_timestamps(tech.src_dur)
    src_path = paths.resolve_media_path(tech.rel_path)
    frames = _extract_frames_batched(
        src_path=src_path,
        times=times,
        dur=tech.src_dur,
        is_hlg=tech.is_hlg,
        tmp_dir=tmp_dir,
        prefix=cid,
    )
    return cid, times, frames


def render_day_contact(
    day_num: int,
    day_clips: list[
        tuple[
            str,
            models.TechnicalClip,
            models.EditorialClip,
            list[models.SourceSubtitleCue],
        ]
    ],
    executor: concurrent.futures.ThreadPoolExecutor,
    tmp_root: Path,
    force: bool = False,
) -> tuple[int, Path, bool]:
    """Render dayNN_contact.jpg showing 3 labeled thumbnails per clip in the day."""
    out_path = paths.VETTING_DIR / f"day{day_num:02d}_contact.jpg"
    if out_path.exists() and out_path.stat().st_size > 0 and not force:
        return day_num, out_path, False

    if not day_clips:
        raise ValueError(f"No clips found for day {day_num}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"day{day_num:02d}_", dir=tmp_root))

    try:
        futures = {
            executor.submit(_extract_day_clip_frames, cid, tech, tmp_dir): cid
            for cid, tech, _ed, _cues in day_clips
        }
        extracted: dict[str, tuple[list[float], list[Path | None]]] = {}
        for fut in concurrent.futures.as_completed(futures):
            cid, times, frames = fut.result()
            extracted[cid] = (times, frames)

        row_stride = THUMB_H + CONTACT_ROW_GAP
        canvas_w = CONTACT_INFO_W + 3 * THUMB_W
        canvas_h = CONTACT_BANNER_H + len(day_clips) * row_stride
        canvas = Image.new("RGB", (canvas_w, canvas_h), (14, 16, 20))
        draw = ImageDraw.Draw(canvas)

        font_banner = _load_font(paths.FONT_BOLD, 20)
        font_cid = _load_font(paths.FONT_BOLD, 22)
        font_meta = _load_font(paths.FONT_MED, 15)
        font_small = _load_font(paths.FONT_MED, 13)
        font_badge = _load_font(paths.FONT_BOLD, 13)

        date_str = _format_date(day_clips[0][1].date)
        n_used = sum(1 for _, _, ed, _ in day_clips if ed.used_in_v1)
        n_new = len(day_clips) - n_used
        n_speech = sum(1 for _, tech, _, cues in day_clips if tech.has_speech_raw or cues)

        draw.rectangle([0, 0, canvas_w, CONTACT_BANNER_H], fill=(24, 28, 36))
        banner = (
            f"DAY {day_num:02d} ({date_str})  —  {len(day_clips)} clips  "
            f"({n_used} USED, {n_new} NEW, {n_speech} SPEECH)"
        )
        draw.text((14, 14), banner, font=font_banner, fill=(242, 245, 250))

        for row_idx, (cid, tech, ed, cues) in enumerate(day_clips):
            y0 = CONTACT_BANNER_H + row_idx * row_stride
            draw.rectangle([0, y0, CONTACT_INFO_W - 2, y0 + THUMB_H], fill=(24, 27, 33))

            x_next = 12
            bbox = draw.textbbox((0, 0), cid, font=font_cid)
            draw.text((x_next, y0 + 12), cid, font=font_cid, fill=(250, 252, 255))
            x_next += (bbox[2] - bbox[0]) + 12

            if ed.used_in_v1:
                x_next = _draw_badge(
                    draw, (x_next, y0 + 14), "USED", font_badge, (240, 255, 245), (34, 118, 68)
                )
            else:
                x_next = _draw_badge(
                    draw, (x_next, y0 + 14), "NEW", font_badge, (255, 250, 235), (185, 112, 18)
                )

            if tech.is_hlg:
                _draw_badge(
                    draw, (x_next + 8, y0 + 14), "HLG", font_badge, (230, 250, 255), (28, 108, 158)
                )
            else:
                _draw_badge(
                    draw, (x_next + 8, y0 + 14), "SDR", font_badge, (210, 215, 224), (58, 64, 76)
                )

            draw.text(
                (12, y0 + 48),
                f"{tech.src_dur:.1f}s   |   {tech.cam}   |   {tech.width}x{tech.height}",
                font=font_meta,
                fill=(220, 226, 235),
            )

            has_speech = tech.has_speech_raw or bool(cues)
            if has_speech:
                sp_text = f"SPEECH ({len(cues)} cues)" if cues else "SPEECH"
                sp_color = (110, 232, 175)
            else:
                sp_text = "no speech"
                sp_color = (128, 134, 146)
            draw.text((12, y0 + 78), sp_text, font=font_meta, fill=sp_color)

            draw.text(
                (12, y0 + 108),
                f"time {_format_tod(tech.tod)}   |   rating {ed.rating}",
                font=font_small,
                fill=(165, 172, 184),
            )
            fname = tech.filename if len(tech.filename) <= 34 else tech.filename[:31] + "..."
            draw.text((12, y0 + 134), fname, font=font_small, fill=(140, 148, 160))

            times, frames = extracted[cid]
            for j, (ts, frame_path) in enumerate(zip(times, frames)):
                x0 = CONTACT_INFO_W + j * THUMB_W
                if frame_path is not None:
                    with Image.open(frame_path) as im:
                        canvas.paste(im.convert("RGB"), (x0, y0))
                else:
                    draw.rectangle([x0, y0, x0 + THUMB_W, y0 + THUMB_H], fill=(35, 20, 20))
                _draw_badge(
                    draw,
                    (x0 + 5, y0 + 5),
                    f"{ts:.1f}s",
                    font_badge,
                    fg=(255, 240, 95),
                    bg=(10, 12, 16),
                    pad_x=5,
                    pad_y=2,
                )

        canvas.save(out_path, quality=88, optimize=True)
        return day_num, out_path, True
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _parse_days_arg(raw: str, valid_days: Iterable[int]) -> list[int]:
    valid = set(valid_days)
    out: list[int] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            day = int(token)
        except ValueError as exc:
            raise ValueError(f"Invalid day number {token!r}") from exc
        if day not in valid:
            raise ValueError(f"Unknown day {day} (valid: {sorted(valid)})")
        if day not in out:
            out.append(day)
    if not out:
        raise ValueError("--days requires at least one day number")
    return out


def _parse_clips_arg(raw: str, valid_cids: Iterable[str]) -> list[str]:
    valid = set(valid_cids)
    out: list[str] = []
    for part in raw.split(","):
        cid = part.strip()
        if not cid:
            continue
        if cid not in valid:
            raise ValueError(f"Unknown clip UID {cid!r}")
        if cid not in out:
            out.append(cid)
    if not out:
        raise ValueError("--clips requires at least one clip UID")
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate per-day contact sheets and 1 fps visual vetting strips."
    )
    days_group = parser.add_mutually_exclusive_group()
    days_group.add_argument(
        "--days",
        type=str,
        default=None,
        help="Comma-separated day numbers to render contact sheets for (e.g. 1,2,3).",
    )
    days_group.add_argument(
        "--all-days",
        action="store_true",
        help="Render contact sheets for all days in library/editorial.json.",
    )
    parser.add_argument(
        "--clips",
        type=str,
        default=None,
        help="Comma-separated clip UIDs to render strips for (e.g. c005,c012).",
    )
    parser.add_argument(
        "--all-strips",
        action="store_true",
        help="Render strips for all clips in library/technical.json.",
    )
    parser.add_argument(
        "--unused-and-long",
        action="store_true",
        help="Render strips for all unused clips plus used clips longer than 18.0s.",
    )
    parser.add_argument(
        "--step",
        type=float,
        default=1.0,
        help="Sampling step in seconds for strips (default: 1.0).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Maximum concurrent FFmpeg workers (default: 4).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-render outputs even if non-empty JPEGs already exist.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.step <= 0:
        parser.error("--step must be > 0")
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if not any([args.days, args.all_days, args.clips, args.all_strips, args.unused_and_long]):
        parser.error(
            "Specify at least one of --days, --all-days, --clips, --all-strips, or --unused-and-long"
        )

    if paths.FILM_JSON.is_file():
        film = models.load_film()
        paths.RAW_MEDIA_ROOT = paths.resolve_raw_media_root(film.raw_media_root)

    paths.ensure_dirs()
    technical, editorial, subtitles_source = models.load_library()

    ordered_cids = sorted(technical.keys(), key=lambda c: technical[c].idx)
    available_days = sorted({ed.day_num for ed in editorial.values()})

    target_days: list[int] = []
    if args.all_days:
        target_days = available_days
    elif args.days:
        try:
            target_days = _parse_days_arg(args.days, available_days)
        except ValueError as exc:
            parser.error(str(exc))

    strip_set: set[str] = set()
    if args.all_strips:
        strip_set.update(ordered_cids)
    if args.unused_and_long:
        for cid in ordered_cids:
            if (not editorial[cid].used_in_v1) or (technical[cid].src_dur > LONG_USED_THRESHOLD_S):
                strip_set.add(cid)
    if args.clips:
        try:
            strip_set.update(_parse_clips_arg(args.clips, technical.keys()))
        except ValueError as exc:
            parser.error(str(exc))

    target_strips = [cid for cid in ordered_cids if cid in strip_set]
    tmp_root = paths.VETTING_DIR / "_tmp"

    try:
        if target_days:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
                for day_num in target_days:
                    day_clips = [
                        (cid, technical[cid], editorial[cid], subtitles_source.get(cid, []))
                        for cid in ordered_cids
                        if editorial[cid].day_num == day_num
                    ]
                    _, out_path, rendered = render_day_contact(
                        day_num=day_num,
                        day_clips=day_clips,
                        executor=executor,
                        tmp_root=tmp_root,
                        force=args.force,
                    )
                    status = "rendered" if rendered else "skipped (exists)"
                    print(f"[day {day_num:02d}] {status}: {out_path}")

        if target_strips:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = [
                    executor.submit(
                        render_strip,
                        cid,
                        technical[cid],
                        editorial[cid],
                        subtitles_source.get(cid, []),
                        args.step,
                        tmp_root,
                        args.force,
                    )
                    for cid in target_strips
                ]
                for fut in concurrent.futures.as_completed(futures):
                    cid, out_path, rendered = fut.result()
                    status = "rendered" if rendered else "skipped (exists)"
                    print(f"[strip {cid}] {status}: {out_path}")
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
