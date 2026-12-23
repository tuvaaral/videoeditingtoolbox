#!/usr/bin/env python3
"""View past the cut: one image strip per beat, from before the in point to after the out point.

The used part of the shot is marked in green; the frames before the in point and after the
out point are dimmed and marked in grey and orange. Use the strips to see action that
starts just after a cut, or that you cut in the middle of.

    python scripts/cut_context.py --segment d1_s01_intro
    python scripts/cut_context.py --day day1 --before 2 --after 6
    python scripts/cut_context.py --beat d1_s01_intro/b03
    python scripts/cut_context.py --all

Strips go to review/cut_context/{segment}__{beat}.jpg (cutaways: ..._cw0.jpg). Raw media
is only read. HLG clips are tonemapped like the vetting strips.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import vet_clips  # noqa: E402
from v2 import models, paths  # noqa: E402

DEFAULT_BEFORE_S = 2.0
DEFAULT_AFTER_S = 5.0
DEFAULT_STEP_S = 0.5
MAX_USED_FRAMES = 8  # A long used part is sampled; the context frames use the step.
COLS = 8
TILE_W, TILE_H = vet_clips.THUMB_W // 2 + 40, vet_clips.THUMB_H // 2 + 20  # 200x110
LABEL_H = 18
HEADER_H = 34

COLOR_USED = (46, 160, 67)
COLOR_BEFORE = (110, 110, 110)
COLOR_AFTER = (230, 130, 20)


@dataclass(frozen=True)
class FramePick:
    t: float  # source seconds
    region: str  # "before", "used" or "after"


@dataclass(frozen=True)
class Shot:
    """One used part of one clip: a beat, or a cutaway on a beat."""

    label: str  # file-name part, e.g. "seg__b03" or "seg__b03_cw0"
    title: str
    clip_id: str
    src_in: float
    src_out: float


def plan_frames(
    src_in: float,
    src_out: float,
    src_dur: float,
    before_s: float = DEFAULT_BEFORE_S,
    after_s: float = DEFAULT_AFTER_S,
    step_s: float = DEFAULT_STEP_S,
    max_used: int = MAX_USED_FRAMES,
) -> list[FramePick]:
    """Choose the source times to show, in order, clamped to the clip.

    Context frames sit `step_s` apart, counted outwards from the cut so that the frame
    closest to each cut is always the one at `step_s`. The used part gets its first and
    last frame (both just inside the cut) and a few between, at most `max_used`.
    """
    if step_s <= 0:
        raise ValueError("step must be > 0")
    last_ok = max(0.0, src_dur - 0.1)  # Keep clear of the EOF mismatch (editing.md rule 7).
    picks: list[FramePick] = []

    n_before = int(before_s / step_s + 1e-9)
    for k in range(n_before, 0, -1):
        t = src_in - k * step_s
        if t >= 0.0:
            picks.append(FramePick(round(t, 3), "before"))

    used_len = max(0.0, src_out - src_in)
    n_used = max(2, min(max_used, int(used_len / step_s) + 1))
    inset = min(0.05, used_len / 4)
    for i in range(n_used):
        frac = i / (n_used - 1)
        t = (src_in + inset) + frac * max(0.0, used_len - 2 * inset)
        picks.append(FramePick(round(min(t, last_ok), 3), "used"))

    n_after = int(after_s / step_s + 1e-9)
    for k in range(1, n_after + 1):
        t = src_out + k * step_s
        if t <= last_ok:
            picks.append(FramePick(round(t, 3), "after"))
    return picks


def shots_for_beat(
    seg_id: str, beat: models.Beat, raw_dur: float | None
) -> list[Shot]:
    """The beat's own shot plus one per cutaway that has a known duration."""
    out: list[Shot] = []
    if beat.type not in ("a_roll", "b_roll") or not beat.clip:
        return out
    if beat.in_s is not None and beat.out_s is not None:
        out.append(
            Shot(f"{seg_id}__{beat.id}", f"{seg_id}/{beat.id}", beat.clip, beat.in_s, beat.out_s)
        )
    for idx, cw in enumerate(beat.cutaways):
        if cw.dur == "full":
            dur = raw_dur
        elif isinstance(cw.dur, (int, float)):
            dur = float(cw.dur)
        else:
            dur = None
        if dur is None or not cw.clip:
            continue
        out.append(
            Shot(
                f"{seg_id}__{beat.id}_cw{idx}",
                f"{seg_id}/{beat.id}/cutaway[{idx}]",
                cw.clip,
                cw.in_s,
                cw.in_s + dur * cw.speed,
            )
        )
    return out


def _fmt_t(t: float) -> str:
    return f"{t:.2f}s"


def render_strip_image(
    shot: Shot, picks: Sequence[FramePick], frames: Sequence[Image.Image | None]
) -> Image.Image:
    """Compose the strip: tiles in rows of COLS, coloured by region, with a header."""
    rows = max(1, -(-len(picks) // COLS))
    width = COLS * TILE_W
    height = HEADER_H + rows * (TILE_H + LABEL_H)
    img = Image.new("RGB", (width, height), (24, 24, 24))
    draw = ImageDraw.Draw(img)
    font = vet_clips._load_font(paths.FONT_MED, 13)
    small = font
    draw.text(
        (8, 8),
        f"{shot.title}  clip {shot.clip_id}  used [{_fmt_t(shot.src_in)}, {_fmt_t(shot.src_out)}]"
        f"   green = used, grey = before the in point, orange = after the out point",
        fill=(235, 235, 235),
        font=font,
    )
    colors = {"before": COLOR_BEFORE, "used": COLOR_USED, "after": COLOR_AFTER}
    for i, (pick, frame) in enumerate(zip(picks, frames)):
        x = (i % COLS) * TILE_W
        y = HEADER_H + (i // COLS) * (TILE_H + LABEL_H)
        color = colors[pick.region]
        if frame is not None:
            tile = frame.convert("RGB").resize((TILE_W - 6, TILE_H - 6))
            if pick.region != "used":
                tile = Image.blend(tile, Image.new("RGB", tile.size, (20, 20, 20)), 0.45)
            img.paste(tile, (x + 3, y + 3))
        else:
            draw.text((x + 12, y + TILE_H // 2), "no frame", fill=(200, 80, 80), font=small)
        draw.rectangle([x + 1, y + 1, x + TILE_W - 2, y + TILE_H - 2], outline=color, width=3)
        draw.rectangle([x + 1, y + TILE_H, x + TILE_W - 2, y + TILE_H + LABEL_H - 2], fill=color)
        sign = {"before": "in ", "used": "", "after": "out "}[pick.region]
        rel = (
            pick.t - shot.src_in
            if pick.region == "before"
            else pick.t - shot.src_out
            if pick.region == "after"
            else pick.t
        )
        text = (
            f"{_fmt_t(pick.t)}"
            if pick.region == "used"
            else f"{_fmt_t(pick.t)} ({sign}{rel:+.1f})"
        )
        draw.text((x + 6, y + TILE_H + 2), text, fill=(255, 255, 255), font=small)
    return img


def make_strip(
    shot: Shot,
    tech: models.TechnicalClip,
    src_path: Path,
    out_path: Path,
    *,
    before_s: float,
    after_s: float,
    step_s: float,
    tmp_dir: Path,
) -> Path:
    picks = plan_frames(shot.src_in, shot.src_out, tech.src_dur, before_s, after_s, step_s)
    files = vet_clips._extract_frames_batched(
        src_path, [p.t for p in picks], tech.src_dur, tech.is_hlg, tmp_dir, shot.label
    )
    frames: list[Image.Image | None] = []
    for f in files:
        if f is None:
            frames.append(None)
        else:
            with Image.open(f) as im:
                frames.append(im.copy())
    img = render_strip_image(shot, picks, frames)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, quality=88)
    return out_path


def select_shots(
    units: Sequence[models.UnitTimeline],
    *,
    segment: str | None = None,
    day: str | None = None,
    beats: Sequence[str] = (),
) -> list[Shot]:
    """Pick the shots by scope (none given = all). `beats` entries are `segment/beat` or a bare beat id."""
    wanted = set(beats)
    shots: list[Shot] = []
    for unit in units:
        if day is not None and unit.unit_id != day:
            continue
        for seg in unit.segments:
            if segment is not None and seg.id != segment:
                continue
            for beat in seg.beats:
                if wanted and not ({beat.id, f"{seg.id}/{beat.id}"} & wanted):
                    continue
                raw_dur = (
                    (beat.out_s - beat.in_s) / beat.speed
                    if beat.in_s is not None and beat.out_s is not None and beat.speed > 0
                    else None
                )
                shots.extend(shots_for_beat(seg.id, beat, raw_dur))
    return shots


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    scope = p.add_argument_group("scope (one of)")
    scope.add_argument("--segment", help="segment id")
    scope.add_argument("--day", help="unit id (for example day1)")
    scope.add_argument("--beat", action="append", default=[], help="beat id or segment/beat (repeatable)")
    scope.add_argument("--all", action="store_true", help="every beat of the film")
    p.add_argument("--before", type=float, default=DEFAULT_BEFORE_S, help="seconds before the in point (default 2)")
    p.add_argument("--after", type=float, default=DEFAULT_AFTER_S, help="seconds after the out point (default 5)")
    p.add_argument("--step", type=float, default=DEFAULT_STEP_S, help="seconds between context frames (default 0.5)")
    p.add_argument("--out", type=Path, default=None, help="output folder (default review/cut_context)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not (args.segment or args.day or args.beat or args.all):
        print("Choose a scope: --segment, --day, --beat or --all.", file=sys.stderr)
        return 2
    if args.step <= 0 or args.before < 0 or args.after < 0:
        print("--step must be > 0 and --before/--after >= 0.", file=sys.stderr)
        return 2

    film = models.load_film()
    paths.RAW_MEDIA_ROOT = paths.resolve_raw_media_root(film.raw_media_root)
    units = models.load_all_units(film)
    technical = models.load_technical()

    shots = select_shots(
        units, segment=args.segment, day=args.day, beats=args.beat
    )
    if not shots:
        print("No beats match.", file=sys.stderr)
        return 1

    out_dir = args.out or (paths.REVIEW_DIR / "cut_context")
    done = 0
    with tempfile.TemporaryDirectory(prefix="cut_context_") as tmp:
        for shot in shots:
            tech = technical.get(shot.clip_id)
            if tech is None:
                print(f"skip {shot.title}: clip {shot.clip_id} not in technical.json", file=sys.stderr)
                continue
            src = paths.resolve_media_path(tech.rel_path, raw_media_root=film.raw_media_root)
            if not src.is_file():
                print(f"skip {shot.title}: media file missing ({tech.rel_path})", file=sys.stderr)
                continue
            out_path = make_strip(
                shot, tech, src, out_dir / f"{shot.label}.jpg",
                before_s=args.before, after_s=args.after, step_s=args.step, tmp_dir=Path(tmp),
            )
            print(f"{shot.title}: {out_path}")
            done += 1
    print(f"{done} strip(s) in {out_dir}")
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
