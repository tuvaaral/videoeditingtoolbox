#!/usr/bin/env python3
"""Check which beats reuse footage from an earlier film.

Every beat (and cutaway) is compared with a finished video file by frame fingerprints:
5 fps, 32x18, grey, rank-normalised (so a different grade, tonemap or brightness does not
matter). A beat is flagged only when at least 4 consecutive frames match above 0.85 at a
steady time offset in the earlier film; one similar frame is never a match.

    python scripts/check_overlap.py --video /path/to/earlier_film.mp4
    python scripts/check_overlap.py --video earlier.mp4 --segment d1_s01_intro --json overlap.json

Fingerprints are cached in cache/fingerprints/ (the earlier film once, each beat by its
source window). Exit code: 0 = no beat flagged, 1 = at least one flagged, 2 = usage error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from v2 import models, paths  # noqa: E402

FP_FPS = 5.0
FP_W, FP_H = 32, 18
FP_DIM = FP_W * FP_H
FP_VERSION = "v1"
MATCH_THRESHOLD = 0.85
MIN_RUN_FRAMES = 4
OFFSET_SLACK = 1  # Frames of play in the offset: the 5 fps sample grids of two files differ in phase.
FLAT_STD = 2.0  # A frame with less spread than this (0-255) has no structure to match.


@dataclass
class Match:
    shot_id: str
    clip_id: str
    src_in: float
    src_out: float
    film_start_s: float
    film_end_s: float
    run_frames: int
    mean_sim: float
    max_sim: float


@dataclass
class Item:
    """One thing to compare: a beat or a cutaway, in source-clip seconds."""

    shot_id: str
    clip_id: str
    rel_path: str
    src_in: float
    src_out: float
    speed: float
    crop: str | None


# ---------------------------------------------------------------------------
# Fingerprints
# ---------------------------------------------------------------------------


def rank_normalise(frames: np.ndarray) -> np.ndarray:
    """Turn grey frames (n, FP_DIM) into unit vectors of their pixel ranks.

    Ranks (ties share their mean rank) make the comparison independent of brightness,
    contrast and any monotonic grade. A frame without structure becomes the zero vector,
    which matches nothing.
    """
    x = np.asarray(frames, dtype=np.float64).reshape(len(frames), -1)
    out = np.zeros_like(x)
    for i, row in enumerate(x):
        if row.std() < FLAT_STD:
            continue
        _, inv, cnt = np.unique(row, return_inverse=True, return_counts=True)
        ranks = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
        ranks -= ranks.mean()
        norm = np.linalg.norm(ranks)
        if norm > 0:
            out[i] = ranks / norm
    return out


def _decode_grey(cmd_in: list[str], vf: str) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-nostdin", *cmd_in, "-an", "-vf", vf,
           "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg failed: {err}")
    raw = np.frombuffer(proc.stdout, dtype=np.uint8)
    return raw[: (raw.size // FP_DIM) * FP_DIM].reshape(-1, FP_DIM)


def _scale_tail() -> str:
    return f"scale={FP_W}:{FP_H}:flags=area,format=gray"


def fingerprint_video(path: Path) -> np.ndarray:
    """Fingerprints of a whole file at FP_FPS, one row per sampled frame."""
    return rank_normalise(_decode_grey(["-i", str(path)], f"fps={FP_FPS},{_scale_tail()}"))


def fingerprint_window(
    path: Path, src_in: float, src_out: float, speed: float, crop: str | None
) -> np.ndarray:
    """Fingerprints of a source window as it plays: FP_FPS frames per timeline second."""
    speed = speed if speed > 0 else 1.0
    chain = []
    if crop:
        chain.append(f"crop={crop}")
    chain.append(f"fps={FP_FPS * speed}")
    chain.append(_scale_tail())
    cmd_in = ["-ss", f"{max(0.0, src_in):.3f}", "-t", f"{max(0.05, src_out - src_in):.3f}", "-i", str(path)]
    return rank_normalise(_decode_grey(cmd_in, ",".join(chain)))


def _cache_path(cache_dir: Path, key: str) -> Path:
    return cache_dir / f"{hashlib.sha1(key.encode()).hexdigest()[:16]}.npy"


def _file_key(path: Path) -> str:
    st = path.stat()
    return f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}"


def cached_video_fingerprints(path: Path, cache_dir: Path) -> np.ndarray:
    key = f"video|{FP_VERSION}|{FP_FPS}|{FP_W}x{FP_H}|{_file_key(path)}"
    target = _cache_path(cache_dir, key)
    if target.is_file():
        return np.load(target)
    fp = fingerprint_video(path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(target.with_suffix(".tmp.npy"), fp.astype(np.float32))
    target.with_suffix(".tmp.npy").replace(target)
    return fp.astype(np.float32)


def cached_window_fingerprints(item: Item, src: Path, cache_dir: Path) -> np.ndarray:
    key = (
        f"window|{FP_VERSION}|{FP_FPS}|{FP_W}x{FP_H}|{_file_key(src)}|"
        f"{item.src_in:.3f}|{item.src_out:.3f}|{item.speed:.4f}|{item.crop or ''}"
    )
    target = _cache_path(cache_dir, key)
    if target.is_file():
        return np.load(target)
    fp = fingerprint_window(src, item.src_in, item.src_out, item.speed, item.crop)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(target.with_suffix(".tmp.npy"), fp.astype(np.float32))
    target.with_suffix(".tmp.npy").replace(target)
    return fp.astype(np.float32)


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


def find_run(
    beat_fp: np.ndarray,
    film_fp: np.ndarray,
    *,
    threshold: float = MATCH_THRESHOLD,
    min_run: int = MIN_RUN_FRAMES,
    slack: int = OFFSET_SLACK,
) -> tuple[int, int, int, float, float] | None:
    """Best run of consecutive matching frames at a steady offset, or None.

    Frame i of the beat matches film frame i + offset when their similarity is above
    `threshold`; `slack` frames of play around the offset are allowed. Returns
    (offset, first beat frame, run length, mean similarity, max similarity) of the
    longest run, which must be at least `min_run` frames.
    """
    n, m = len(beat_fp), len(film_fp)
    if n < min_run or m < min_run:
        return None
    sim = beat_fp @ film_fp.T  # (n, m); zero rows (flat frames) give 0.
    if slack > 0:
        padded = np.pad(sim, ((0, 0), (slack, slack)), constant_values=-1.0)
        sim = np.max(
            np.stack([padded[:, k : k + m] for k in range(2 * slack + 1)]), axis=0
        )
    best: tuple[int, int, int] | None = None
    for offset in range(-(n - min_run), m - min_run + 1):
        diag = np.diagonal(sim, offset=offset)
        if diag.size < min_run:
            continue
        hit = diag > threshold
        if hit.sum() < min_run:
            continue
        # Longest run of True.
        edges = np.diff(np.concatenate(([0], hit.astype(np.int8), [0])))
        starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
        lens = ends - starts
        k = int(np.argmax(lens))
        run = int(lens[k])
        if run < min_run:
            continue
        i0 = int(starts[k]) + (0 if offset >= 0 else -offset)  # Beat frame where the run begins.
        cand = (offset, i0, run)
        if best is None or run > best[2]:
            best = cand
    if best is None:
        return None
    # The slack makes neighbouring offsets look equally good; settle on the exact one.
    offset, i0, run = best
    exact = beat_fp @ film_fp.T
    rows = np.arange(i0, i0 + run)
    top: tuple[float, int] | None = None
    for off in range(offset - slack, offset + slack + 1):
        cols = rows + off
        ok = (cols >= 0) & (cols < m)
        if not ok.all():
            continue
        score = float(exact[rows, cols].mean())
        if top is None or score > top[0]:
            top = (score, off)
    if top is None:
        top = (float(exact[rows, np.clip(rows + offset, 0, m - 1)].mean()), offset)
    offset = top[1]
    vals = exact[rows, np.clip(rows + offset, 0, m - 1)]
    return (offset, i0, run, float(vals.mean()), float(vals.max()))


def collect_items(
    units: Sequence[models.UnitTimeline],
    technical: dict[str, models.TechnicalClip],
    editorial: dict[str, models.EditorialClip],
    *,
    segment: str | None = None,
    day: str | None = None,
) -> list[Item]:
    items: list[Item] = []
    for unit in units:
        if day is not None and unit.unit_id != day:
            continue
        for seg in unit.segments:
            if segment is not None and seg.id != segment:
                continue
            for beat in seg.beats:
                if beat.type not in ("a_roll", "b_roll") or not beat.clip:
                    continue
                tech = technical.get(beat.clip)
                if tech is None or beat.in_s is None or beat.out_s is None or beat.speed <= 0:
                    continue
                ed = editorial.get(beat.clip)
                items.append(
                    Item(
                        f"{seg.id}/{beat.id}", beat.clip, tech.rel_path, beat.in_s, beat.out_s,
                        beat.speed, beat.crop or (ed.crop if ed else None),
                    )
                )
                raw_dur = (beat.out_s - beat.in_s) / beat.speed
                for idx, cw in enumerate(beat.cutaways):
                    cw_tech = technical.get(cw.clip) if cw.clip else None
                    if cw_tech is None or cw.speed <= 0:
                        continue
                    if cw.dur == "full":
                        dur = raw_dur
                    elif isinstance(cw.dur, (int, float)):
                        dur = float(cw.dur)
                    else:
                        continue
                    cw_ed = editorial.get(cw.clip)
                    items.append(
                        Item(
                            f"{seg.id}/{beat.id}/cutaway[{idx}]", cw.clip, cw_tech.rel_path,
                            cw.in_s, cw.in_s + dur * cw.speed, cw.speed,
                            cw.crop or (cw_ed.crop if cw_ed else None),
                        )
                    )
    return items


def check_items(
    items: Sequence[Item],
    film_fp: np.ndarray,
    window_fp,
    *,
    threshold: float = MATCH_THRESHOLD,
    min_run: int = MIN_RUN_FRAMES,
) -> list[Match]:
    """Compare every item with the earlier film; `window_fp(item)` gives its fingerprints."""
    matches: list[Match] = []
    for item in items:
        fp = window_fp(item)
        if fp is None:
            continue
        found = find_run(fp, film_fp, threshold=threshold, min_run=min_run)
        if found is None:
            continue
        offset, i0, run, mean_sim, max_sim = found
        film_start = (i0 + offset) / FP_FPS
        matches.append(
            Match(
                item.shot_id, item.clip_id, item.src_in, item.src_out,
                round(film_start, 2), round(film_start + run / FP_FPS, 2),
                run, round(mean_sim, 3), round(max_sim, 3),
            )
        )
    return matches


def _fmt_mmss(sec: float) -> str:
    m, s = divmod(sec, 60)
    return f"{int(m):02d}:{s:05.2f}"


def format_matches(matches: Sequence[Match], n_items: int) -> str:
    lines = []
    for m in matches:
        lines.append(
            f"FLAG {m.shot_id}: clip {m.clip_id} [{m.src_in:.2f}s, {m.src_out:.2f}s] matches the "
            f"earlier film at {_fmt_mmss(m.film_start_s)}-{_fmt_mmss(m.film_end_s)} "
            f"({m.run_frames} frames in a row, mean {m.mean_sim:.2f}, max {m.max_sim:.2f})"
        )
    lines.append(f"{len(matches)} of {n_items} shot(s) flagged.")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--video", type=Path, required=True, help="the earlier, finished film")
    p.add_argument("--segment", help="only this segment")
    p.add_argument("--day", help="only this unit")
    p.add_argument("--threshold", type=float, default=MATCH_THRESHOLD, help="frame similarity (default 0.85)")
    p.add_argument("--min-frames", type=int, default=MIN_RUN_FRAMES, help="consecutive frames needed (default 4)")
    p.add_argument("--json", type=Path, default=None, help="also write the matches as JSON")
    p.add_argument("--cache-dir", type=Path, default=None, help="default cache/fingerprints")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not args.video.is_file():
        print(f"Video not found: {args.video}", file=sys.stderr)
        return 2
    if args.min_frames < 2 or not 0.0 < args.threshold < 1.0:
        print("--min-frames must be >= 2 and --threshold between 0 and 1.", file=sys.stderr)
        return 2

    film = models.load_film()
    paths.RAW_MEDIA_ROOT = paths.resolve_raw_media_root(film.raw_media_root)
    units = models.load_all_units(film)
    technical = models.load_technical()
    editorial = models.load_editorial()
    items = collect_items(units, technical, editorial, segment=args.segment, day=args.day)
    if not items:
        print("No beats to check.", file=sys.stderr)
        return 2

    cache_dir = args.cache_dir or (paths.CACHE_DIR / "fingerprints")
    print(f"Fingerprinting {args.video.name} ...", file=sys.stderr)
    film_fp = cached_video_fingerprints(args.video, cache_dir)

    def window_fp(item: Item):
        src = paths.resolve_media_path(item.rel_path, raw_media_root=film.raw_media_root)
        if not src.is_file():
            print(f"skip {item.shot_id}: media file missing ({item.rel_path})", file=sys.stderr)
            return None
        return cached_window_fingerprints(item, src, cache_dir)

    matches = check_items(items, film_fp, window_fp, threshold=args.threshold, min_run=args.min_frames)
    print(format_matches(matches, len(items)))
    if args.json is not None:
        args.json.write_text(json.dumps([asdict(m) for m in matches], indent=2) + "\n", encoding="utf-8")
    return 1 if matches else 0


if __name__ == "__main__":
    sys.exit(main())
