#!/usr/bin/env python3
"""Batch-stabilize clips with Gyroflow CLI into cache/gyroflow/."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from v2 import compiler, models, paths  # noqa: E402

MIN_STABILIZED_BYTES = 1_000_000


def _collect_used_clip_ids() -> list[str]:
    film = models.load_film()
    units = models.load_all_units(film)
    seen: set[str] = set()
    ordered: list[str] = []
    for unit in units:
        for seg in unit.segments:
            for beat in seg.beats:
                if beat.clip and beat.clip not in seen:
                    seen.add(beat.clip)
                    ordered.append(beat.clip)
                for cw in beat.cutaways:
                    if cw.clip and cw.clip not in seen:
                        seen.add(cw.clip)
                        ordered.append(cw.clip)
    return ordered


def _collect_visible_clip_ids() -> list[str]:
    film = models.load_film()
    units = models.load_all_units(film)
    library = models.load_library()
    plan = compiler.compile_plan(film, units, library, "full")
    seen: set[str] = set()
    ordered: list[str] = []
    for seg in plan.segments:
        for sl in seg.video_edl:
            if sl.clip_id and sl.clip_id not in seen:
                seen.add(sl.clip_id)
                ordered.append(sl.clip_id)
    return ordered


def _select_clip_ids(
    args: argparse.Namespace,
    technical: dict[str, models.TechnicalClip],
) -> list[str]:
    if args.clips is not None:
        clip_ids = [c.strip() for c in args.clips.split(",") if c.strip()]
        if not clip_ids:
            raise ValueError("--clips must specify at least one clip ID")
        missing = [c for c in clip_ids if c not in technical]
        if missing:
            raise KeyError(f"Unknown clip ID(s) in --clips: {', '.join(missing)}")
        return clip_ids
    if args.visible:
        return _collect_visible_clip_ids()
    if args.used:
        return _collect_used_clip_ids()
    if args.all:
        return sorted(technical.keys())
    raise ValueError("One of --clips, --visible, --used, or --all is required")


def _build_gyroflow_cmd(
    raw_path: Path,
    tmp_out: Path,
    width: int,
    height: int,
) -> list[str]:
    out_w = int(width) if width and width > 0 else 3840
    out_h = int(height) if height and height > 0 else 2160
    out_params = (
        "{ 'codec': 'H.265/HEVC', 'use_gpu': true, 'audio_codec': 'Copy', "
        f"'output_width': {out_w}, 'output_height': {out_h}, 'output_path': '{tmp_out}' }}"
    )
    return [
        str(paths.GYROFLOW_BIN),
        str(raw_path),
        "--optical-correction",
        "100",
        "--optical-per-frame",
        "--stdout-progress",
        "-p",
        out_params,
        "-f",
    ]


def _gyroflow_env() -> dict[str, str]:
    env = os.environ.copy()
    ld_prev = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = (
        f"{paths.GYROFLOW_LD_PATH}:{ld_prev}" if ld_prev else paths.GYROFLOW_LD_PATH
    )
    env["QT_QPA_PLATFORM"] = "offscreen"
    return env


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stabilize camera clips with Gyroflow into cache/gyroflow/."
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--clips",
        help="Comma-separated clip IDs to stabilize (e.g. c012,c018).",
    )
    mode_group.add_argument(
        "--visible",
        "--visible-osmo",
        dest="visible",
        action="store_true",
        help="Stabilize matching-camera clips visible in the compiled full video_edl.",
    )
    mode_group.add_argument(
        "--used",
        "--used-osmo",
        dest="used",
        action="store_true",
        help="Stabilize matching-camera clips referenced in film.json + days/*.json.",
    )
    mode_group.add_argument(
        "--all",
        "--all-osmo",
        dest="all",
        action="store_true",
        help="Stabilize all matching-camera clips in library/technical.json.",
    )
    parser.add_argument(
        "--camera",
        type=str,
        default="OSMO",
        help="Camera tag filter matching technical.json 'cam' (default: OSMO; use ALL for any camera).",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Log failed clips and continue batch instead of aborting on first failure.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-render even if the stabilized MP4 already exists (> 1 MB).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned actions and commands without running Gyroflow.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if paths.FILM_JSON.is_file():
        film = models.load_film()
        paths.RAW_MEDIA_ROOT = paths.resolve_raw_media_root(film.raw_media_root)

    technical = models.load_technical()
    try:
        clip_ids = _select_clip_ids(args, technical)
    except (KeyError, ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not args.dry_run:
        if not paths.GYROFLOW_BIN.is_file():
            print(
                f"Error: Gyroflow binary not found at {paths.GYROFLOW_BIN}",
                file=sys.stderr,
            )
            return 1
        paths.GYROFLOW_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    cam_filter = args.camera.strip().upper()
    match_all_cams = cam_filter in ("", "ALL", "*")

    def _matches_cam(tech: models.TechnicalClip) -> bool:
        return match_all_cams or tech.cam.upper() == cam_filter

    env = _gyroflow_env()
    rendered = 0
    skipped_existing = 0
    skipped_other_cam = 0
    failed: list[str] = []

    targets = [cid for cid in clip_ids if _matches_cam(technical[cid])]
    total_targets = len(targets)
    cur_idx = 0
    batch_t0 = time.monotonic()

    for cid in clip_ids:
        tech = technical[cid]
        if not _matches_cam(tech):
            skipped_other_cam += 1
            continue

        cur_idx += 1
        raw_path = paths.resolve_media_path(tech.rel_path)
        if not raw_path.is_file():
            print(f"Error: missing raw clip {raw_path} for {cid}", file=sys.stderr, flush=True)
            if args.continue_on_error:
                failed.append(f"{cid}: missing raw clip")
                continue
            return 1

        final_out = paths.GYROFLOW_CACHE_DIR / f"{raw_path.stem}_stabilized.mp4"
        tmp_out = paths.GYROFLOW_CACHE_DIR / f".tmp_{os.getpid()}_{raw_path.stem}_stabilized.mp4"

        if (
            not args.force
            and final_out.is_file()
            and final_out.stat().st_size > MIN_STABILIZED_BYTES
        ):
            skipped_existing += 1
            size_mb = final_out.stat().st_size / (1024 * 1024)
            print(
                f"[{cur_idx}/{total_targets}] SKIP {cid} ({tech.filename}): already cached ({size_mb:.1f} MB)",
                flush=True,
            )
            continue

        cmd = _build_gyroflow_cmd(raw_path, tmp_out, tech.width, tech.height)
        if args.dry_run:
            print(
                f"[{cur_idx}/{total_targets}] DRY-RUN {cid} ({tech.filename}, {tech.width}x{tech.height}, "
                f"{tech.src_dur:.1f}s) -> {final_out}",
                flush=True,
            )
            continue

        if tmp_out.exists():
            tmp_out.unlink()

        t0 = time.monotonic()
        print(
            f"[{cur_idx}/{total_targets}] RUN {cid} ({tech.filename}, {tech.width}x{tech.height}, "
            f"{tech.src_dur:.1f}s) -> {final_out.name}",
            flush=True,
        )
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        elapsed = time.monotonic() - t0
        if proc.returncode != 0:
            if tmp_out.exists():
                tmp_out.unlink()
            err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
            msg = f"rc={proc.returncode}: {' | '.join(err_tail)}"
            print(f"[{cur_idx}/{total_targets}] FAIL {cid} ({elapsed:.1f}s): {msg}", file=sys.stderr, flush=True)
            if args.continue_on_error:
                failed.append(f"{cid}: {msg}")
                continue
            return proc.returncode

        if not tmp_out.is_file() or tmp_out.stat().st_size <= MIN_STABILIZED_BYTES:
            if tmp_out.exists():
                tmp_out.unlink()
            msg = f"missing or undersized output {tmp_out}"
            print(f"[{cur_idx}/{total_targets}] FAIL {cid} ({elapsed:.1f}s): {msg}", file=sys.stderr, flush=True)
            if args.continue_on_error:
                failed.append(f"{cid}: {msg}")
                continue
            return 1

        os.replace(tmp_out, final_out)
        rendered += 1
        size_mb = final_out.stat().st_size / (1024 * 1024)
        total_min = (time.monotonic() - batch_t0) / 60.0
        print(
            f"[{cur_idx}/{total_targets}] OK {cid} ({size_mb:.1f} MB in {elapsed:.1f}s, batch {total_min:.1f}m)",
            flush=True,
        )

    total_min = (time.monotonic() - batch_t0) / 60.0
    print(
        f"Done in {total_min:.1f}m: {rendered} rendered, {skipped_existing} skipped (cached), "
        f"{len(failed)} failed, {skipped_other_cam} skipped (camera != {cam_filter}).",
        flush=True,
    )
    if failed:
        print("Failed clips:", flush=True)
        for item in failed:
            print(f"  - {item}", flush=True)
    return 0 if not failed else 2


if __name__ == "__main__":
    sys.exit(main())
