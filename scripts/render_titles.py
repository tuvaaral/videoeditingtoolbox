#!/usr/bin/env python3
"""CLI for rendering HyperFrames titles and the optional YouTube thumbnail."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from v2 import models, paths, titles_engine  # noqa: E402


def _load_film_and_units() -> tuple[models.FilmManifest | None, list[models.UnitTimeline]]:
    if paths.FILM_JSON.is_file():
        film = models.load_film()
        paths.RAW_MEDIA_ROOT = paths.resolve_raw_media_root(film.raw_media_root)
        return film, models.load_all_units(film)
    day_files = sorted(paths.DAYS_DIR.glob("*.json"))
    if day_files:
        return None, [models.load_unit(p) for p in day_files]
    raise FileNotFoundError(
        f"No film manifest ({paths.FILM_JSON}) or day timelines ({paths.DAYS_DIR}/*.json) found."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render HyperFrames title overlays and optional YouTube thumbnail."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-render all HyperFrames title assets even when .sig matches cache.",
    )
    parser.add_argument(
        "--thumbnail-only",
        action="store_true",
        help="Only generate out/<slug>_thumbnail_1280x720.jpg from film.json 'thumbnail' config.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify all referenced title assets exist and match .sig without rendering.",
    )
    args = parser.parse_args(argv)

    film: models.FilmManifest | None = None
    if paths.FILM_JSON.is_file():
        try:
            film = models.load_film()
            paths.RAW_MEDIA_ROOT = paths.resolve_raw_media_root(film.raw_media_root)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    if args.thumbnail_only:
        thumb = titles_engine.build_youtube_thumbnail(film=film)
        if thumb is not None:
            print(f"Saved YouTube thumbnail -> {thumb}")
        return 0

    try:
        film, units = _load_film_and_units()
        jobs = titles_engine.collect_title_jobs(units)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.check_only:
        failures: list[tuple[dict, str]] = []
        for job in jobs:
            ok, reason = titles_engine.check_title_job(job)
            if not ok:
                failures.append((job, reason))
        if failures:
            print(
                f"Title check FAILED: {len(failures)}/{len(jobs)} asset(s) missing or stale:",
                file=sys.stderr,
            )
            for job, reason in failures:
                print(
                    f"  - {Path(job['out_path']).name} ({job['id']}): {reason}",
                    file=sys.stderr,
                )
            return 1
        print(f"Title check PASSED: {len(jobs)}/{len(jobs)} asset(s) cached and match .sig.")
        return 0

    paths.ensure_dirs()
    rendered = 0
    cached = 0
    for job in jobs:
        ok, _ = titles_engine.check_title_job(job)
        will_render = args.force or not ok
        out_path = titles_engine.render_title_job(job, force=args.force)
        if will_render:
            rendered += 1
            print(f"Rendered {out_path.name}")
        else:
            cached += 1

    thumb = titles_engine.build_youtube_thumbnail(film=film)
    if thumb is not None:
        print(f"Saved YouTube thumbnail -> {thumb}")
    print(
        f"All {len(jobs)} HyperFrames assets ready in {paths.TITLES_CACHE_DIR} "
        f"({cached} cached, {rendered} rendered)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
