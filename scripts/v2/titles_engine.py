"""HyperFrames title rendering engine and YouTube thumbnail builder."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFont

from . import paths
from .models import FilmManifest, UnitTimeline

__all__ = [
    "hf_env",
    "compute_sig",
    "collect_title_jobs",
    "check_title_job",
    "render_title_job",
    "render_all_titles",
    "build_youtube_thumbnail",
]


def _normalize_num(val: float | int) -> int | float:
    f = float(val)
    return int(f) if f.is_integer() else f


def _load_font(font_path: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(font_path, size)
    except OSError:
        return ImageFont.load_default()


def hf_env() -> dict[str, str]:
    """Return environment variables required for offline HyperFrames rendering."""
    env = os.environ.copy()
    if paths.BROWSER_BIN:
        env["HYPERFRAMES_BROWSER_PATH"] = str(paths.BROWSER_BIN)
    env["HYPERFRAMES_CHROME_SANDBOX"] = "0"
    return env


def compute_sig(
    comp_rel: str,
    variables: dict[str, Any],
    fmt: str = "webm",
    graphics_dir: Path | None = None,
) -> str:
    """Compute the 10-char SHA-1 cache signature for a HyperFrames render job."""
    gdir = Path(graphics_dir) if graphics_dir is not None else paths.GRAPHICS_DIR
    html_path = gdir / comp_rel
    if not html_path.is_file():
        raise FileNotFoundError(f"Missing HyperFrames composition: {html_path}")
    payload = {
        "comp": comp_rel,
        "vars": variables,
        "fmt": fmt,
        "fps": paths.FPS_STR,
        "html_mtime": int(html_path.stat().st_mtime),
    }
    return hashlib.sha1(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()[:10]


def _comp_path(name: str) -> str:
    """Return a composition's path, in its vertical version when the film is vertical."""
    folder = "compositions/vertical" if paths.VERTICAL else "compositions"
    return f"{folder}/{name}.html"


def _make_job(
    job_id: str,
    kind: str,
    comp: str,
    variables: dict[str, Any],
    fmt: str,
    out_path: Path,
) -> dict[str, Any]:
    return {
        "id": job_id,
        "kind": kind,
        "comp": comp,
        "vars": variables,
        "fmt": fmt,
        "out_path": out_path,
        "sig": compute_sig(comp, variables, fmt),
    }


def _outro_variables_from_beat(
    *,
    title: str | None = None,
    lines: list[str] | None = None,
    photo: str | None = None,
    duration: float | None = None,
) -> dict[str, Any]:
    """Build HyperFrames variables dict for compositions/outro.html."""
    variables: dict[str, Any] = {}
    if title is not None:
        variables["title"] = title
    cleaned_lines = [str(ln).strip() for ln in (lines or []) if str(ln).strip()]
    if cleaned_lines:
        variables["lines"] = cleaned_lines
        variables["route"] = cleaned_lines[0]
        if len(cleaned_lines) >= 2:
            variables["credit_line"] = cleaned_lines[1]
        if len(cleaned_lines) >= 3:
            variables["music_lines"] = "\n".join(cleaned_lines[2:])
    if photo:
        variables["photo_src"] = photo
    if duration is not None:
        variables["duration"] = _normalize_num(duration)
    return variables


def collect_title_jobs(units: list[UnitTimeline]) -> list[dict[str, Any]]:
    """Collect all HyperFrames title/overlay render jobs across unit timelines."""
    jobs: list[dict[str, Any]] = []
    seen_by_path: dict[Path, dict[str, Any]] = {}

    def add_job(job: dict[str, Any]) -> None:
        out_path = Path(job["out_path"])
        existing = seen_by_path.get(out_path)
        if existing is not None:
            if existing["sig"] != job["sig"]:
                raise ValueError(
                    f"Conflicting title specs targeting {out_path}: "
                    f"{existing['id']!r} vs {job['id']!r}"
                )
            return
        seen_by_path[out_path] = job
        jobs.append(job)

    for unit in units:
        if unit.day_card is not None:
            day_num = unit.day_number if unit.day_number is not None else 0
            day_id = f"day{unit.day_number}" if unit.day_number is not None else unit.unit_id
            date_str = unit.date or ""
            stage_from = unit.stage_from or ""
            stage_to = unit.stage_to or ""
            day_label = f"DAY {day_num}  ·  {date_str}" if date_str else f"DAY {day_num}"
            route = (
                f"{stage_from} → {stage_to}"
                if stage_from and stage_to
                else (stage_from or stage_to)
            )
            add_job(
                _make_job(
                    job_id=day_id,
                    kind="day_card",
                    comp=_comp_path("day_stage"),
                    variables={
                        "day_label": day_label,
                        "route": route,
                        "duration": _normalize_num(unit.day_card.duration),
                    },
                    fmt="webm",
                    out_path=paths.TITLES_CACHE_DIR / f"{day_id}.webm",
                )
            )

        for seg in unit.segments:
            for ov in seg.overlays:
                if ov.type == "opening_card":
                    ov_vars: dict[str, Any] = {
                        "title": ov.title if ov.title is not None else "DOCUMENTARY TITLE",
                        "subtitle": ov.subtitle if ov.subtitle is not None else "",
                        "duration": _normalize_num(ov.duration),
                    }
                    add_job(
                        _make_job(
                            job_id=ov.id,
                            kind="opening_card",
                            comp=_comp_path("opening"),
                            variables=ov_vars,
                            fmt="webm",
                            out_path=paths.TITLES_CACHE_DIR / f"{ov.id}.webm",
                        )
                    )
                elif ov.type == "day_card":
                    day_num = unit.day_number if unit.day_number is not None else 0
                    date_str = unit.date or ""
                    default_label = (
                        f"DAY {day_num}  ·  {date_str}" if date_str else f"DAY {day_num}"
                    )
                    day_label = ov.title if ov.title is not None else default_label
                    route = (
                        ov.subtitle
                        if ov.subtitle is not None
                        else (
                            ov.label
                            if ov.label is not None
                            else f"{unit.stage_from or ''} → {unit.stage_to or ''}"
                        )
                    )
                    add_job(
                        _make_job(
                            job_id=ov.id,
                            kind="day_card",
                            comp=_comp_path("day_stage"),
                            variables={
                                "day_label": day_label,
                                "route": route,
                                "duration": _normalize_num(ov.duration),
                            },
                            fmt="webm",
                            out_path=paths.TITLES_CACHE_DIR / f"{ov.id}.webm",
                        )
                    )
                elif ov.type == "landmark_badge":
                    label = ov.label if ov.label is not None else (ov.title or ov.id)
                    add_job(
                        _make_job(
                            job_id=ov.id,
                            kind="landmark_badge",
                            comp=_comp_path("landmark_badge"),
                            variables={
                                "label": label,
                                "duration": _normalize_num(ov.duration),
                            },
                            fmt="webm",
                            out_path=paths.TITLES_CACHE_DIR / f"{ov.id}.webm",
                        )
                    )
                elif ov.type == "outro_card":
                    ov_outro_vars = _outro_variables_from_beat(
                        title=ov.title,
                        lines=[ov.subtitle] if ov.subtitle else [],
                        duration=ov.duration,
                    )
                    add_job(
                        _make_job(
                            job_id=ov.id,
                            kind="outro_card",
                            comp=_comp_path("outro"),
                            variables=ov_outro_vars,
                            fmt="mp4",
                            out_path=paths.TITLES_CACHE_DIR / "outro.mp4",
                        )
                    )
                else:
                    raise ValueError(
                        f"Unsupported overlay type {ov.type!r} in {unit.unit_id}/{seg.id}/{ov.id}"
                    )

            for beat in seg.beats:
                if beat.type == "outro_card":
                    beat_outro_vars = _outro_variables_from_beat(
                        title=beat.title,
                        lines=beat.lines,
                        photo=beat.photo or beat.source,
                        duration=beat.duration,
                    )
                    add_job(
                        _make_job(
                            job_id="outro",
                            kind="outro_card",
                            comp=_comp_path("outro"),
                            variables=beat_outro_vars,
                            fmt="mp4",
                            out_path=paths.TITLES_CACHE_DIR / "outro.mp4",
                        )
                    )

    return jobs


def check_title_job(job: dict[str, Any]) -> tuple[bool, str]:
    """Return (is_cached, status_reason) for a collected title job."""
    out_path = Path(job["out_path"])
    comp_rel = str(job["comp"])
    variables = dict(job.get("vars", {}))
    fmt = str(job.get("fmt", "webm"))
    expected_sig = compute_sig(comp_rel, variables, fmt)
    stamp = out_path.with_suffix(out_path.suffix + ".sig")

    if not out_path.is_file():
        return False, "missing media"
    if not stamp.is_file():
        return False, "missing .sig"
    actual_sig = stamp.read_text(encoding="utf-8").strip()
    if actual_sig != expected_sig:
        return False, f"stale .sig ({actual_sig} != {expected_sig})"
    return True, "ok"


def render_title_job(job: dict[str, Any], force: bool = False) -> Path:
    """Render one HyperFrames title job into cache/titles/ unless .sig hits cache."""
    out_path = Path(job["out_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    comp_rel = str(job["comp"])
    variables = dict(job.get("vars", {}))
    fmt = str(job.get("fmt", "webm"))
    sig = compute_sig(comp_rel, variables, fmt)
    stamp = out_path.with_suffix(out_path.suffix + ".sig")

    if not force and out_path.is_file() and stamp.is_file():
        if stamp.read_text(encoding="utf-8").strip() == sig:
            return out_path

    cmd = [
        str(paths.HF_BIN),
        "render",
        str(paths.GRAPHICS_DIR),
        "-c",
        comp_rel,
        "--format",
        fmt,
        "--fps",
        paths.FPS_STR,
        "--no-browser-gpu",
        "--workers",
        "2",
        "--output",
        str(out_path),
    ]
    if variables:
        cmd += ["--variables", json.dumps(variables, ensure_ascii=False)]

    proc = subprocess.run(cmd, env=hf_env(), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"HyperFrames render failed for {out_path.name}:\n{proc.stdout}\n{proc.stderr}"
        )
    stamp.write_text(sig, encoding="utf-8")
    return out_path


def render_all_titles(units: list[UnitTimeline], force: bool = False) -> list[Path]:
    """Collect and render all missing/changed HyperFrames titles across units."""
    jobs = collect_title_jobs(units)
    return [render_title_job(job, force=force) for job in jobs]


def build_youtube_thumbnail(
    out_path: Path | None = None,
    film: FilmManifest | None = None,
) -> Path | None:
    """Create a 1280x720 YouTube thumbnail from film.thumbnail config, or skip if unconfigured."""
    if film is None or not film.thumbnail:
        print("Skipping YouTube thumbnail: no 'thumbnail' config in film.json.")
        return None
    if paths.VERTICAL:
        print("Skipping YouTube thumbnail: it is 16:9 and the film is vertical.")
        return None

    cfg = film.thumbnail
    source_rel = str(cfg.get("source") or "").strip()
    if not source_rel:
        print("Skipping YouTube thumbnail: 'thumbnail.source' is empty in film.json.")
        return None

    slug = film.resolved_output_slug()
    target = (
        Path(out_path)
        if out_path is not None
        else paths.OUT_DIR / f"{slug}_thumbnail_1280x720.jpg"
    )
    target.parent.mkdir(parents=True, exist_ok=True)

    src = paths.resolve_media_path(
        source_rel, raw_media_root=film.raw_media_root, prefer_project=True
    )
    if not src.is_file():
        raise FileNotFoundError(f"Missing thumbnail source photo: {src}")

    crop_y_frac = float(cfg.get("crop_y_frac", 0.5))
    crop_y_frac = max(0.0, min(1.0, crop_y_frac))
    title_text = str(cfg.get("title") or film.project).strip()
    subtitle_text = str(cfg.get("subtitle") or "").strip()

    im = Image.open(src).convert("RGBA")
    w, h = im.size
    target_h = int(w * 9 / 16)
    if target_h <= h:
        top = int((h - target_h) * crop_y_frac)
        im = im.crop((0, top, w, top + target_h))
    else:
        target_w = int(h * 16 / 9)
        left = max(0, int((w - target_w) * 0.5))
        im = im.crop((left, 0, left + target_w, h))
    im = im.resize((1280, 720), Image.Resampling.LANCZOS)

    rgb = im.convert("RGB")
    rgb = ImageEnhance.Contrast(rgb).enhance(1.08)
    rgb = ImageEnhance.Color(rgb).enhance(1.10)
    im = rgb.convert("RGBA")

    grad = Image.new("RGBA", (1280, 720), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(grad)
    for y in range(290):
        alpha = int(175 * (1 - y / 290.0) ** 1.4)
        gdraw.line([(0, y), (1280, y)], fill=(8, 12, 18, alpha))
    im = Image.alpha_composite(im, grad)

    draw = ImageDraw.Draw(im)
    f_title = _load_font(paths.FONT_BOLD, 88)
    f_sub = _load_font(paths.FONT_BOLD, 32)

    bar_bottom = 186 if subtitle_text else 140
    draw.rectangle([58, 48, 64, bar_bottom], fill=(125, 211, 252, 255))
    draw.text((84, 42), title_text, font=f_title, fill=(255, 255, 255, 255))
    if subtitle_text:
        draw.text(
            (86, 144),
            subtitle_text,
            font=f_sub,
            fill=(186, 230, 253, 255),
        )

    im.convert("RGB").save(target, quality=94, subsampling=0)
    return target
