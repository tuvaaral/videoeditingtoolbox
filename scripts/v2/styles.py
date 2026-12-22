"""Editing styles and targets: the choices in styles.json and the check of an edit against them."""

from __future__ import annotations

import json
import os
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import paths
from .models import CompiledPlan, FilmManifest

STYLE_TEXTS = ("structure", "pictures", "speech", "music", "titles")
TARGET_TEXTS = ("opening", "subtitles", "delivery")
SAME_SHOT_EPS_S = 0.05
# Picture shape of a target: the delivery size that film.json gets.
FRAMES = {"horizontal": (1920, 1080), "vertical": (1080, 1920)}


@dataclass
class Style:
    id: str
    name: str
    summary: str
    shot_s: tuple[float, float]
    suits: list[str] = field(default_factory=list)
    texts: dict[str, str] = field(default_factory=dict)


@dataclass
class Target:
    id: str
    name: str
    summary: str
    runtime_min: tuple[float, float]
    final_command: str = ""
    frame: str = "horizontal"
    texts: dict[str, str] = field(default_factory=dict)


@dataclass
class StyleBook:
    always: list[str]
    styles: dict[str, Style]
    targets: dict[str, Target]


def _range(entry: dict[str, Any], key: str, ctx: str) -> tuple[float, float]:
    try:
        lo, hi = (float(x) for x in entry[key])
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"{ctx}: {key!r} must be [min, max]") from None
    if not 0 < lo <= hi:
        raise ValueError(f"{ctx}: {key!r} must be [min, max] with 0 < min <= max")
    return lo, hi


def load_styles(path: Path | None = None) -> StyleBook:
    p = path if path is not None else paths.STYLES_JSON
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        always, raw_styles, raw_targets = data["always"], data["styles"], data["targets"]
        styles: dict[str, Style] = {}
        for sid, d in raw_styles.items():
            styles[sid] = Style(
                id=sid,
                name=str(d["name"]),
                summary=str(d["summary"]),
                shot_s=_range(d, "shot_s", f"style {sid!r}"),
                suits=[str(t) for t in d.get("suits", [])],
                texts={k: str(d[k]) for k in STYLE_TEXTS if d.get(k)},
            )
        targets: dict[str, Target] = {}
        for tid, d in raw_targets.items():
            frame = str(d.get("frame", "horizontal"))
            if frame not in FRAMES:
                raise ValueError(f"target {tid!r}: 'frame' must be one of: {', '.join(FRAMES)}")
            targets[tid] = Target(
                id=tid,
                name=str(d["name"]),
                summary=str(d["summary"]),
                runtime_min=_range(d, "runtime_min", f"target {tid!r}"),
                final_command=str(d.get("final_command", "")),
                frame=frame,
                texts={k: str(d[k]) for k in TARGET_TEXTS if d.get(k)},
            )
    except OSError as exc:
        raise ValueError(f"{p}: cannot read ({exc.strerror})") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"{p}: invalid JSON ({exc})") from exc
    except KeyError as exc:
        raise ValueError(f"{p}: missing key {exc}") from exc
    except (AttributeError, TypeError) as exc:
        raise ValueError(f"{p}: wrong structure ({exc})") from exc
    except ValueError as exc:
        raise ValueError(f"{p}: {exc}") from exc
    return StyleBook(always=[str(a) for a in always], styles=styles, targets=targets)


def _frame_of(width: int, height: int) -> str:
    return "vertical" if height > width else "horizontal"


def save_choice(
    style: Style | None, target: Target | None, path: Path | None = None
) -> dict[str, tuple[Any, Any]]:
    """Write the choice to film.json and leave everything else as it is.

    A target also sets target_runtime_min, and the delivery size when the picture shape is wrong.
    Returns the settings that changed with it: name -> (before, after).
    """
    p = path if path is not None else paths.FILM_JSON
    if not p.is_file():
        raise ValueError(f"{p}: file does not exist; copy film.json.example to film.json first")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{p}: invalid JSON ({exc})") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{p}: expected top-level JSON object")
    changed: dict[str, tuple[Any, Any]] = {}
    if style is not None:
        data["style"] = style.id
    if target is not None:
        data["target"] = target.id
        runtime = data.get("target_runtime_min")
        if runtime != list(target.runtime_min):
            changed["target_runtime_min"] = (runtime, list(target.runtime_min))
            data["target_runtime_min"] = list(target.runtime_min)
        delivery = data.setdefault("delivery", {})
        size = (delivery.get("width", 1920), delivery.get("height", 1080))
        if _frame_of(*size) != target.frame:
            delivery["width"], delivery["height"] = FRAMES[target.frame]
            changed["delivery size"] = tuple(f"{w}x{h}" for w, h in (size, FRAMES[target.frame]))
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return changed


def format_brief(book: StyleBook, film: FilmManifest) -> str:
    """The guide for the chosen style and target, for the person or agent who writes the edit."""
    lines: list[str] = []
    style = book.styles.get(film.style or "")
    target = book.targets.get(film.target or "")
    if style is not None:
        lines += [f"STYLE: {style.name} ({style.id})", f"  {style.summary}"]
        lines += [f"  {k.capitalize()}: {v}" for k, v in style.texts.items()]
        lines.append(
            f"  Pace: a typical shot is {style.shot_s[0]:g}-{style.shot_s[1]:g} s long (median)"
        )
    else:
        lines.append("STYLE: not chosen" if not film.style else f"STYLE: {film.style!r} is not in styles.json")
    lines.append("")
    if target is not None:
        lines += [f"TARGET: {target.name} ({target.id})", f"  {target.summary}"]
        lines += [f"  {k.capitalize()}: {v}" for k, v in target.texts.items()]
        if target.frame == "vertical":
            lines.append(
                "  Picture: vertical 9:16. Only about a third of the width of a 16:9 clip shows, so "
                "choose shots with one clear subject. Set focus_x (0 left, 0.5 centre, 1 right) on each "
                "shot, and check the framing in a preview."
            )
        if target.final_command:
            lines.append(f"  Final render: {target.final_command}")
    else:
        lines.append("TARGET: not chosen" if not film.target else f"TARGET: {film.target!r} is not in styles.json")
    if len(film.target_runtime_min) == 2:
        lo, hi = film.target_runtime_min
        lines.append(f"  Length: {lo:g}-{hi:g} min")
    lines += ["", "ALWAYS:", *(f"  - {a}" for a in book.always)]
    return "\n".join(lines)


def shot_lengths(plan: CompiledPlan) -> list[float]:
    """Length of each shot as the viewer sees it, without the end card.

    Neighbouring slices that continue the same clip without a jump count as one shot.
    """
    shots: list[float] = []
    for seg in plan.segments:
        prev = None
        for sl in seg.video_edl:
            if sl.kind == "outro_card":
                prev = None
                continue
            continues = (
                prev is not None
                and sl.clip_id is not None
                and sl.clip_id == prev.clip_id
                and sl.speed == prev.speed
                and sl.crop == prev.crop
                and sl.focus_x == prev.focus_x
                and abs(sl.src_in - prev.src_out) <= SAME_SHOT_EPS_S
            )
            if continues:
                shots[-1] += sl.dur_s
            else:
                shots.append(sl.dur_s)
            prev = sl
    return shots


def check_plan(plan: CompiledPlan, film: FilmManifest, book: StyleBook) -> list[str]:
    """Report lines about the chosen style and target. They never block a render."""
    lines: list[str] = []
    for key, chosen, known in (
        ("style", film.style, book.styles),
        ("target", film.target, book.targets),
    ):
        if chosen and chosen not in known:
            lines.append(f"[WARN]  {key} {chosen!r} is not in styles.json (known: {', '.join(known)})")
    target = book.targets.get(film.target or "")
    frame = _frame_of(film.delivery.width, film.delivery.height)
    if target is not None and target.frame != frame:
        lines.append(
            f"[WARN]  Target {target.name!r} is {target.frame}, but film.json delivery is "
            f"{film.delivery.width}x{film.delivery.height} ({frame})"
        )
    style = book.styles.get(film.style or "")
    shots = shot_lengths(plan)
    if style is None or not shots:
        return lines
    median = statistics.median(shots)
    lo, hi = style.shot_s
    fact = f"{len(shots)} shots, median length {median:.1f}s"
    if lo <= median <= hi:
        lines.append(f"Pace: {fact}; fits {style.name!r} ({lo:g}-{hi:g}s)")
    else:
        word = "faster" if median < lo else "slower"
        lines.append(f"[WARN]  Pace: {fact}; {word} than {style.name!r} ({lo:g}-{hi:g}s)")
    return lines
