#!/usr/bin/env python3
"""Choose the editing style and the target of the film, and save them in film.json."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from v2 import models, styles  # noqa: E402


def _style_row(s: styles.Style) -> str:
    return f"{s.name} ({s.id}): {s.summary}"


def _target_row(t: styles.Target) -> str:
    shape = "vertical, " if t.frame == "vertical" else ""
    return f"{t.name} ({t.id}), {shape}{t.runtime_min[0]:g}-{t.runtime_min[1]:g} min: {t.summary}"


def format_list(book: styles.StyleBook) -> str:
    lines = ["STYLES (how the film is cut)"]
    lines += [f"  {_style_row(s)}" for s in book.styles.values()]
    lines += ["", "TARGETS (who it is for and how long it is)"]
    lines += [f"  {_target_row(t)}" for t in book.targets.values()]
    return "\n".join(lines)


def ask(question: str, ids: list[str], rows: list[str], current: str | None) -> str:
    """Ask for a number or an id. Enter keeps the current choice."""
    print(question)
    for n, row in enumerate(rows, 1):
        print(f"  {n}. {row}{'  [current]' if ids[n - 1] == current else ''}")
    keep = current if current in ids else None
    while True:
        answer = input(f"Number{' (Enter keeps the current)' if keep else ''}: ").strip()
        if not answer and keep:
            return keep
        if answer in ids:
            return answer
        if answer.isdecimal() and 1 <= int(answer) <= len(ids):
            return ids[int(answer) - 1]
        print(f"Give a number from 1 to {len(ids)}.")


def _pick(kind: str, value: str, known: dict) -> str:
    if value not in known:
        raise ValueError(f"unknown {kind} {value!r}; choose one of: {', '.join(known)}")
    return value


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Choose the editing style and target. Without options, asks for both."
    )
    parser.add_argument("--style", help="Style id from styles.json.")
    parser.add_argument("--target", help="Target id from styles.json. Also sets the length range and the picture shape.")
    parser.add_argument("--list", action="store_true", help="List the styles and targets, and exit.")
    parser.add_argument("--show", action="store_true", help="Print the guide for the current choice, and exit.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if (args.list or args.show) and (args.style or args.target):
        parser.error("--list and --show do not change the choice; leave out --style and --target")

    try:
        book = styles.load_styles()
        if args.list:
            print(format_list(book))
            return 0
        film = models.load_film()
        if args.show:
            print(styles.format_brief(book, film))
            return 0

        style_id = _pick("style", args.style, book.styles) if args.style else None
        target_id = _pick("target", args.target, book.targets) if args.target else None
        if style_id is None and target_id is None:
            style_id = ask(
                "How should the film be cut?",
                list(book.styles),
                [_style_row(s) for s in book.styles.values()],
                film.style,
            )
            suits = book.styles[style_id].suits
            print()
            target_id = ask(
                "Who is it for, and how long?",
                list(book.targets),
                [
                    _target_row(t) + ("  (suits this style)" if t.id in suits else "")
                    for t in book.targets.values()
                ],
                film.target,
            )
            print()
            # Keeping the target also keeps a length range that was set by hand.
            if target_id == film.target:
                target_id = None

        changed = styles.save_choice(
            book.styles[style_id] if style_id else None,
            book.targets[target_id] if target_id else None,
        )
        print("Saved in film.json.")
        for name, (before, after) in changed.items():
            print(f"{name} changed from {before} to {after}.")
        print()
        print(styles.format_brief(book, models.load_film()))
        return 0
    except (EOFError, KeyboardInterrupt):
        print("\nNothing changed.", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
