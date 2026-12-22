#!/usr/bin/env python3
"""Watch the raw clips in a browser and mark the sections to use in the edit.

Starts a small web server on this computer only (127.0.0.1), encodes a light H.264
preview of each clip on first use (cache/clip_previews/), and saves the marks in
library/selects.json in source-clip seconds. Raw media is read strictly read-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import webbrowser
from collections import deque
from fractions import Fraction
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from vet_clips import _parse_clips_arg, _parse_days_arg, hlg_tonemap_filter  # noqa: E402
from v2 import models, paths  # noqa: E402

PAGE_HTML = SCRIPTS_DIR / "review_clips.html"
DEFAULT_PORT = 8765
PREVIEW_WORKERS = 2
MAX_BODY_BYTES = 1_000_000
CHUNK_BYTES = 256 * 1024
# Part of the preview cache key: change it when _preview_cmd changes.
PREVIEW_TAG = "h720_superfast_crf28_key0.5"


def frame_rate(raw: str) -> float:
    """Return a clip's frame rate for frame stepping; 25 when ffprobe gave none."""
    try:
        return float(Fraction(raw)) or 25.0
    except (ValueError, ZeroDivisionError):
        return 25.0


def parse_sections(raw: Any, src_dur: float) -> list[models.ClipSection]:
    """Validate sections sent by the page; clamp them to the clip and sort them."""
    if not isinstance(raw, list):
        raise ValueError("'sections' must be a list or null")
    sections: list[models.ClipSection] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"section {idx + 1}: must be an object")
        in_raw, out_raw, note = item.get("in"), item.get("out"), item.get("note", "")
        for value in (in_raw, out_raw):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"section {idx + 1}: 'in' and 'out' must be numbers")
        if not isinstance(note, str):
            raise ValueError(f"section {idx + 1}: 'note' must be text")
        in_s = round(min(max(float(in_raw), 0.0), src_dur), 3)
        out_s = round(min(max(float(out_raw), 0.0), src_dur), 3)
        if out_s <= in_s:
            raise ValueError(f"section {idx + 1}: the end must be after the start")
        sections.append(models.ClipSection(in_s=in_s, out_s=out_s, note=note.strip()))
    sections.sort(key=lambda s: (s.in_s, s.out_s))
    return sections


def parse_range(header: str | None, size: int) -> tuple[int, int] | None:
    """Return the inclusive byte range of a single-range header, or None for the whole file.

    Raises ValueError when the range lies outside the file.
    """
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", (header or "").strip())
    if match is None or match.groups() == ("", ""):
        return None
    first, last = match.groups()
    if first == "":
        start, end = max(0, size - int(last)), size - 1
    else:
        start, end = int(first), min(int(last), size - 1) if last else size - 1
    if start > end or start >= size:
        raise ValueError(f"range {header!r} is outside the file ({size} bytes)")
    return start, end


def _preview_path(cid: str, tech: models.TechnicalClip, src: Path) -> Path:
    st = src.stat()
    key = f"{tech.rel_path}|{st.st_size}|{st.st_mtime_ns}|{tech.is_hlg}|{PREVIEW_TAG}"
    return paths.CLIP_PREVIEWS_DIR / f"{cid}_{hashlib.sha256(key.encode()).hexdigest()[:12]}.mp4"


def _preview_cmd(tech: models.TechnicalClip, src: Path, out: Path) -> list[str]:
    color = f"{hlg_tonemap_filter(True)}," if tech.is_hlg else ""
    # Keyframes every half second and no B-frames keep seeking and frame stepping quick.
    return [
        "ffmpeg", "-y", "-v", "error", "-nostdin", "-nostats", "-progress", "pipe:1",
        "-i", str(src),
        "-map", "0:v:0", "-map", "0:a:0?", "-sn", "-dn",
        "-vf", f"scale=-2:'min(720,ih)':flags=fast_bilinear,{color}format=yuv420p",
        "-c:v", "libx264", "-preset", "superfast", "-crf", "28", "-bf", "0",
        "-force_key_frames", "expr:gte(t,n_forced*0.5)",
        "-c:a", "aac", "-b:a", "128k", "-ac", "2",
        "-movflags", "+faststart", "-f", "mp4", str(out),
    ]  # fmt: skip


class PreviewStore:
    """Encodes browser-playable previews in the background, the last opened clip first."""

    def __init__(self, technical: dict[str, models.TechnicalClip]) -> None:
        self.technical = technical
        self._cond = threading.Condition()
        self._queue: deque[str] = deque()
        self._progress: dict[str, float] = {}
        self._errors: dict[str, str] = {}
        self._procs: set[subprocess.Popen[str]] = set()
        self._threads: list[threading.Thread] = []
        self._closed = False

    def start(self, workers: int = PREVIEW_WORKERS) -> None:
        for _ in range(workers):
            thread = threading.Thread(target=self._work, daemon=True)
            thread.start()
            self._threads.append(thread)

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._queue.clear()
            procs = list(self._procs)
            self._cond.notify_all()
        for proc in procs:
            proc.terminate()
        for thread in self._threads:
            thread.join(timeout=5)  # Lets each worker remove its unfinished file.

    def file(self, cid: str) -> Path | None:
        """Return the finished preview of a clip, or None."""
        src = paths.resolve_media_path(self.technical[cid].rel_path)
        if not src.is_file():
            return None
        out = _preview_path(cid, self.technical[cid], src)
        return out if out.is_file() else None

    def request(self, cid: str, urgent: bool = True, retry: bool = False) -> dict[str, Any]:
        """Queue a clip if needed and return its state: ready, working, waiting or error."""
        src = paths.resolve_media_path(self.technical[cid].rel_path)
        if not src.is_file():
            return {"state": "error", "error": f"File not found: {src}"}
        if self.file(cid) is not None:
            return {"state": "ready"}
        with self._cond:
            if retry:
                self._errors.pop(cid, None)
            if cid in self._errors:
                return {"state": "error", "error": self._errors[cid]}
            if cid in self._progress:
                return {"state": "working", "progress": round(self._progress[cid], 3)}
            if cid not in self._queue:
                (self._queue.appendleft if urgent else self._queue.append)(cid)
                self._cond.notify()
            elif urgent and self._queue[0] != cid:
                self._queue.remove(cid)
                self._queue.appendleft(cid)
            return {"state": "waiting"}

    def _work(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._closed:
                    self._cond.wait()
                if self._closed:
                    return
                cid = self._queue.popleft()
                self._progress[cid] = 0.0
            error = ""
            try:
                self.encode(cid)
            except (OSError, RuntimeError) as exc:
                error = str(exc)
            with self._cond:
                self._progress.pop(cid, None)
                if error and not self._closed:
                    self._errors[cid] = error
                    print(f"{cid}: preview failed: {error}", file=sys.stderr)

    def encode(self, cid: str) -> bool:
        """Encode one preview. Returns False when it was already there."""
        if self.file(cid) is not None:
            return False
        tech = self.technical[cid]
        src = paths.resolve_media_path(tech.rel_path)
        out = _preview_path(cid, tech, src)
        part = out.with_suffix(".part")
        log: list[str] = []
        with self._cond:
            if self._closed:
                raise RuntimeError("stopped")
            proc = subprocess.Popen(
                _preview_cmd(tech, src, part),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                start_new_session=True,  # Ctrl+C reaches ffmpeg through close(), not directly.
            )
            self._procs.add(proc)
        try:
            assert proc.stdout is not None
            with proc.stdout:
                for line in proc.stdout:
                    key, eq, value = line.strip().partition("=")
                    if key == "out_time_us" and value.isdigit():
                        if tech.src_dur > 0:
                            self._progress[cid] = min(1.0, int(value) / 1e6 / tech.src_dur)
                    elif not (eq and re.fullmatch(r"[a-z0-9_]+", key)):
                        log.append(line.strip())
            if proc.wait() != 0:
                raise RuntimeError(" / ".join(log[-3:]) or f"ffmpeg exit code {proc.returncode}")
            os.replace(part, out)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
            part.unlink(missing_ok=True)
            with self._cond:
                self._procs.discard(proc)
        return True


class ReviewApp:
    """Clip data, marks and previews behind the HTTP handler."""

    def __init__(
        self,
        clip_ids: list[str],
        library: tuple[
            dict[str, models.TechnicalClip],
            dict[str, models.EditorialClip],
            dict[str, list[models.SourceSubtitleCue]],
        ],
    ) -> None:
        self.clip_ids = clip_ids
        self.technical, self.editorial, self.subtitles = library
        self.previews = PreviewStore({cid: self.technical[cid] for cid in clip_ids})
        self._save_lock = threading.Lock()

    def clips_payload(self) -> dict[str, Any]:
        selects = models.load_selects()
        clips = []
        for cid in self.clip_ids:
            tech, ed = self.technical[cid], self.editorial.get(cid)
            sections = selects.get(cid)
            clips.append(
                {
                    "id": cid,
                    "filename": tech.filename,
                    "cam": tech.cam,
                    "date": tech.date,
                    "tod": tech.tod,
                    "fps": frame_rate(tech.fps),
                    "dur": tech.src_dur,
                    "day": ed.day_num if ed else 0,
                    "role": ed.role if ed else "",
                    "rating": ed.rating if ed else 0,
                    "summary": ed.visual_summary if ed else "",
                    "suggested": [
                        {"in": w.in_s, "out": w.out_s, "note": w.note}
                        for w in (ed.best_windows if ed else [])
                    ],
                    "speech": [
                        {"in": c.src_in, "out": c.src_out, "text": c.fi or c.en}
                        for c in self.subtitles.get(cid, [])
                    ],
                    "sections": (
                        None
                        if sections is None
                        else [models.clip_section_to_dict(s) for s in sections]
                    ),
                }
            )
        return {"clips": clips}

    def save_sections(self, cid: str, raw: Any) -> list[dict[str, Any]] | None:
        """Store the marks of one clip. None clears them: the clip is not reviewed."""
        sections = None if raw is None else parse_sections(raw, self.technical[cid].src_dur)
        with self._save_lock:
            # Read again each time so that only this clip changes in the file.
            selects = models.load_selects()
            if sections is None:
                selects.pop(cid, None)
            else:
                selects[cid] = sections
            models.save_selects(selects)
        return None if sections is None else [models.clip_section_to_dict(s) for s in sections]


class ReviewHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: ReviewServer

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        self._send(status, json.dumps(payload).encode("utf-8"), "application/json")

    def _error(self, status: HTTPStatus, message: str) -> None:
        self.close_connection = True
        self._json({"error": message}, status)

    def _local_request(self) -> bool:
        """Refuse other host names, so a web page elsewhere cannot reach the server."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        if host in ("127.0.0.1", "localhost"):
            return True
        self._error(HTTPStatus.FORBIDDEN, "Open this page on http://127.0.0.1")
        return False

    def _clip_id(self, cid: str) -> str | None:
        if cid in self.server.app.previews.technical:
            return cid
        self._error(HTTPStatus.NOT_FOUND, f"Unknown clip {cid!r}")
        return None

    def do_GET(self) -> None:
        if not self._local_request():
            return
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        parts = url.path.strip("/").split("/")
        try:
            if url.path == "/":
                self._send(HTTPStatus.OK, PAGE_HTML.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/clips":
                self._json(self.server.app.clips_payload())
            elif len(parts) == 3 and parts[:2] == ["api", "preview"]:
                if (cid := self._clip_id(parts[2])) is not None:
                    self._json(
                        self.server.app.previews.request(
                            cid, urgent="ahead" not in query, retry="retry" in query
                        )
                    )
            elif len(parts) == 2 and parts[0] == "media":
                if (cid := self._clip_id(parts[1])) is not None:
                    self._send_media(cid)
            else:
                self._error(HTTPStatus.NOT_FOUND, "Not found")
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True  # The browser dropped the request, e.g. after a seek.
        except (OSError, ValueError) as exc:
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    def do_PUT(self) -> None:
        if not self._local_request():
            return
        parts = urlsplit(self.path).path.strip("/").split("/")
        if len(parts) != 3 or parts[:2] != ["api", "sections"]:
            self._error(HTTPStatus.NOT_FOUND, "Not found")
            return
        # A JSON content type cannot be sent from another site without its permission check.
        if self.headers.get_content_type() != "application/json":
            self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Expected application/json")
            return
        length = self.headers.get("Content-Length") or ""
        if not length.isdigit() or int(length) > MAX_BODY_BYTES:
            self._error(HTTPStatus.BAD_REQUEST, "Bad Content-Length")
            return
        body = self.rfile.read(int(length))
        if (cid := self._clip_id(parts[2])) is None:
            return
        try:
            payload = json.loads(body)
            if not isinstance(payload, dict) or "sections" not in payload:
                raise ValueError("expected an object with 'sections'")
            raw = payload["sections"]
            if raw is not None:
                parse_sections(raw, self.server.app.technical[cid].src_dur)
        except ValueError as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))
            return
        try:
            self._json({"sections": self.server.app.save_sections(cid, raw)})
        except (OSError, ValueError) as exc:
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    def _send_media(self, cid: str) -> None:
        path = self.server.app.previews.file(cid)
        if path is None:
            self._error(HTTPStatus.NOT_FOUND, f"No preview for {cid} yet")
            return
        with path.open("rb") as fh:
            size = os.fstat(fh.fileno()).st_size
            try:
                span = parse_range(self.headers.get("Range"), size)
            except ValueError:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            start, end = span or (0, size - 1)
            self.send_response(HTTPStatus.PARTIAL_CONTENT if span else HTTPStatus.OK)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if span:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            fh.seek(start)
            left = end - start + 1
            while left > 0 and (chunk := fh.read(min(CHUNK_BYTES, left))):
                self.wfile.write(chunk)
                left -= len(chunk)


class ReviewServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int, app: ReviewApp) -> None:
        self.app = app
        super().__init__(("127.0.0.1", port), ReviewHandler)


def prepare_all(app: ReviewApp) -> int:
    """Encode every missing preview. Returns the number of failures."""
    failed = 0
    for n, cid in enumerate(app.clip_ids, start=1):
        try:
            done = "encoded" if app.previews.encode(cid) else "already there"
        except (OSError, RuntimeError) as exc:
            failed += 1
            done = f"FAILED: {exc}"
        print(f"[{n}/{len(app.clip_ids)}] {cid}: {done}", flush=True)
    return failed


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Watch the raw clips in a browser and mark the sections to use in the edit."
    )
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--days", default=None, help="Comma-separated day numbers to review (default: all)."
    )
    scope.add_argument(
        "--clips", default=None, help="Comma-separated clip UIDs to review (default: all)."
    )
    parser.add_argument(
        "--port", type=int, default=DEFAULT_PORT, help=f"Server port (default: {DEFAULT_PORT})."
    )
    parser.add_argument("--no-open", action="store_true", help="Do not open the browser.")
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Encode the previews of all clips in the scope and exit, so nothing has to load later.",
    )
    return parser


def _stop_like_ctrl_c() -> None:
    """Let a closed terminal or a plain kill stop the running ffmpeg processes too."""
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.default_int_handler)


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if paths.FILM_JSON.is_file():
            film = models.load_film()
            paths.RAW_MEDIA_ROOT = paths.resolve_raw_media_root(film.raw_media_root)
        library = models.load_library()
        models.load_selects()  # Stop here on a broken file instead of at the first save.
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    paths.ensure_dirs()
    technical, editorial, _ = library

    clip_ids = sorted(technical, key=lambda cid: technical[cid].idx)
    try:
        if args.days is not None:
            days = _parse_days_arg(args.days, {ed.day_num for ed in editorial.values()})
            clip_ids = [c for c in clip_ids if c in editorial and editorial[c].day_num in days]
        elif args.clips is not None:
            wanted = set(_parse_clips_arg(args.clips, technical))
            clip_ids = [c for c in clip_ids if c in wanted]
    except ValueError as exc:
        parser.error(str(exc))
    if not clip_ids:
        print("No clips to review. Run ingest_footage.py first.", file=sys.stderr)
        return 1

    app = ReviewApp(clip_ids, library)
    _stop_like_ctrl_c()
    if args.prepare:
        try:
            return 1 if prepare_all(app) else 0
        except KeyboardInterrupt:
            return 130

    try:
        server = ReviewServer(args.port, app)
    except OSError as exc:
        print(f"Cannot use port {args.port}: {exc}. Try another --port.", file=sys.stderr)
        return 1
    app.previews.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Reviewing {len(clip_ids)} clips at {url}\nMarks are saved in {paths.SELECTS_JSON}")
    print("Press Ctrl+C to stop.", flush=True)
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
        app.previews.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
