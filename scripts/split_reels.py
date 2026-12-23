#!/usr/bin/env python3
"""Split an edited reel into one file per shot, using FFmpeg's scdet scene-change filter.

    python scripts/split_reels.py reel.mp4 --dry-run          # list the shots, write nothing
    python scripts/split_reels.py reel.mp4 --out shots/ --threshold 7 --min-shot 1.5
    python scripts/split_reels.py a.mp4 b.mov                 # several reels

For every input it writes `{stem}_shot001.ext`, `{stem}_shot002.ext`, ... and a manifest
`{stem}_shots.json` (source, method, frame and time ranges, cut scores) into --out
(default: `{stem}_shots/` next to the input).

- A cut is a frame whose scdet score is at least --threshold (default 7.0). Shots shorter
  than --min-shot seconds (default 1.5) are merged into the shot before them (a short
  first shot into the one after it).
- Intra-only codecs (ProRes, MJPEG, DNxHD, FFV1, ...) are cut by stream copy: no loss.
  Any other codec is cut frame-exactly by decoding and re-encoding (H.264, CRF 12, AAC);
  that decodes the reel once per shot, so it is slow for long reels. Stream copy of
  inter-frame video would start shots on the wrong frame, so it is never used.
- Existing files are never overwritten: if any target exists, nothing is written and the
  script exits with 1. Exit codes: 0 done, 1 error, 2 usage error.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

DEFAULT_THRESHOLD = 7.0
DEFAULT_MIN_SHOT_S = 1.5

# Codecs in which every frame is a keyframe, so that a stream copy can start on any frame.
INTRA_ONLY_CODECS = frozenset(
    {
        "prores", "mjpeg", "dnxhd", "ffv1", "huffyuv", "ffvhuff", "utvideo", "magicyuv",
        "rawvideo", "v210", "v410", "cfhd", "jpeg2000", "png", "apv", "r210", "r10k",
    }
)


@dataclass
class Shot:
    index: int
    start_frame: int
    end_frame: int  # exclusive
    start_s: float
    end_s: float
    score: float = 0.0  # scdet score of the first frame (0 for the first shot)
    file: str = ""

    @property
    def frames(self) -> int:
        return self.end_frame - self.start_frame

    @property
    def dur_s(self) -> float:
        return self.end_s - self.start_s


@dataclass
class FrameScore:
    n: int
    t: float
    score: float


_FRAME_RE = re.compile(r"frame:(\d+)\s+pts:\S+\s+pts_time:(\S+)")
_SCORE_RE = re.compile(r"lavfi\.scd\.score=([0-9.eE+-]+)")


def parse_scdet_metadata(text: str) -> list[FrameScore]:
    """Parse `metadata=print` output of scdet: one frame line, then its score line."""
    out: list[FrameScore] = []
    cur: tuple[int, float] | None = None
    for line in text.splitlines():
        m = _FRAME_RE.search(line)
        if m:
            cur = (int(m.group(1)), float(m.group(2)))
            continue
        m = _SCORE_RE.search(line)
        if m and cur is not None:
            out.append(FrameScore(cur[0], cur[1], float(m.group(1))))
            cur = None
    return out


def build_shots(
    scores: Sequence[FrameScore],
    end_time_s: float,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    min_shot_s: float = DEFAULT_MIN_SHOT_S,
) -> list[Shot]:
    """Shots from the frame scores. `end_time_s` is where the last frame ends."""
    if not scores:
        return []
    frames = list(scores)
    starts = [0] + [i for i, f in enumerate(frames) if i > 0 and f.score >= threshold]
    shots: list[Shot] = []
    for k, i in enumerate(starts):
        nxt = starts[k + 1] if k + 1 < len(starts) else len(frames)
        shots.append(
            Shot(
                index=0,
                start_frame=i,
                end_frame=nxt,
                start_s=frames[i].t,
                end_s=frames[nxt].t if nxt < len(frames) else end_time_s,
                score=frames[i].score if i > 0 else 0.0,
            )
        )
    # A short shot joins the one before it; a short first shot joins the one after it.
    merged: list[Shot] = []
    for sh in shots:
        if merged and sh.dur_s < min_shot_s:
            prev = merged[-1]
            prev.end_frame, prev.end_s = sh.end_frame, sh.end_s
        else:
            merged.append(sh)
    if len(merged) > 1 and merged[0].dur_s < min_shot_s:
        first, second = merged[0], merged[1]
        second.start_frame, second.start_s, second.score = first.start_frame, first.start_s, 0.0
        merged.pop(0)
    for n, sh in enumerate(merged, start=1):
        sh.index = n
    return merged


def is_intra_only(codec: str) -> bool:
    return codec.lower() in INTRA_ONLY_CODECS


def plan_targets(src: Path, out_dir: Path, n_shots: int, copy: bool) -> tuple[list[Path], Path]:
    """File names of the shots and of the manifest."""
    ext = src.suffix if copy else ".mp4"
    width = max(3, len(str(n_shots)))
    files = [out_dir / f"{src.stem}_shot{i:0{width}d}{ext}" for i in range(1, n_shots + 1)]
    return files, out_dir / f"{src.stem}_shots.json"


def probe(src: Path) -> dict:
    cmd = ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(src)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {src}: {proc.stderr.strip()}")
    info = json.loads(proc.stdout)
    video = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    if video is None:
        raise RuntimeError(f"{src} has no video stream")
    has_audio = any(s.get("codec_type") == "audio" for s in info.get("streams", []))
    rate = str(video.get("avg_frame_rate") or video.get("r_frame_rate") or "0/1")
    num, _, den = rate.partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    return {
        "codec": str(video.get("codec_name", "")),
        "fps": fps,
        "fps_str": rate,
        "has_audio": has_audio,
        "duration": float(info.get("format", {}).get("duration") or video.get("duration") or 0.0),
    }


def scan_scores(src: Path, threshold: float) -> list[FrameScore]:
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(src), "-an",
        "-vf", f"scdet=threshold={threshold},metadata=mode=print:key=lavfi.scd.score:file=-",
        "-f", "null", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"scdet failed for {src}: {proc.stderr.strip()}")
    return parse_scdet_metadata(proc.stdout)


def cut_command(src: Path, target: Path, shot: Shot, info: dict, copy: bool) -> list[str]:
    """FFmpeg command for one shot. `-n` makes FFmpeg itself refuse to overwrite."""
    base = ["ffmpeg", "-v", "error", "-nostdin", "-n"]
    end_s = shot.end_s
    if copy:
        # Every frame is a keyframe: seek to the first frame, stop before the next shot.
        return [
            *base, "-ss", f"{shot.start_s:.6f}", "-i", str(src), "-t", f"{end_s - shot.start_s:.6f}",
            "-map", "0:v:0", *(["-map", "0:a?"] if info["has_audio"] else []),
            "-c", "copy", "-avoid_negative_ts", "make_zero", str(target),
        ]
    vf = (
        f"trim=start_frame={shot.start_frame}:end_frame={shot.end_frame},setpts=PTS-STARTPTS"
    )
    cmd = [*base, "-i", str(src), "-vf", vf]
    if info["has_audio"]:
        cmd += ["-af", f"atrim=start={shot.start_s:.6f}:end={end_s:.6f},asetpts=PTS-STARTPTS"]
    cmd += ["-c:v", "libx264", "-crf", "12", "-preset", "medium", "-pix_fmt", "yuv420p"]
    if info["has_audio"]:
        cmd += ["-c:a", "aac", "-b:a", "256k"]
    cmd += ["-movflags", "+faststart", str(target)]
    return cmd


def split_reel(
    src: Path,
    out_dir: Path,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    min_shot_s: float = DEFAULT_MIN_SHOT_S,
    dry_run: bool = False,
    log=print,
) -> int:
    """Split one reel. Returns 0, or 1 on an error or when a target file exists."""
    info = probe(src)
    copy = is_intra_only(info["codec"])
    scores = scan_scores(src, threshold)
    if not scores:
        log(f"{src.name}: no video frames found")
        return 1
    frame_dur = 1.0 / info["fps"] if info["fps"] > 0 else 0.0
    end_time = scores[-1].t + frame_dur
    shots = build_shots(scores, end_time, threshold=threshold, min_shot_s=min_shot_s)
    files, manifest = plan_targets(src, out_dir, len(shots), copy)
    for sh, f in zip(shots, files):
        sh.file = f.name

    method = "stream copy (intra-only codec)" if copy else "frame-exact re-encode (H.264 CRF 12)"
    log(f"{src.name}: {len(scores)} frames, codec {info['codec']}, {len(shots)} shot(s), {method}")
    for sh in shots:
        log(
            f"  {sh.index:3d}  frames {sh.start_frame:5d}-{sh.end_frame - 1:5d}  "
            f"{sh.start_s:8.3f}s - {sh.end_s:8.3f}s  ({sh.dur_s:5.2f}s)  score {sh.score:5.1f}  {sh.file}"
        )
    if dry_run:
        log("  dry run: nothing written")
        return 0

    existing = [p for p in (*files, manifest) if p.exists()]
    if existing:
        log("Refusing to overwrite existing files, nothing written:")
        for p in existing:
            log(f"  {p}")
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for sh, target in zip(shots, files):
        proc = subprocess.run(cut_command(src, target, sh, info, copy), capture_output=True, text=True)
        if proc.returncode != 0:
            log(f"FFmpeg failed for shot {sh.index}: {proc.stderr.strip()}")
            log(f"  {len(written)} shot file(s) were written before the failure: {out_dir}")
            return 1
        written.append(target)
    payload = {
        "schema_version": 1,
        "source": src.name,
        "method": "copy" if copy else "reencode",
        "codec": info["codec"],
        "fps": info["fps_str"],
        "threshold": threshold,
        "min_shot_s": min_shot_s,
        "frames": len(scores),
        "shots": [{**asdict(sh), "frames": sh.frames, "dur_s": round(sh.dur_s, 6)} for sh in shots],
    }
    with open(manifest, "x", encoding="utf-8") as fh:  # "x": never overwrite.
        fh.write(json.dumps(payload, indent=2) + "\n")
    log(f"  wrote {len(written)} shot(s) and {manifest.name} to {out_dir}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("inputs", nargs="+", type=Path, help="edited reel(s) to split")
    p.add_argument("--out", type=Path, default=None, help="output folder (default: {stem}_shots next to each input)")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="scdet score that makes a cut (default 7.0)")
    p.add_argument("--min-shot", type=float, default=DEFAULT_MIN_SHOT_S, help="shortest shot in seconds; shorter ones merge into the shot before (default 1.5)")
    p.add_argument("--dry-run", action="store_true", help="list the shots and files; write nothing")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.threshold <= 0 or args.min_shot < 0:
        print("--threshold must be > 0 and --min-shot >= 0.", file=sys.stderr)
        return 2
    missing = [p for p in args.inputs if not p.is_file()]
    if missing:
        print("Input not found: " + ", ".join(str(p) for p in missing), file=sys.stderr)
        return 2
    status = 0
    for src in args.inputs:
        out_dir = args.out if args.out is not None else src.parent / f"{src.stem}_shots"
        try:
            status |= split_reel(
                src, out_dir, threshold=args.threshold, min_shot_s=args.min_shot, dry_run=args.dry_run
            )
        except (RuntimeError, OSError) as exc:
            print(f"{src.name}: {exc}", file=sys.stderr)
            status |= 1
    return status


if __name__ == "__main__":
    sys.exit(main())
