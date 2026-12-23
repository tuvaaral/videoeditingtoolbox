#!/usr/bin/env python3
"""Ingest raw video footage into library/technical.json, editorial.json, and subtitles_source.json.

Scans a raw footage directory recursively, probes media streams with ffprobe,
classifies cameras by filename/codec heuristics (plus optional --camera-rules),
groups clips chronologically into day_num (1..N), and optionally runs a fast
CPU int8 faster-whisper 'small' speech-detection pass (--scan-speech).
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import re
import subprocess
import sys
import wave
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from v2 import models, paths, speech_scan  # noqa: E402

VIDEO_EXTS = frozenset({".mp4", ".mov", ".mkv"})


def parse_camera_rules(raw_rules: Sequence[str] | None) -> list[tuple[str, str]]:
    """Parse repeatable/comma-separated PATTERN=TAG camera rules."""
    rules: list[tuple[str, str]] = []
    if not raw_rules:
        return rules
    for item in raw_rules:
        for token in item.split(","):
            entry = token.strip()
            if not entry:
                continue
            if "=" not in entry:
                raise ValueError(
                    f"Invalid --camera-rules entry {entry!r}; expected PATTERN=CAMERA_TAG"
                )
            pattern, tag = entry.split("=", 1)
            pattern = pattern.strip()
            tag = tag.strip().upper()
            if not pattern or not tag:
                raise ValueError(
                    f"Invalid --camera-rules entry {entry!r}; expected PATTERN=CAMERA_TAG"
                )
            rules.append((pattern.lower(), tag))
    return rules


def detect_camera(
    filename: str,
    rel_path: str,
    *,
    is_hlg: bool = False,
    encoder: str = "",
    custom_rules: Sequence[tuple[str, str]] = (),
) -> str:
    """Detect camera tag (OSMO, GOPRO, DRONE, PHONE, CAM) via rules and heuristics."""
    haystack = f"{rel_path} {filename}".lower()
    fname_upper = filename.upper()
    enc_lower = encoder.lower()

    for pattern, tag in custom_rules:
        if pattern in haystack:
            return tag

    if any(k in haystack or k in enc_lower for k in ("drone", "mavic", "avata", "autel", "air3", "mini3", "mini4")):
        return "DRONE"
    if fname_upper.startswith(("DJI_", "OSMO")) or "osmo" in haystack or "dji" in enc_lower:
        return "OSMO"
    if fname_upper.startswith(("GH", "GX", "GOPR", "GP")) or "gopro" in haystack or "gopro" in enc_lower:
        return "GOPRO"
    if (
        fname_upper.startswith(("PXL_", "VID_", "IMG_", "MOV_"))
        or re.match(r"^\d{8}_\d{6}", filename) is not None
        or is_hlg
        or any(k in enc_lower for k in ("apple", "samsung", "google", "pixel", "android", "iphone"))
    ):
        return "PHONE"
    return "CAM"


def _parse_datetime_from_name(filename: str) -> tuple[str, str] | None:
    # e.g. 20250101_143022 or VID_20250101_143022 or PXL_20250101_143022
    m = re.search(r"(20\d{2})(\d{2})(\d{2})[_-]?(\d{2})(\d{2})(\d{2})", filename)
    if m:
        y, mo, d, hh, mm, ss = m.groups()
        if 1 <= int(mo) <= 12 and 1 <= int(d) <= 31 and int(hh) <= 23 and int(mm) <= 59 and int(ss) <= 59:
            return f"{y}{mo}{d}", f"{hh}{mm}{ss}"
    # e.g. 2026-08-15_14-30-22
    m2 = re.search(r"(20\d{2})-(\d{2})-(\d{2})[T _-](\d{2})[:.-](\d{2})[:.-](\d{2})", filename)
    if m2:
        y, mo, d, hh, mm, ss = m2.groups()
        return f"{y}{mo}{d}", f"{hh}{mm}{ss}"
    return None


def _parse_iso_creation_time(raw: str | None) -> tuple[str, str] | None:
    if not raw:
        return None
    cleaned = raw.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(cleaned)
        return dt.strftime("%Y%m%d"), dt.strftime("%H%M%S")
    except ValueError:
        return None


def probe_video_file(file_path: Path) -> dict[str, Any]:
    """Probe one video file with ffprobe and extract technical stream metadata."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(file_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {file_path}: {proc.stderr.strip()}")
    info = json.loads(proc.stdout)
    streams = info.get("streams", [])
    fmt = info.get("format", {})

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if v_stream is None:
        raise RuntimeError(f"No video stream found in {file_path}")

    width = int(v_stream.get("width") or 0)
    height = int(v_stream.get("height") or 0)
    fps = str(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "30000/1001")
    if fps in ("0/0", "0", ""):
        fps = str(v_stream.get("r_frame_rate") or "30000/1001")

    color_transfer = str(v_stream.get("color_transfer") or "unknown")
    is_hlg = color_transfer.lower() == "arib-std-b67"

    dur_raw = fmt.get("duration") or v_stream.get("duration") or 0.0
    src_dur = round(float(dur_raw), 3)

    fmt_tags = fmt.get("tags") or {}
    v_tags = v_stream.get("tags") or {}
    encoder = " ".join(
        str(x)
        for x in (
            fmt_tags.get("encoder", ""),
            fmt_tags.get("com.apple.quicktime.make", ""),
            fmt_tags.get("com.android.manufacturer", ""),
            v_tags.get("handler_name", ""),
        )
        if x
    )

    dt_pair = _parse_datetime_from_name(file_path.name)
    if dt_pair is None:
        # QuickTime's creationdate is the recording time in local time, whereas
        # creation_time can be UTC or the time the file was imported.
        dt_pair = _parse_iso_creation_time(fmt_tags.get("com.apple.quicktime.creationdate"))
    if dt_pair is None:
        dt_pair = _parse_iso_creation_time(
            fmt_tags.get("creation_time") or v_tags.get("creation_time")
        )
    if dt_pair is None:
        mtime_dt = datetime.fromtimestamp(file_path.stat().st_mtime)
        dt_pair = (mtime_dt.strftime("%Y%m%d"), mtime_dt.strftime("%H%M%S"))

    return {
        "width": width,
        "height": height,
        "fps": fps,
        "color_transfer": color_transfer,
        "is_hlg": is_hlg,
        "src_dur": src_dur,
        "has_audio": a_stream is not None,
        "encoder": encoder,
        "date": dt_pair[0],
        "tod": dt_pair[1],
    }


def discover_video_files(raw_dir: Path) -> list[Path]:
    """Recursively find video files under raw_dir, ignoring hidden files/directories."""
    found: list[Path] = []
    for p in raw_dir.rglob("*"):
        if not p.is_file():
            continue
        if any(part.startswith(".") for part in p.relative_to(raw_dir).parts):
            continue
        if p.suffix.lower() in VIDEO_EXTS:
            found.append(p)
    found.sort(key=lambda p: p.relative_to(raw_dir).as_posix().lower())
    return found


def _clip_number(cid: str) -> int:
    match = re.fullmatch(r"c(\d+)", cid)
    return int(match.group(1)) if match else 0


def match_existing_clips(
    probed: Sequence[tuple[str, float]],
    existing: dict[str, models.TechnicalClip],
) -> dict[str, str]:
    """Map each known (rel_path, src_dur) of a probed file to its existing clip id.

    Files are matched by rel_path. A file at a new path (moved, or ingested with another
    --raw-dir) still matches when its name and duration fit exactly one existing clip
    whose old path is gone, and no other new file fits that clip.
    """
    cid_by_rel = {c.rel_path: cid for cid, c in existing.items()}
    matched = {rel: cid_by_rel[rel] for rel, _ in probed if rel in cid_by_rel}
    gone = {cid: c for cid, c in existing.items() if cid not in set(matched.values())}

    candidates: dict[str, list[str]] = {}
    for rel, dur in probed:
        if rel in matched:
            continue
        name = rel.rsplit("/", 1)[-1].lower()
        candidates[rel] = [
            cid
            for cid, c in gone.items()
            if c.filename.lower() == name and abs(c.src_dur - dur) <= 0.05
        ]
    claims = [cid for cids in candidates.values() for cid in cids]
    for rel, cids in candidates.items():
        if len(cids) == 1 and claims.count(cids[0]) == 1:
            matched[rel] = cids[0]
    return matched


def _extract_mono_16k(src_video: Path, tmp_wav: Path) -> np.ndarray:
    tmp_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(src_video),
        "-vn",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(tmp_wav),
    ]
    subprocess.run(cmd, check=True)
    with wave.open(str(tmp_wav), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def segments_to_candidates(segs: Any, clip_dur: float) -> list[speech_scan.Candidate]:
    """Whisper segments (faster-whisper objects) as filter candidates; too short ones go."""
    out: list[speech_scan.Candidate] = []
    for seg in segs:
        text = str(seg.text or "").strip()
        if not text:
            continue
        s_in = round(max(0.0, float(seg.start)), 3)
        s_out = round(min(clip_dur, float(seg.end)), 3)
        if s_out - s_in < 0.25:
            continue
        out.append(
            speech_scan.Candidate(
                start=s_in,
                end=s_out,
                text=text,
                avg_logprob=getattr(seg, "avg_logprob", None),
                no_speech_prob=getattr(seg, "no_speech_prob", None),
                compression_ratio=getattr(seg, "compression_ratio", None),
            )
        )
    return out


AUTO_LANGUAGE = "auto"
LANG_MIN_PROB = 0.5  # A detected language below this probability is not recorded.
LANG_CONTEXT_S = 0.5  # Detection needs some audio: very short cues get this much around them.
LANG_MIN_S = 1.5


def detect_candidate_languages(
    whisper_model: Any, audio: np.ndarray, cands: Sequence[speech_scan.Candidate]
) -> None:
    """Set `lang` on each candidate from the audio of its own time span (16 kHz mono)."""
    sr = 16000
    for c in cands:
        a, b = c.start, c.end
        if b - a < LANG_MIN_S:
            pad = (LANG_MIN_S - (b - a)) / 2 + LANG_CONTEXT_S
            a, b = a - pad, b + pad
        chunk = audio[max(0, int(a * sr)) : max(0, int(b * sr))]
        if chunk.size < sr // 2:
            continue
        try:
            lang, prob, _ = whisper_model.detect_language(audio=chunk)
        except Exception as exc:  # Detection is a bonus: the cue stays in the film language.
            print(f"  language detection failed ({exc}); cue left in the film language", file=sys.stderr)
            return
        if lang and float(prob) >= LANG_MIN_PROB:
            c.lang = str(lang).lower()


def candidates_to_cues(
    cid: str, kept: Sequence[speech_scan.Candidate]
) -> list[models.SourceSubtitleCue]:
    return [
        models.SourceSubtitleCue(
            cue_id=f"{cid}_{seq:02d}",
            src_in=c.start,
            src_out=c.end,
            fi=c.text,
            en="",
            status="draft_small",
            check=True,
            whisper_raw=c.text,
            lang=c.lang,
        )
        for seq, c in enumerate(kept, start=1)
    ]


def _scan_clip_speech(
    whisper_model: Any,
    src_video: Path,
    cid: str,
    clip_dur: float,
    language: str,
    tmp_wav: Path,
) -> tuple[list[models.SourceSubtitleCue], list[speech_scan.Dropped]]:
    """Scan one clip. Returns the cues that passed the hallucination filter and the dropped ones."""
    audio: np.ndarray | None = None
    try:
        audio = _extract_mono_16k(src_video, tmp_wav)
        if audio.size == 0:
            return [], []
        auto = language == AUTO_LANGUAGE
        extra: dict[str, Any] = {}
        if auto and "multilingual" in inspect.signature(whisper_model.transcribe).parameters:
            extra["multilingual"] = True  # Detect the language per 30 s window, not once.
        segs, _ = whisper_model.transcribe(
            audio,
            language=None if auto else language,
            beam_size=3,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 350, "speech_pad_ms": 150},
            condition_on_previous_text=False,
            no_speech_threshold=0.75,
            **extra,
        )
        kept, dropped = speech_scan.filter_candidates(segments_to_candidates(segs, clip_dur))
        if auto:
            detect_candidate_languages(whisper_model, audio, kept)
        return candidates_to_cues(cid, kept), dropped
    finally:
        if tmp_wav.exists():
            tmp_wav.unlink()
        if audio is not None:
            del audio
        gc.collect()


def _report_dropped(all_dropped: dict[str, list[speech_scan.Dropped]]) -> None:
    """Print what the hallucination filter dropped and keep the list in cache/."""
    total = sum(len(v) for v in all_dropped.values())
    if not total:
        return
    print(f"Hallucination filter dropped {total} segment(s):")
    for cid, items in all_dropped.items():
        for d in items:
            print(f"  {cid} [{d.start:.2f}s, {d.end:.2f}s] {d.text!r}: {d.reason}")
    report = paths.CACHE_DIR / "speech_scan_dropped.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        json.dumps(
            {cid: [vars(d) for d in items] for cid, items in all_dropped.items()},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"  (list kept in {report})")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest raw footage directory into library/technical.json, editorial.json, and subtitles_source.json."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        required=True,
        help="Root directory containing raw video footage (scanned recursively).",
    )
    parser.add_argument(
        "--camera-rules",
        action="append",
        default=[],
        help="Optional PATTERN=TAG rules (repeatable or comma-separated, e.g. DJI_=OSMO,GX=GOPRO).",
    )
    parser.add_argument(
        "--scan-speech",
        action="store_true",
        help="Run CPU int8 faster-whisper 'small' pass to detect speech and seed draft_small cues.",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="fi",
        help=(
            "Spoken language code for --scan-speech (default: fi). 'auto' lets Whisper detect "
            "the language of each cue (for mixed speech) and records it as `lang` on the cue."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Reset editorial.json and subtitles_source.json entries instead of preserving human "
            "edits, and drop clips whose files are gone. Clip ids are kept."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Probe and preview discovered clips without writing library/*.json files.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    raw_dir = args.raw_dir.expanduser().resolve()
    if not raw_dir.is_dir():
        print(f"Error: --raw-dir does not exist or is not a directory: {raw_dir}", file=sys.stderr)
        return 1

    try:
        custom_rules = parse_camera_rules(args.camera_rules)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    video_files = discover_video_files(raw_dir)
    if not video_files:
        print(f"Error: no video files ({', '.join(sorted(VIDEO_EXTS))}) found under {raw_dir}", file=sys.stderr)
        return 1

    probed_rows: list[tuple[Path, str, dict[str, Any]]] = []
    for vf in video_files:
        rel_path = vf.relative_to(raw_dir).as_posix()
        try:
            meta = probe_video_file(vf)
        except Exception as exc:
            print(f"Warning: skipping unreadable file {rel_path}: {exc}", file=sys.stderr)
            continue
        probed_rows.append((vf, rel_path, meta))

    if not probed_rows:
        print("Error: no readable video clips found.", file=sys.stderr)
        return 1

    probed_rows.sort(key=lambda item: (item[2]["date"], item[2]["tod"], item[1].lower()))

    existing_tech: dict[str, models.TechnicalClip] = {}
    existing_ed: dict[str, models.EditorialClip] = {}
    existing_subs: dict[str, list[models.SourceSubtitleCue]] = {}
    if paths.TECHNICAL_JSON.is_file():
        existing_tech = models.load_technical()
    if paths.EDITORIAL_JSON.is_file():
        existing_ed = models.load_editorial()
    if paths.SUBTITLES_SOURCE_JSON.is_file():
        existing_subs = models.load_subtitles_source()

    existing_selects = models.load_selects()

    if (
        not existing_tech
        and (existing_ed or existing_subs or existing_selects)
        and not args.force
    ):
        print(
            f"Error: {paths.TECHNICAL_JSON} is missing or empty, so the entries in editorial.json, "
            "subtitles_source.json and selects.json cannot be matched to files. Restore it, or pass --force "
            "to start over.",
            file=sys.stderr,
        )
        return 1

    # Clip ids are permanent: days/*.json, vetting notes and subtitles refer to them.
    # A known file keeps its id and a new file takes the next free number, so ids follow
    # recording order only on the first ingest; TechnicalClip.idx always does.
    known_cids = match_existing_clips(
        [(rel_path, meta["src_dur"]) for _, rel_path, meta in probed_rows], existing_tech
    )
    used_cids = {*existing_tech, *existing_ed, *existing_subs, *existing_selects}
    next_num = max((_clip_number(cid) for cid in used_cids), default=0) + 1
    width_pad = 4 if len(probed_rows) >= 1000 else 3

    # Clips whose files were not found (unmounted disk, unreadable file) keep their entries.
    kept_missing = (
        {}
        if args.force
        else {
            cid: clip
            for cid, clip in existing_tech.items()
            if cid not in set(known_cids.values())
        }
    )
    if kept_missing:
        print(
            f"Warning: {len(kept_missing)} known clip(s) not found or unreadable under {raw_dir}; "
            "their library entries are kept (--force drops them):",
            file=sys.stderr,
        )
        for cid, clip in kept_missing.items():
            print(f"  {cid}  {clip.rel_path}", file=sys.stderr)

    unique_dates = sorted(
        {row[2]["date"] for row in probed_rows} | {c.date for c in kept_missing.values()}
    )
    date_to_day = {d: idx for idx, d in enumerate(unique_dates, start=1)}

    technical: dict[str, models.TechnicalClip] = {}
    editorial: dict[str, models.EditorialClip] = {}
    subtitles_source: dict[str, list[models.SourceSubtitleCue]] = {}

    clip_abs_paths: dict[str, tuple[Path, bool]] = {}

    for vf, rel_path, meta in probed_rows:
        cid = known_cids.get(rel_path)
        if cid is None:
            cid = f"c{next_num:0{width_pad}d}"
            next_num += 1
        cam = detect_camera(
            vf.name,
            rel_path,
            is_hlg=meta["is_hlg"],
            encoder=meta["encoder"],
            custom_rules=custom_rules,
        )
        prev_tech = existing_tech.get(cid) if not args.force else None

        technical[cid] = models.TechnicalClip(
            idx=0,
            filename=vf.name,
            rel_path=rel_path,
            date=meta["date"],
            tod=meta["tod"],
            cam=cam,
            width=meta["width"],
            height=meta["height"],
            fps=meta["fps"],
            color_transfer=meta["color_transfer"],
            is_hlg=meta["is_hlg"],
            src_dur=meta["src_dur"],
            has_speech_raw=prev_tech.has_speech_raw if prev_tech else False,
        )
        clip_abs_paths[cid] = (vf, bool(meta["has_audio"]))

    technical.update(kept_missing)
    technical = dict(
        sorted(
            technical.items(),
            key=lambda item: (item[1].date, item[1].tod, item[1].rel_path.lower()),
        )
    )
    for idx, (cid, tech) in enumerate(technical.items(), start=1):
        tech.idx = idx
        # day_num is derived from the date, so a preserved entry takes the recomputed day.
        day_num = date_to_day[tech.date]
        if not args.force and cid in existing_ed:
            editorial[cid] = replace(existing_ed[cid], day_num=day_num)
        else:
            editorial[cid] = models.EditorialClip(
                day_num=day_num,
                role="b_roll",
                rating=3,
                lens_issues=[],
                best_windows=[],
            )
        if not args.force and existing_subs.get(cid):
            subtitles_source[cid] = existing_subs[cid]

    if args.dry_run:
        print(
            f"Dry run: {len(technical)} clip(s) across {len(unique_dates)} day(s) in {raw_dir}"
        )
        for cid, tech in technical.items():
            ed = editorial[cid]
            hdr = "HLG" if tech.is_hlg else "SDR"
            print(
                f"  {cid}  day={ed.day_num:02d}  {tech.date} {tech.tod}  "
                f"{tech.cam:<5s}  {tech.width}x{tech.height}  {hdr}  "
                f"{tech.src_dur:6.1f}s  {tech.rel_path}"
            )
        return 0

    paths.ensure_dirs()

    speech_ledger: dict[str, list[models.ScannedCue]] | None = None
    if args.scan_speech:
        from faster_whisper import WhisperModel

        print(
            f"Running faster-whisper 'small' speech scan (CPU int8, language={args.language}) "
            f"across {len(technical)} clip(s)..."
        )
        whisper_model = WhisperModel("small", device="cpu", compute_type="int8")
        tmp_wav = paths.CACHE_DIR / "tmp_ingest_speech.wav"
        # The ledger records what scans produced, so that a rescan does not bring back a cue
        # that the user or an agent removed. --force starts over.
        ledger = {} if args.force else models.load_speech_scan()
        all_dropped: dict[str, list[speech_scan.Dropped]] = {}
        n_speech = 0
        for idx, (cid, tech) in enumerate(technical.items(), start=1):
            vf, has_audio = clip_abs_paths.get(cid, (None, False))
            if not has_audio:
                continue
            existing_cues = subtitles_source.get(cid, [])
            if not args.force and any(c.status in ("verified", "aligned") for c in existing_cues):
                tech.has_speech_raw = True
                n_speech += 1
                continue
            cues, dropped = _scan_clip_speech(
                whisper_model, vf, cid, tech.src_dur, args.language, tmp_wav
            )
            merged = speech_scan.merge_rescan(cid, existing_cues, ledger.get(cid), cues)
            ledger[cid] = merged.ledger
            if merged.cues:
                subtitles_source[cid] = merged.cues
            else:
                subtitles_source.pop(cid, None)
            tech.has_speech_raw = bool(merged.cues)
            n_speech += int(bool(merged.cues))
            if dropped:
                all_dropped[cid] = dropped
            notes = []
            if dropped:
                notes.append(f"{len(dropped)} dropped as likely hallucination")
            if merged.kept_removed:
                notes.append(f"{merged.kept_removed} removed earlier, not brought back")
            langs: dict[str, int] = {}
            for cue in merged.cues:
                if cue.lang:
                    langs[cue.lang] = langs.get(cue.lang, 0) + 1
            if langs:
                notes.append("languages " + ", ".join(f"{k} {v}" for k, v in sorted(langs.items())))
            print(
                f"  [{idx:3d}/{len(technical)}] {cid} ({tech.filename}): {len(merged.cues)} cue(s)"
                + (f" ({'; '.join(notes)})" if notes else ""),
                flush=True,
            )
        print(f"Speech scan complete: {n_speech}/{len(technical)} clip(s) with detected speech.")
        _report_dropped(all_dropped)
        speech_ledger = ledger

    tech_path = models.save_technical(technical)
    ed_path = models.save_editorial(editorial)
    sub_path = models.save_subtitles_source(subtitles_source)
    if speech_ledger is not None:
        models.save_speech_scan(speech_ledger)

    print(f"Ingested {len(technical)} clip(s) across {len(unique_dates)} day(s):")
    print(f"  - {tech_path}")
    print(f"  - {ed_path}")
    print(f"  - {sub_path}")
    print(f"Tip: set '\"raw_media_root\": \"{raw_dir}\"' in film.json (or export VIDEO_RAW_MEDIA_ROOT).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
