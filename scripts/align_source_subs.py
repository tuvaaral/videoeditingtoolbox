#!/usr/bin/env python3
"""Source-anchored Whisper word aligner for library/subtitles_source.json.

Aligns newly included or expanded A-roll/hybrid speech clips directly in
``library/subtitles_source.json`` while preserving all ``status == "verified"``
cues verbatim. Uses CPU ``int8`` ``faster-whisper medium`` on per-clip
DeepFilterNet-denoised 16 kHz mono WAV audio loaded into ``np.float32`` arrays,
releasing temporary files and audio buffers after each clip.
"""

from __future__ import annotations

import argparse
import difflib
import gc
import re
import subprocess
import sys
import tempfile
import wave
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from v2 import models, paths  # noqa: E402

VERIFIED_PAD_S = 0.15
MIN_CUE_GAP_S = 0.04
MIN_CUE_DUR_S = 0.25
TARGET_MIN_DUR_S = 0.80
MAX_CUE_DUR_S = 5.50
MAX_CUE_CHARS = 76
PAUSE_SPLIT_S = 0.65


def norm_tok(word: str) -> str:
    """Normalize a word token for stem matching."""
    return re.sub(r"[^\w]", "", word.lower()).replace("_", "")


def _intervals_overlap(
    a_in: float, a_out: float, b_in: float, b_out: float, pad: float = 0.0
) -> bool:
    return a_in <= b_out + pad and a_out >= b_in - pad


def _normalize_words(
    words: Iterable[Any], clip_dur: float
) -> list[tuple[str, str, float, float]]:
    """Normalize Whisper word entries into ``(tok, raw_word, ws, we)`` tuples."""
    out: list[tuple[str, str, float, float]] = []
    for item in words:
        if isinstance(item, dict):
            raw = str(item.get("word") or item.get("text") or "").strip()
            tok = norm_tok(str(item.get("tok", raw)))
            ws = float(item["start"])
            we = float(item["end"])
        elif len(item) == 4:
            tok_raw, raw_val, s_val, e_val = item
            raw = str(raw_val).strip()
            tok = norm_tok(str(tok_raw)) or norm_tok(raw)
            ws = float(s_val)
            we = float(e_val)
        elif len(item) == 3:
            raw_val, s_val, e_val = item
            raw = str(raw_val).strip()
            tok = norm_tok(raw)
            ws = float(s_val)
            we = float(e_val)
        else:
            raise ValueError(f"Unsupported word entry format: {item!r}")

        if not tok:
            continue
        ws_c = max(0.0, min(clip_dur, ws))
        we_c = max(0.0, min(clip_dur, we))
        if we_c > ws_c:
            out.append((tok, raw, ws_c, we_c))

    out.sort(key=lambda w: (w[2], w[3]))
    return out


def clip_language(cues: Sequence[models.SourceSubtitleCue], default: str) -> str:
    """Language to align a clip in: the one its tagged cues agree on, else `default`.

    `--scan-speech --language auto` tags every cue with its spoken language, so a clip
    that is entirely in another language than film.json is aligned in that language.
    """
    langs = {c.lang for c in cues if c.lang}
    return next(iter(langs)) if len(langs) == 1 else default


def _infer_clip_prefix(cues: Sequence[models.SourceSubtitleCue], clip_id: str | None) -> str:
    if clip_id:
        return clip_id
    for c in cues:
        m = re.match(r"^([a-zA-Z0-9]+?)_\d+$", c.cue_id)
        if m:
            return m.group(1)
    return "cue"


def _next_cue_id(prefix: str, used_ids: set[str], counter: list[int]) -> str:
    while True:
        candidate = f"{prefix}_{counter[0]:02d}"
        counter[0] += 1
        if candidate not in used_ids:
            used_ids.add(candidate)
            return candidate


def _dense_subcluster(
    indices: list[int], words: list[tuple[str, str, float, float]], max_gap_s: float = 4.0
) -> list[int]:
    if len(indices) <= 1:
        return indices
    clusters: list[list[int]] = [[indices[0]]]
    for idx in indices[1:]:
        prev_idx = clusters[-1][-1]
        if words[idx][2] - words[prev_idx][3] > max_gap_s:
            clusters.append([idx])
        else:
            clusters[-1].append(idx)
    return max(clusters, key=len)


def _best_replace_window(
    c_stems: list[str],
    w_stems: list[str],
    i1: int,
    i2: int,
    j1: int,
    j2: int,
    words: list[tuple[str, str, float, float]],
    target_mid: float,
) -> list[int | None]:
    """Map cue tokens [i1, i2) inside a large replace block without jumping across gaps."""
    n_c = i2 - i1
    n_w = j2 - j1
    if n_c <= 0 or n_w <= 0:
        return [None] * n_c

    if n_w <= max(n_c * 2 + 2, 4):
        return [
            j1 + min(n_w - 1, int(round(k * (n_w - 1) / max(1, n_c - 1)))) if n_c > 1 else j1
            for k in range(n_c)
        ]

    win_len = min(n_w, max(n_c, 2))
    c_slice = c_stems[i1:i2]
    best_start = j1
    best_score = (-1.0, float("-inf"))
    for start_j in range(j1, j2 - win_len + 1):
        w_slice = w_stems[start_j : start_j + win_len]
        ratio = difflib.SequenceMatcher(None, c_slice, w_slice, autojunk=False).ratio()
        win_mid = 0.5 * (words[start_j][2] + words[start_j + win_len - 1][3])
        score = (round(ratio, 4), -abs(win_mid - target_mid))
        if score > best_score:
            best_score = score
            best_start = start_j

    return [
        best_start + min(win_len - 1, int(round(k * (win_len - 1) / max(1, n_c - 1))))
        if n_c > 1
        else best_start
        for k in range(n_c)
    ]


def _bound_against_verified(
    ns: float,
    ne: float,
    word_s: float,
    word_e: float,
    verified_cues: Sequence[models.SourceSubtitleCue],
    clip_dur: float,
) -> tuple[float, float]:
    lo = 0.0
    hi = clip_dur
    for v in verified_cues:
        if v.src_out <= word_s + VERIFIED_PAD_S:
            lo = max(lo, v.src_out + MIN_CUE_GAP_S)
        if v.src_in >= word_e - VERIFIED_PAD_S:
            hi = min(hi, v.src_in - MIN_CUE_GAP_S)
    ns_b = max(lo, min(hi, ns))
    ne_b = min(hi, max(ns_b + TARGET_MIN_DUR_S, ne))
    if ne_b > hi:
        ne_b = hi
    if ne_b - ns_b < MIN_CUE_DUR_S and ns_b > lo:
        ns_b = max(lo, ne_b - TARGET_MIN_DUR_S)
    return round(ns_b, 3), round(ne_b, 3)


def _segment_unused_words(
    unused_words: list[tuple[str, str, float, float]],
    verified_cues: Sequence[models.SourceSubtitleCue],
    occupied_spans: Sequence[tuple[float, float]],
    clip_dur: float,
) -> list[tuple[float, float, str]]:
    """Group free Whisper words into subtitle-sized segments without crossing barriers."""
    if not unused_words:
        return []

    barriers = sorted(
        [(v.src_in, v.src_out) for v in verified_cues] + list(occupied_spans)
    )

    def _crosses_barrier(a_end: float, b_start: float) -> bool:
        for bs, be in barriers:
            mid = 0.5 * (bs + be)
            if a_end - VERIFIED_PAD_S <= mid <= b_start + VERIFIED_PAD_S:
                return True
            if a_end < be and b_start > bs:
                return True
        return False

    groups: list[list[tuple[str, str, float, float]]] = [[unused_words[0]]]
    for w in unused_words[1:]:
        cur = groups[-1]
        prev = cur[-1]
        gap = w[2] - prev[3]
        cur_dur = w[3] - cur[0][2]
        cur_chars = sum(len(x[1]) for x in cur) + len(cur) + len(w[1])
        prev_sentence_end = prev[1].endswith((".", "!", "?")) and (
            len(cur) >= 2 or (prev[3] - cur[0][2]) >= 1.5
        )
        if (
            gap > PAUSE_SPLIT_S
            or prev_sentence_end
            or cur_dur > MAX_CUE_DUR_S
            or cur_chars > MAX_CUE_CHARS
            or _crosses_barrier(prev[3], w[2])
        ):
            groups.append([w])
        else:
            cur.append(w)

    segments: list[tuple[float, float, str]] = []
    for grp in groups:
        text = " ".join(w[1] for w in grp).strip()
        if not text:
            continue
        raw_s = max(0.0, grp[0][2] - 0.12)
        raw_e = min(clip_dur, max(raw_s + TARGET_MIN_DUR_S, grp[-1][3] + 0.22))
        ns, ne = _bound_against_verified(
            raw_s, raw_e, grp[0][2], grp[-1][3], verified_cues, clip_dur
        )
        if ne - ns >= MIN_CUE_DUR_S:
            segments.append((ns, ne, text))
    return segments


def _resolve_overlaps(
    cues: list[models.SourceSubtitleCue], clip_dur: float
) -> list[models.SourceSubtitleCue]:
    """Sort cues and trim only non-verified cues to enforce non-overlap."""
    ordered = sorted(cues, key=lambda c: (c.src_in, c.src_out, c.status != "verified"))
    verified = [c for c in ordered if c.status == "verified"]

    cleaned: list[models.SourceSubtitleCue] = []
    for c in ordered:
        if c.status == "verified":
            cleaned.append(c)
            continue

        ns = max(0.0, min(clip_dur, c.src_in))
        ne = max(0.0, min(clip_dur, c.src_out))
        drop = False
        for v in verified:
            if _intervals_overlap(ns, ne, v.src_in, v.src_out, pad=MIN_CUE_GAP_S - 1e-6):
                if ns < v.src_in and ne <= v.src_out + MIN_CUE_GAP_S:
                    ne = min(ne, v.src_in - MIN_CUE_GAP_S)
                elif ns >= v.src_in - MIN_CUE_GAP_S and ne > v.src_out:
                    ns = max(ns, v.src_out + MIN_CUE_GAP_S)
                elif ns < v.src_in and ne > v.src_out:
                    if (v.src_in - ns) >= (ne - v.src_out):
                        ne = v.src_in - MIN_CUE_GAP_S
                    else:
                        ns = v.src_out + MIN_CUE_GAP_S
                else:
                    drop = True
                    break
        if drop or ne - ns < MIN_CUE_DUR_S:
            continue
        cleaned.append(replace(c, src_in=round(ns, 3), src_out=round(ne, 3)))

    cleaned.sort(key=lambda c: (c.src_in, c.src_out, c.status != "verified"))

    result: list[models.SourceSubtitleCue] = []
    for c in cleaned:
        if not result:
            result.append(c)
            continue
        prev = result[-1]
        if prev.src_out > c.src_in - MIN_CUE_GAP_S:
            if prev.status == "verified" and c.status != "verified":
                new_in = round(prev.src_out + MIN_CUE_GAP_S, 3)
                if c.src_out - new_in >= MIN_CUE_DUR_S:
                    result.append(replace(c, src_in=new_in))
                continue
            elif prev.status != "verified" and c.status == "verified":
                new_out = round(c.src_in - MIN_CUE_GAP_S, 3)
                if new_out - prev.src_in >= MIN_CUE_DUR_S:
                    result[-1] = replace(prev, src_out=new_out)
                else:
                    result.pop()
                result.append(c)
                continue
            elif prev.status != "verified" and c.status != "verified":
                new_out = round(c.src_in - MIN_CUE_GAP_S, 3)
                if new_out - prev.src_in >= MIN_CUE_DUR_S:
                    result[-1] = replace(prev, src_out=new_out)
                else:
                    mid = round(0.5 * (prev.src_out + c.src_in), 3)
                    cand_prev_out = round(mid - 0.5 * MIN_CUE_GAP_S, 3)
                    cand_curr_in = round(mid + 0.5 * MIN_CUE_GAP_S, 3)
                    if cand_prev_out - prev.src_in >= MIN_CUE_DUR_S:
                        result[-1] = replace(prev, src_out=cand_prev_out)
                    else:
                        result.pop()
                    if c.src_out - cand_curr_in >= MIN_CUE_DUR_S:
                        c = replace(c, src_in=cand_curr_in)
                    else:
                        continue
        result.append(c)
    return result


def align_cues_to_words(
    cues: Sequence[models.SourceSubtitleCue],
    words: Sequence[Any],
    clip_dur: float,
    clip_id: str | None = None,
) -> list[models.SourceSubtitleCue]:
    """Align non-verified source cues to Whisper word timestamps and add uncovered speech."""
    norm_words = _normalize_words(words, clip_dur)
    verified_cues = [replace(c) for c in cues if c.status == "verified"]

    editable_cues: list[models.SourceSubtitleCue] = []
    raw_draft_cues: list[models.SourceSubtitleCue] = []
    for c in cues:
        if c.status == "verified":
            continue
        is_unedited_raw_draft = (
            c.status == "draft_small"
            and c.whisper_raw.strip() != ""
            and c.fi.strip() == c.whisper_raw.strip()
            and c.en.strip() == ""
        )
        if is_unedited_raw_draft:
            raw_draft_cues.append(c)
        else:
            editable_cues.append(c)

    free_words: list[tuple[str, str, float, float]] = []
    for w in norm_words:
        mid = 0.5 * (w[2] + w[3])
        if any(v.src_in - VERIFIED_PAD_S <= mid <= v.src_out + VERIFIED_PAD_S for v in verified_cues):
            continue
        free_words.append(w)

    if not free_words:
        kept = verified_cues + [replace(c) for c in editable_cues]
        return sorted(kept, key=lambda c: (c.src_in, c.src_out))

    used_word_idxs: set[int] = set()
    aligned_editable: list[models.SourceSubtitleCue] = []

    if editable_cues:
        editable_sorted = sorted(editable_cues, key=lambda c: (c.src_in, c.src_out))
        cue_tok_spans: list[tuple[int, int, int]] = []
        flat_cue_toks: list[str] = []
        for ci, c in enumerate(editable_sorted):
            toks = [norm_tok(w) for w in c.fi.split() if norm_tok(w)]
            if not toks:
                toks = ["x"]
            s_pos = len(flat_cue_toks)
            flat_cue_toks.extend(toks)
            cue_tok_spans.append((ci, s_pos, len(flat_cue_toks)))

        c_stems = [t[:4] for t in flat_cue_toks]
        w_stems = [w[0][:4] for w in free_words]
        sm = difflib.SequenceMatcher(None, c_stems, w_stems, autojunk=False)

        cue_to_w: list[int | None] = [None] * len(flat_cue_toks)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1):
                    cue_to_w[i1 + k] = j1 + k
            elif tag == "replace":
                ref_cue = editable_sorted[0]
                for ci, s_pos, e_pos in cue_tok_spans:
                    if s_pos <= i1 < e_pos:
                        ref_cue = editable_sorted[ci]
                        break
                t_mid = 0.5 * (ref_cue.src_in + ref_cue.src_out)
                mapped = _best_replace_window(
                    c_stems, w_stems, i1, i2, j1, j2, free_words, t_mid
                )
                for k, j_val in enumerate(mapped):
                    cue_to_w[i1 + k] = j_val

        for ci, s_pos, e_pos in cue_tok_spans:
            c = editable_sorted[ci]
            matched_js = sorted(
                {cue_to_w[p] for p in range(s_pos, e_pos) if cue_to_w[p] is not None}
            )
            if not matched_js:
                matched_js = [
                    idx
                    for idx, w in enumerate(free_words)
                    if idx not in used_word_idxs
                    and _intervals_overlap(w[2], w[3], c.src_in, c.src_out, pad=0.4)
                ]
            if matched_js:
                cluster = _dense_subcluster(matched_js, free_words)
                j_lo, j_hi = cluster[0], cluster[-1]
                for j in range(j_lo, j_hi + 1):
                    used_word_idxs.add(j)
                raw_s = max(0.0, free_words[j_lo][2] - 0.12)
                raw_e = min(clip_dur, max(raw_s + TARGET_MIN_DUR_S, free_words[j_hi][3] + 0.22))
                ns, ne = _bound_against_verified(
                    raw_s,
                    raw_e,
                    free_words[j_lo][2],
                    free_words[j_hi][3],
                    verified_cues,
                    clip_dur,
                )
                for idx, w in enumerate(free_words):
                    mid = 0.5 * (w[2] + w[3])
                    if ns - VERIFIED_PAD_S <= mid <= ne + VERIFIED_PAD_S:
                        used_word_idxs.add(idx)
                raw_text = " ".join(free_words[j][1] for j in range(j_lo, j_hi + 1)).strip()
                aligned_editable.append(
                    replace(
                        c,
                        src_in=ns,
                        src_out=ne,
                        status="aligned",
                        check=True,
                        whisper_raw=raw_text,
                    )
                )
            else:
                aligned_editable.append(
                    replace(
                        c,
                        src_in=round(max(0.0, min(clip_dur, c.src_in)), 3),
                        src_out=round(max(0.0, min(clip_dur, c.src_out)), 3),
                        status="aligned",
                        check=True,
                    )
                )

    preserved_raw_drafts: list[models.SourceSubtitleCue] = []
    for c in raw_draft_cues:
        if c.src_out - c.src_in > 7.0:
            continue
        overlap_idxs = [
            idx
            for idx, w in enumerate(free_words)
            if idx not in used_word_idxs
            and _intervals_overlap(w[2], w[3], c.src_in, c.src_out, pad=0.5)
        ]
        if not overlap_idxs:
            continue
        c_toks = [norm_tok(t) for t in c.fi.split() if norm_tok(t)]
        w_toks = [free_words[idx][0] for idx in overlap_idxs]
        if c_toks and c_toks == w_toks:
            j_lo, j_hi = overlap_idxs[0], overlap_idxs[-1]
            for j in overlap_idxs:
                used_word_idxs.add(j)
            raw_s = max(0.0, free_words[j_lo][2] - 0.12)
            raw_e = min(clip_dur, max(raw_s + TARGET_MIN_DUR_S, free_words[j_hi][3] + 0.22))
            ns, ne = _bound_against_verified(
                raw_s,
                raw_e,
                free_words[j_lo][2],
                free_words[j_hi][3],
                verified_cues,
                clip_dur,
            )
            raw_text = " ".join(free_words[j][1] for j in overlap_idxs).strip()
            preserved_raw_drafts.append(
                replace(
                    c,
                    src_in=ns,
                    src_out=ne,
                    status="aligned",
                    check=True,
                    whisper_raw=raw_text,
                )
            )

    unused_words = [
        w for idx, w in enumerate(free_words) if idx not in used_word_idxs
    ]
    occupied_spans = [(c.src_in, c.src_out) for c in aligned_editable + preserved_raw_drafts]
    new_segments = _segment_unused_words(
        unused_words, verified_cues, occupied_spans, clip_dur
    )

    used_ids = {c.cue_id for c in verified_cues + aligned_editable + preserved_raw_drafts}
    prefix = _infer_clip_prefix(cues, clip_id)
    counter = [1]
    new_cues: list[models.SourceSubtitleCue] = []
    for ns, ne, text in new_segments:
        cid = _next_cue_id(prefix, used_ids, counter)
        new_cues.append(
            models.SourceSubtitleCue(
                cue_id=cid,
                src_in=ns,
                src_out=ne,
                fi=text,
                en="",
                status="aligned",
                check=True,
                whisper_raw=text,
            )
        )

    combined = verified_cues + aligned_editable + preserved_raw_drafts + new_cues
    return _resolve_overlaps(combined, clip_dur)


def _escape_md_cell(text: str) -> str:
    return " ".join(text.splitlines()).replace("|", "\\|").strip()


def write_subtitles_review(
    sub_library: dict[str, list[models.SourceSubtitleCue]],
    out_path: Path | None = None,
) -> Path:
    """Write ``review/subtitles_review.md`` with flagged cues first and all cues second."""
    target = out_path if out_path is not None else (paths.REVIEW_DIR / "subtitles_review.md")
    target.parent.mkdir(parents=True, exist_ok=True)

    all_rows: list[tuple[str, models.SourceSubtitleCue]] = []
    for cid in sorted(sub_library):
        for cue in sorted(sub_library[cid], key=lambda c: (c.src_in, c.src_out, c.cue_id)):
            all_rows.append((cid, cue))

    flagged_rows = [(cid, cue) for cid, cue in all_rows if cue.check]
    n_verified = sum(1 for _, c in all_rows if c.status == "verified")
    n_aligned = sum(1 for _, c in all_rows if c.status == "aligned")
    n_draft = sum(1 for _, c in all_rows if c.status == "draft_small")

    lines: list[str] = [
        "# Source Subtitles Review",
        "",
        f"- Clips with cues: {sum(1 for cs in sub_library.values() if cs)}",
        f"- Total cues: {len(all_rows)} "
        f"(verified={n_verified}, aligned={n_aligned}, draft_small={n_draft})",
        f"- Flagged (`check: true`): {len(flagged_rows)}",
        "",
        "## Flagged Cues (`check: true`)",
        "",
    ]

    if flagged_rows:
        lines.extend(
            [
                "| Cue ID | Clip | In | Out | Dur | Status | Primary | EN | Whisper Raw |",
                "| --- | --- | ---: | ---: | ---: | --- | --- | --- | --- |",
            ]
        )
        for cid, c in flagged_rows:
            dur = max(0.0, c.src_out - c.src_in)
            lines.append(
                f"| {c.cue_id} | {cid} | {c.src_in:.2f} | {c.src_out:.2f} | {dur:.2f}s | "
                f"{c.status} | {_escape_md_cell(c.fi)} | {_escape_md_cell(c.en)} | "
                f"{_escape_md_cell(c.whisper_raw)} |"
            )
    else:
        lines.append("_No flagged cues._")

    lines.extend(["", "## All Source Cues", ""])
    if all_rows:
        lines.extend(
            [
                "| Cue ID | Clip | In | Out | Dur | Status | Check | Primary | EN |",
                "| --- | --- | ---: | ---: | ---: | --- | --- | --- | --- |",
            ]
        )
        for cid, c in all_rows:
            dur = max(0.0, c.src_out - c.src_in)
            chk = "true" if c.check else "false"
            lines.append(
                f"| {c.cue_id} | {cid} | {c.src_in:.2f} | {c.src_out:.2f} | {dur:.2f}s | "
                f"{c.status} | {chk} | {_escape_md_cell(c.fi)} | {_escape_md_cell(c.en)} |"
            )
    else:
        lines.append("_No source cues._")

    lines.append("")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


# Noise reduction limit for the Whisper input. A limited pass keeps more of the quiet
# speech than a full one, which Whisper transcribes worse on windy clips.
ALIGN_DENOISE_LIMIT_DB = 12


def _extract_denoised_pcm16(
    src_video: Path,
    tmp_wav: Path,
) -> np.ndarray:
    """Extract 16 kHz mono DeepFilterNet-cleaned PCM WAV and load into float32 numpy."""
    if not src_video.is_file():
        raise FileNotFoundError(f"Missing raw source video: {src_video}")
    df_bin = Path(paths.DEEP_FILTER_BIN)
    if not df_bin.is_file():
        raise FileNotFoundError(
            f"Missing DeepFilterNet binary: {df_bin}. Install it (see README.md) "
            "or set DEEP_FILTER_BIN."
        )

    tmp_wav.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".tmp_align_", dir=tmp_wav.parent) as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        raw_wav = tmp_dir / "raw.wav"
        # deep-filter reads only 48 kHz 16-bit WAV.
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(src_video), "-vn",
                "-af", "aresample=48000",
                "-ac", "1", "-c:a", "pcm_s16le", str(raw_wav),
            ],
            check=True,
        )
        subprocess.run(
            [
                str(df_bin),
                "--compensate-delay",
                "--atten-lim-db",
                str(ALIGN_DENOISE_LIMIT_DB),
                "-o",
                str(tmp_dir / "out"),
                str(raw_wav),
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(tmp_dir / "out" / raw_wav.name),
                "-af", "highpass=f=90,aresample=16000",
                "-ac", "1", "-c:a", "pcm_s16le", str(tmp_wav),
            ],
            check=True,
        )
    with wave.open(str(tmp_wav), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _transcribe_clip_words(
    model: Any,
    audio: np.ndarray,
    clip_dur: float,
    existing_cues: Sequence[models.SourceSubtitleCue],
    *,
    language: str = "fi",
    base_prompt: str = "",
) -> list[tuple[str, str, float, float]]:
    """Run faster-whisper medium with word_timestamps=True and vad_filter=True."""
    human_snippets = [
        c.fi.strip()
        for c in existing_cues
        if c.fi.strip()
        and (c.status == "verified" or c.fi.strip() != c.whisper_raw.strip())
    ]
    prompt_parts: list[str] = []
    if base_prompt.strip():
        prompt_parts.append(base_prompt.strip())
    if human_snippets:
        prompt_parts.append(" ".join(human_snippets))
    prompt = " ".join(prompt_parts) if prompt_parts else None

    segs, _ = model.transcribe(
        audio,
        language=language,
        beam_size=5,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 300, "speech_pad_ms": 150},
        initial_prompt=prompt,
        condition_on_previous_text=False,
        no_speech_threshold=0.75,
    )

    words: list[tuple[str, str, float, float]] = []
    for seg in segs:
        if getattr(seg, "no_speech_prob", 0.0) > 0.85:
            continue
        for w in seg.words or []:
            raw = str(w.word).strip()
            tok = norm_tok(raw)
            if not tok:
                continue
            ws = max(0.0, float(w.start))
            we = min(clip_dur, float(w.end))
            if we > ws:
                words.append((tok, raw, ws, we))
    return words


def select_target_clips(
    technical: dict[str, models.TechnicalClip],
    editorial: dict[str, models.EditorialClip],
    sub_library: dict[str, list[models.SourceSubtitleCue]],
    *,
    clips_arg: str | None = None,
    unaligned_editorial: bool = False,
    unaligned_used: bool = False,
    min_rating: int = 3,
    days_dir: Path | None = None,
) -> list[str]:
    """Resolve sorted target clip IDs from CLI selection flags."""
    if clips_arg is not None:
        selected: list[str] = []
        seen: set[str] = set()
        for raw in clips_arg.split(","):
            cid = raw.strip()
            if not cid:
                continue
            if cid not in technical:
                raise KeyError(f"Unknown clip ID in --clips: {cid!r}")
            if cid not in seen:
                seen.add(cid)
                selected.append(cid)
        return selected

    if unaligned_editorial:
        out: list[str] = []
        for cid in sorted(editorial):
            ed = editorial[cid]
            tech = technical.get(cid)
            if tech is None:
                continue
            if ed.role not in {"a_roll", "hybrid"}:
                continue
            if ed.rating < min_rating:
                continue
            if not tech.has_speech_raw:
                continue
            cues = sub_library.get(cid, [])
            if not cues or any(c.status == "draft_small" for c in cues):
                out.append(cid)
        return out

    if unaligned_used:
        target_days = days_dir if days_dir is not None else paths.DAYS_DIR
        unit_files = sorted(target_days.glob("*.json")) if target_days.is_dir() else []
        needed: set[str] = set()
        for uf in unit_files:
            unit = models.load_unit(uf)
            for seg in unit.segments:
                for beat in seg.beats:
                    if beat.type != "a_roll" or not beat.clip or beat.suppress_subtitles:
                        continue
                    cid = beat.clip
                    cues = sub_library.get(cid, [])
                    if beat.subtitle_ids is not None:
                        whitelist = set(beat.subtitle_ids)
                        active = [c for c in cues if c.cue_id in whitelist]
                    else:
                        active = cues

                    if any(c.status == "draft_small" for c in active):
                        needed.add(cid)
                        continue

                    tech = technical.get(cid)
                    if tech is not None and tech.has_speech_raw:
                        audio_in_base = (
                            beat.audio_in
                            if beat.audio_in is not None
                            else (beat.in_s or 0.0)
                        )
                        beat_dur = (
                            ((beat.out_s or 0.0) - (beat.in_s or 0.0))
                            / (beat.speed or 1.0)
                        )
                        a_in = max(0.0, audio_in_base - beat.j_cut_s)
                        a_out = min(tech.src_dur, audio_in_base + beat_dur + beat.l_cut_s)
                        has_ready = any(
                            c.status in ("verified", "aligned")
                            and _intervals_overlap(c.src_in, c.src_out, a_in, a_out)
                            for c in active
                        )
                        if not has_ready:
                            needed.add(cid)
        return sorted(needed)

    return []


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Align source-anchored subtitles via CPU int8 faster-whisper medium."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--clips",
        type=str,
        default=None,
        help="Comma-separated clip IDs to align (e.g. c006,c041).",
    )
    mode.add_argument(
        "--unaligned-editorial",
        action="store_true",
        help="Align clips in editorial.json with role in {a_roll, hybrid}, rating >= min-rating, and has_speech_raw=true that have draft_small or missing cues.",
    )
    mode.add_argument(
        "--unaligned-used",
        action="store_true",
        help="Align active a_roll clips referenced in days/*.json with draft_small or unaligned speech windows.",
    )
    parser.add_argument(
        "--min-rating",
        type=int,
        default=3,
        help="Minimum editorial rating for --unaligned-editorial (default: 3).",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Whisper language code (default: film.json 'language' or 'fi').",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Domain vocabulary initial prompt (default: film.json 'whisper_prompt').",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print target clip list without loading Whisper or modifying files.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    film: models.FilmManifest | None = None
    if paths.FILM_JSON.is_file():
        film = models.load_film()
        paths.RAW_MEDIA_ROOT = paths.resolve_raw_media_root(film.raw_media_root)

    language = args.language or (film.language if film is not None else "fi")
    base_prompt = (
        args.prompt
        if args.prompt is not None
        else (film.whisper_prompt if film is not None else "")
    )

    technical, editorial, sub_library = models.load_library()
    target_clips = select_target_clips(
        technical,
        editorial,
        sub_library,
        clips_arg=args.clips,
        unaligned_editorial=args.unaligned_editorial,
        unaligned_used=args.unaligned_used,
        min_rating=args.min_rating,
    )

    if args.dry_run:
        print(
            f"Target clips ({len(target_clips)}, language={language}): "
            f"{', '.join(target_clips) if target_clips else '(none)'}"
        )
        for cid in target_clips:
            tech = technical[cid]
            ed = editorial.get(cid)
            cues = sub_library.get(cid, [])
            n_ver = sum(1 for c in cues if c.status == "verified")
            n_draft = sum(1 for c in cues if c.status == "draft_small")
            n_aligned = sum(1 for c in cues if c.status == "aligned")
            role = ed.role if ed else "?"
            rating = ed.rating if ed else "?"
            print(
                f"  {cid}: role={role} rating={rating} dur={tech.src_dur:.2f}s "
                f"cues(verified={n_ver}, aligned={n_aligned}, draft_small={n_draft})"
            )
        return 0

    if not target_clips:
        print("Target clips (0): none")
        review_path = write_subtitles_review(sub_library)
        print(f"Updated review table: {review_path}")
        return 0

    paths.ensure_dirs()
    from faster_whisper import WhisperModel

    print(
        f"Loading faster-whisper 'medium' (device=cpu, compute_type=int8, language={language}) "
        f"for {len(target_clips)} clip(s)..."
    )
    model = WhisperModel(
        "medium",
        device="cpu",
        compute_type="int8",
        local_files_only=True,
    )

    tmp_wav = paths.CACHE_DIR / "tmp_align_source.wav"
    for idx, cid in enumerate(target_clips, start=1):
        tech = technical[cid]
        src_video = paths.resolve_media_path(tech.rel_path)
        existing = sub_library.get(cid, [])
        audio: np.ndarray | None = None
        words: list[tuple[str, str, float, float]] = []
        try:
            audio = _extract_denoised_pcm16(src_video, tmp_wav)
            words = _transcribe_clip_words(
                model,
                audio,
                tech.src_dur,
                existing,
                language=clip_language(existing, language),
                base_prompt=base_prompt,
            )
        finally:
            if tmp_wav.exists():
                tmp_wav.unlink()
            if audio is not None:
                del audio
                audio = None
            gc.collect()

        aligned = align_cues_to_words(existing, words, tech.src_dur, clip_id=cid)
        if aligned:
            sub_library[cid] = aligned
        else:
            sub_library.pop(cid, None)

        n_ver = sum(1 for c in aligned if c.status == "verified")
        n_al = sum(1 for c in aligned if c.status == "aligned")
        print(
            f"  [{idx:2d}/{len(target_clips)}] {cid}: {len(words):3d} words -> "
            f"{len(aligned):2d} cues (verified={n_ver}, aligned={n_al})"
        )

    ordered_lib = {cid: sub_library[cid] for cid in sorted(sub_library)}
    saved_path = models.save_subtitles_source(ordered_lib)
    review_path = write_subtitles_review(ordered_lib)
    print(f"Saved {saved_path}")
    print(f"Updated {review_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
