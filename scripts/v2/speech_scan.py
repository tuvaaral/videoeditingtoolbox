"""Pure logic of the Whisper speech scan: hallucination filter and rescan merge.

`ingest_footage.py --scan-speech` produces candidate cues; this module decides which of
them are typical Whisper hallucinations (stock phrases, loops, text in noise) and how a
rescan is merged with the cues that already exist, so that a cue the user or an agent
removed does not come back.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from .models import ScannedCue, SourceSubtitleCue

# Thresholds ---------------------------------------------------------------

NO_SPEECH_DROP = 0.85  # Whisper is almost sure that there is no speech.
NO_SPEECH_WITH_DOUBT = 0.60  # ... together with a doubtful transcript (below).
DOUBTFUL_LOGPROB = -1.0
VERY_LOW_LOGPROB = -1.7
MAX_COMPRESSION_RATIO = 2.4  # Whisper's own limit for gibberish and loops.
MAX_CHARS_PER_S = 25.0  # Fast speech is about 15; more is a loop or a hallucination.
LONG_TEXT_CHARS = 80
LONG_TEXT_NO_SPEECH = 0.50
MIN_REPEATS = 3  # The same text this many times in a row: keep the first, drop the rest.
LOOP_MIN_TOKENS = 8
LOOP_MAX_UNIQUE_RATIO = 0.25
OVERLAP_SAME_CUE = 0.5  # Share of the shorter cue that must overlap to count as the same cue.

# Phrases that Whisper invents on silence, music and noise (trained on subtitled videos).
# Compared after lower-casing and removing punctuation.
STOCK_PHRASES = (
    "thank you for watching",
    "thanks for watching",
    "thank you so much for watching",
    "thank you for listening",
    "please subscribe",
    "like and subscribe",
    "don't forget to subscribe",
    "see you in the next video",
    "see you next time",
    "subtitles by",
    "subtitles by the amara.org community",
    "amara.org",
    "transcribed by",
    "captions by",
    "kiitos kun katsoit",
    "kiitos katsomisesta",
    "kiitos kun katsoitte",
    "tekstitys",
    "tack för att ni tittade",
    "tack för att du tittade",
    "undertexter från amara.org",
    "untertitel der amara.org-community",
    "untertitel im auftrag des zdf",
    "vielen dank fürs zuschauen",
    "sous-titres réalisés par la communauté d'amara.org",
    "merci d'avoir regardé cette vidéo",
    "subtítulos realizados por la comunidad de amara.org",
    "gracias por ver el video",
    "obrigado por assistir",
    "спасибо за просмотр",
    "ご視聴ありがとうございました",
)
_STOCK_REMAINDER_WORDS = 3  # A stock phrase plus up to this many other words is still a stock cue.


@dataclass
class Candidate:
    """One scanned segment, before it becomes a cue."""

    start: float
    end: float
    text: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    compression_ratio: float | None = None
    status: str = "draft_small"
    lang: str = ""  # Detected spoken language (--language auto); empty = not detected


@dataclass
class Dropped:
    start: float
    end: float
    text: str
    reason: str


def normalise_text(text: str) -> str:
    """Lower-case, no punctuation, single spaces: for comparing texts."""
    cleaned = re.sub(r"[^\w\s'-]", " ", text.lower().replace("’", "'"), flags=re.UNICODE)
    return " ".join(cleaned.split())


def _stock_phrase(norm: str) -> str | None:
    for phrase in STOCK_PHRASES:
        p = normalise_text(phrase)
        if p and p in norm:
            rest = norm.replace(p, " ").split()
            if len(rest) <= _STOCK_REMAINDER_WORDS:
                return phrase
    return None


def _loop_text(norm: str) -> bool:
    tokens = norm.split()
    return len(tokens) >= LOOP_MIN_TOKENS and len(set(tokens)) / len(tokens) <= LOOP_MAX_UNIQUE_RATIO


def classify(c: Candidate) -> str | None:
    """Reason why `c` looks like a hallucination, or None. Verified cues are never dropped."""
    if c.status == "verified":
        return None
    norm = normalise_text(c.text)
    if not norm:
        return "empty text"
    stock = _stock_phrase(norm)
    if stock is not None:
        return f"stock phrase ({stock!r})"
    nsp, lp = c.no_speech_prob, c.avg_logprob
    if nsp is not None and nsp >= NO_SPEECH_DROP:
        return f"very low speech probability (no_speech {nsp:.2f})"
    if nsp is not None and lp is not None and nsp >= NO_SPEECH_WITH_DOUBT and lp <= DOUBTFUL_LOGPROB:
        return f"low speech probability (no_speech {nsp:.2f}, logprob {lp:.2f})"
    if lp is not None and lp <= VERY_LOW_LOGPROB:
        return f"very unsure transcript (logprob {lp:.2f})"
    if c.compression_ratio is not None and c.compression_ratio > MAX_COMPRESSION_RATIO:
        return f"repetitive text (compression ratio {c.compression_ratio:.1f})"
    if _loop_text(norm):
        return "repetitive text"
    dur = max(0.05, c.end - c.start)
    chars = len(c.text.strip())
    if chars / dur > MAX_CHARS_PER_S and chars >= 20:
        return f"too much text for its length ({chars} characters in {dur:.1f} s)"
    if chars >= LONG_TEXT_CHARS and (
        (nsp is not None and nsp >= LONG_TEXT_NO_SPEECH)
        or (lp is not None and lp <= DOUBTFUL_LOGPROB)
    ):
        return "long text in noise"
    return None


def filter_candidates(
    candidates: Sequence[Candidate],
) -> tuple[list[Candidate], list[Dropped]]:
    """Split candidates (in time order) into kept ones and dropped ones with reasons.

    Besides the per-cue rules, the same text three times in a row (`MIN_REPEATS`) keeps
    only the first. Cues with status `verified` always stay.
    """
    kept: list[Candidate] = []
    dropped: list[Dropped] = []
    run_text, run_len = "", 0
    for c in candidates:
        norm = normalise_text(c.text)
        if norm and norm == run_text:
            run_len += 1
        else:
            run_text, run_len = norm, 1
        reason = classify(c)
        if reason is None and c.status != "verified" and run_len >= MIN_REPEATS:
            reason = f"repeated text ({run_len} times in a row)"
        if reason is None:
            kept.append(c)
        else:
            dropped.append(Dropped(c.start, c.end, c.text.strip(), reason))
    return kept, dropped


def drop_hallucinated_cues(
    cues: Sequence[SourceSubtitleCue],
) -> tuple[list[SourceSubtitleCue], list[Dropped]]:
    """The text rules applied to cues in the library; `verified` cues always stay."""
    cands = [Candidate(c.src_in, c.src_out, c.fi, status=c.status) for c in cues]
    kept, dropped = filter_candidates(cands)
    kept_ids = {id(c) for c in kept}
    return [cue for cue, cand in zip(cues, cands) if id(cand) in kept_ids], dropped


# Rescan merge --------------------------------------------------------------


def _overlap_share(a_in: float, a_out: float, b_in: float, b_out: float) -> float:
    inter = min(a_out, b_out) - max(a_in, b_in)
    shorter = max(1e-6, min(a_out - a_in, b_out - b_in))
    return max(0.0, inter) / shorter


def same_cue(a_in: float, a_out: float, b_in: float, b_out: float) -> bool:
    return _overlap_share(a_in, a_out, b_in, b_out) >= OVERLAP_SAME_CUE


@dataclass
class MergeResult:
    cues: list[SourceSubtitleCue]
    ledger: list[ScannedCue]
    added: int = 0
    kept_removed: int = 0  # New scan cues that match a cue removed earlier.
    already_there: int = 0  # New scan cues that match a cue that is still in the library.


def merge_rescan(
    clip_id: str,
    existing: Sequence[SourceSubtitleCue],
    ledger: Sequence[ScannedCue] | None,
    new_cues: Sequence[SourceSubtitleCue],
) -> MergeResult:
    """Merge a rescan into a clip's cues without bringing back removed cues.

    - Existing cues are kept exactly as they are (text, status, timing), also after the
      user or the aligner has edited them.
    - `ledger` holds what earlier scans produced. A ledger cue with no existing cue at its
      place was removed by the user or an agent; a new scan cue at that place is skipped.
    - With cues but no ledger (a library from before the ledger), nothing is added, since
      a removed cue cannot be told from a new one. `--force` starts over.
    - Other new cues are added, numbered after the highest existing id of the clip.
    """
    result = MergeResult(cues=list(existing), ledger=list(ledger or []))
    legacy = ledger is None and bool(existing)
    used = {c.cue_id for c in existing}
    next_num = 1 + max(
        (int(m.group(1)) for cid in used if (m := re.search(r"_(\d+)$", cid))), default=0
    )
    for nc in new_cues:
        if any(same_cue(nc.src_in, nc.src_out, e.src_in, e.src_out) for e in existing):
            result.already_there += 1
        elif legacy or any(
            same_cue(nc.src_in, nc.src_out, l.src_in, l.src_out) for l in (ledger or [])
        ):
            result.kept_removed += 1
        else:
            cue_id = nc.cue_id
            if cue_id in used:
                cue_id = f"{clip_id}_{next_num:02d}"
                next_num += 1
            used.add(cue_id)
            nc.cue_id = cue_id
            result.cues.append(nc)
            result.added += 1
        if not any(same_cue(nc.src_in, nc.src_out, l.src_in, l.src_out) for l in result.ledger):
            result.ledger.append(ScannedCue(nc.src_in, nc.src_out, nc.fi))
    result.cues.sort(key=lambda c: (c.src_in, c.src_out))
    return result
