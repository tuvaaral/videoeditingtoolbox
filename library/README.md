# Library Directory

This directory holds the JSON databases that describe your raw footage.
Generate starter files automatically with:

```bash
python scripts/ingest_footage.py --raw-dir /path/to/your/footage --scan-speech --language fi
```

## Files

1. `technical.json` (machine-generated)
   - Immutable technical metadata probed via `ffprobe`: clip UID (`c001`, ...),
     `filename`, `rel_path`, recording `date`/`tod`, detected `cam` tag
     (`OSMO`, `GOPRO`, `DRONE`, `PHONE`, `CAM`), `width`, `height`, `fps`,
     `color_transfer`, `is_hlg`, `src_dur`, and `has_speech_raw`.
   - Re-run `scripts/ingest_footage.py` whenever new clips are added. Clip UIDs are
     permanent: known files keep theirs and new files get the next free numbers.
     `idx` holds the recording order.

2. `editorial.json` (human/agent-vetted)
   - Per-clip editorial annotations: `day_num`, `role` (`a_roll`, `b_roll`,
     `hybrid`, `discard`), `rating` (1–5), optional `crop`, `focus_x`, `recommended_speed`,
     `landmark_hint`, `lens_issues` (`[{in, out, kind}]`), `best_windows`
     (`[{in, out, kind, note}]`), and `visual_summary`.
   - Visual vetting contact sheets and 1 fps strips are generated via:
     ```bash
     python scripts/vet_clips.py --all-days
     python scripts/vet_clips.py --clips c001,c002
     ```

3. `subtitles_source.json` (source-anchored captions)
   - Per-clip spoken subtitle cues anchored to raw source clip timestamps
     (`src_in`, `src_out`), with primary-language text (`fi`), English
     translation (`en`), `status` (`draft_small`, `aligned`, `verified`),
     `check` flag, and `whisper_raw`. The optional `lang` holds the spoken language of
     the cue (`"en"`, set by `ingest_footage.py --scan-speech --language auto`, or by
     hand); without it a cue is in the `film.json` language. A cue spoken in English
     uses its primary text as the English subtitle when `en` is empty.
   - Refine draft cues with word-level alignment via:
     ```bash
     python scripts/align_source_subs.py --unaligned-used
     ```
   - Cues marked `"status": "verified"` are never overwritten by the aligner.
   - A speech scan drops typical Whisper hallucinations before writing cues, and a
     rescan keeps the cues you edited or removed (see `speech_scan.json` below).

4. `selects.json` (optional, marked by the user)
   - The sections of each clip that the user wants in the edit: `[{in, out, note}]`
     in source-clip seconds. An empty list means that there is nothing to use in the
     clip; a clip without an entry has not been reviewed.
   - Written by `python scripts/review_clips.py` only. Ingest never changes it, and
     `build.py --validate` warns when an edit goes outside the marks.

5. `speech_scan.json` (machine-generated ledger)
   - `{"schema_version": 1, "clips": {"c001": [{"src_in", "src_out", "text"}]}}`: every
     cue that a speech scan produced, per clip. A cue that is in the ledger but no longer
     in `subtitles_source.json` was removed on purpose, and a rescan does not bring it
     back. Written by `ingest_footage.py --scan-speech`; `--force` starts it over.
     Do not edit it by hand.

6. `date_overrides.json` (optional, written by the user or an agent)
   - Recording times for clips whose time is unknown or wrong (ingest warns about clips
     that only have a file modification time):
     ```json
     {"schema_version": 1, "clips": {"<rel_path>": {"date": "YYYYMMDD", "tod": "HHMMSS", "how": "user"}}}
     ```
   - `rel_path` is the clip's path in `technical.json`, matched without regard to case.
     `tod` is optional (the clip's own time of day is kept). An entry is applied after
     `--clock-offset`. Ingest only reads this file, so entries survive every re-ingest,
     and clip ids never change.
