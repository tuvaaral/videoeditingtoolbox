# Library Directory

This directory holds the three JSON databases that describe your raw footage.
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
   - Re-run `scripts/ingest_footage.py` whenever new clips are added.

2. `editorial.json` (human/agent-vetted)
   - Per-clip editorial annotations: `day_num`, `role` (`a_roll`, `b_roll`,
     `hybrid`, `discard`), `rating` (1–5), optional `crop`, `recommended_speed`,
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
     `check` flag, and `whisper_raw`.
   - Refine draft cues with word-level alignment via:
     ```bash
     python scripts/align_source_subs.py --unaligned-used
     ```
   - Cues marked `"status": "verified"` are never overwritten by the aligner.
