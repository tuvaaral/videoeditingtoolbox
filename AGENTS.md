# Video editing toolbox

A template repository for code-driven documentary edits: JSON edit decisions compiled by Python into FFmpeg renders. `editing.md` is the handbook (8-phase workflow, CLI reference, technical rules); read it before changing render behaviour. This file covers what the handbook does not.

## Commands

```bash
# All tests (no footage or film.json needed; about half a minute, tests that need ffmpeg skip without it)
python3 -m unittest -v tests/test_pipeline_integration.py

# One test
python3 -m unittest tests.test_pipeline_integration.PipelineIntegrationTests.test_subtitle_projection_and_ass_srt_cue_parity

# Pipeline (needs film.json, days/*.json and library/*.json; see editing.md)
python3 scripts/build.py --validate
python3 scripts/build.py --storyboard
python3 scripts/build.py --segment <segment_id> --preview
python3 scripts/build.py --full --final --no-burn-subs
```

- There is no lint or format configuration and no dependency manifest. Tests need `numpy` and `Pillow`; the Whisper scripts also need `faster-whisper`.
- `build.py` takes exactly one mode (`--validate`, `--storyboard`, `--verify-seam`, `--preview`, `--final`). The scopes `--segment`, `--day` and `--range A..B` require `--preview` or `--final`; the default scope is `--full`.

## Architecture

Edit decisions and clip facts are kept apart, and everything is addressed in source-clip seconds, so a recut never invalidates vetting notes or subtitle timing.

- **Inputs:** `film.json` (manifest, unit list, music cues anchored to segment/beat edges), `days/*.json` (units, each with segments, each with beats), `library/{technical,editorial,subtitles_source}.json` (clip facts), and the optional `library/selects.json` (sections the user marked). All of these are gitignored; only the `*.example` templates are tracked.
- **`scripts/v2/models.py`:** every dataclass plus its JSON loader and writer, for both the authored inputs and the compiled plan. A new JSON field needs the dataclass, `_x_from_dict` and `_x_to_dict` changed together; a round-trip test covers this.
- **`scripts/v2/validator.py`:** runs before every render and blocks it on errors (slices under 1.0 s, clip reuse, overlapping overlays or speech).
- **`scripts/v2/compiler.py`:** turns a scope into a frame-snapped `CompiledPlan` (at `film.json` `delivery.fps`): a video edit list per segment, speech track A and ambience track B with duck windows and crossfades, projected overlays, and music cues clipped to the scope. The plan is saved under `cache/plans/`.
- **Render stages** (`build.py:_run_render_mode`):
  1. `media.py` renders per-beat video and audio slices.
  2. `video_engine.py` builds one video per segment (overlays, fades, preview HUD, burned-in subtitles); `audio_engine.py` builds two stems per segment.
  3. `audio_engine.py` denoises each speech stem with DeepFilterNet3 (`denoise_stem_a`, cached as `*_a_dfn3.flac`), then masters the whole scope (dry/denoised speech blend, music, ducking, two-pass loudnorm, limiter); `video_engine.mux_scope` concatenates segment videos with stream copy and muxes audio and soft subtitles.
  The result is then verified for frame count, audio/video drift and loudness.
- **Caching:** each stage names its output by a hash of its inputs, so a change re-renders only what depends on it. A new render parameter must be added to the matching hash function (`video_slice_hash`, `audio_slice_hash`, `segment_video_hash`, `_stem_hash`), or stale cache files are reused.
- **`--audio-only`:** re-renders audio slices, stems and the master, then remuxes into the existing MP4 without re-encoding video.
- **Subtitles:** `subtitle_engine.py` projects source-anchored cues onto the compiled timeline and writes ASS (burn-in) and SRT. The primary cue field is named `fi` whatever the language; the primary SRT name and the soft-track language tag follow `film.json` `language` (`video_engine._SUBTITLE_LANGS` maps codes to MP4 tags).
- **Speech scan:** `v2/speech_scan.py` holds the pure logic of `ingest_footage.py --scan-speech`: the hallucination filter (`classify`, `filter_candidates`) and `merge_rescan`, which keeps existing cues and uses the ledger `library/speech_scan.json` (models `ScannedCue`) so that removed cues stay removed. `--language auto` sets `SourceSubtitleCue.lang` per cue.
- **Ingest dates:** probe time, then `--clock-offset` (not stored, repeat it on every ingest), then `library/date_overrides.json` (`DateOverride`, read-only for ingest). Ids never depend on the date.
- **English track:** `models.english_text` (`en`, or the primary text for English speech) feeds `ProjectedCue.en`; `write_scope_srts` leaves blank cues out and does not write an empty `_en.srt`, and `mux_scope` skips SRTs without text.
- **Review and audit tools:** `cut_context.py` (strips past the cut), `check_overlap.py` (frame fingerprints against an earlier film, cached in `cache/fingerprints/`), `split_reels.py` (scdet), and `audit_audio.py --shot-loudness`. The validator's speech-at-cuts warning is `_check_speech_at_cuts`.
- **Clip review:** `scripts/review_clips.py` is a standard-library web server on 127.0.0.1 with one page, `review_clips.html`. It encodes 720p previews to `cache/clip_previews/` (change `PREVIEW_TAG` with the encoder settings) and writes the marks to `library/selects.json`. The validator warns when an edit leaves the marked sections.
- **Style and target:** `scripts/choose_style.py` saves a choice from the tracked `styles.json` in `film.json` (`style`, `target`, and the target's `target_runtime_min`). `v2/styles.py` loads the file, prints the guide (`--show`) and compares the median shot length with the style in `--validate` and `--storyboard`. It never blocks a render. A target with `"frame": "vertical"` makes `save_choice` set `delivery` to 1080×1920, and a horizontal one sets it back.
- **Vertical 9:16:** `paths.VERTICAL` is read from `film.json` `delivery` at import and drives everything: `paths.frame_size`, the crop in `media._vertical_crop_filter` (moved by `focus_x` on beats, cutaways and editorial clips), the ASS header, `compositions/vertical/`, `cache/titles_vertical/` and `_vertical` in output names. Tests patch `paths.VERTICAL`. Landscape slice hashes do not include `focus_x`.
- **Titles:** `titles_engine.py` renders the HyperFrames compositions in `assets/graphics/compositions/` to `cache/titles/` (`cache/titles_vertical/` for 9:16), with a `.sig` file per title for skip-if-unchanged. Previews fall back to drawn text when a title is missing.

## Things that are easy to get wrong

- `scripts/v2/paths.py` computes every path and discovers tool binaries at import time. `PROJECT_DIR` is the repository root; `ROOT` is its parent directory and serves as a fallback location for footage, `tools/gyroflow` and `tools/deepfilternet`. `build.py` reassigns `paths.RAW_MEDIA_ROOT` after loading `film.json`, so read it as `paths.RAW_MEDIA_ROOT` at call time rather than importing the name.
- The delivery frame rate is read from `film.json` when `paths.py` is imported (default `30000/1001`). Derive any new frame-rate value from `paths.FPS_STR`, `FPS_VAL`, `VIDEO_TIMESCALE`, `FRAME_PTS_STEP` or `X264_PARAMS`; never hard-code one.
- Clip ids are permanent and not chronological after a re-ingest. Sort clips by `TechnicalClip.idx`, never by id.
- Tests build a synthetic project in a temporary directory and patch `paths.ROOT`, `paths.PROJECT_DIR` and `paths.RAW_MEDIA_ROOT`. Code that captures a path at import time escapes that patching.
- Scripts in `scripts/` add their own directory to `sys.path` and import `from v2 import ...`. Run them as files, not as modules.
- Output names: full-scope finals go to `out/{output_slug}_1080p[_nosubs].mp4`; previews and partial-scope finals go to `out/previews/{scope_slug}_{720p|1080p}[_nosubs].mp4`. A vertical film adds `_vertical` after the slug.
- The editorial `role` is free text to the code: only `a_roll` and `hybrid` are tested for (by `align_source_subs.py`). The documented set is `a_roll`, `b_roll`, `hybrid`, `discard`.
- The denoised speech stem is fed to FFmpeg's concat demuxer next to undenoised stems (segments without speech reuse the dry stem). It must keep the stems' exact FLAC format (`s32`, 24-bit): a file that differs is dropped silently, which shifts all later speech against the dry stem. `deep-filter` itself reads only 48 kHz 16-bit WAV. Change `DENOISE_TAG` when the denoiser or its flags change, or cached `*_dfn3.flac` files are reused.
- The FFmpeg rules in `editing.md` section 5 (zero B-frames, stitchable CFR, `asetpts=N/SR/TB`, limiter after resample, no denoising on ambience) each fix a real seam or loudness defect. Keep them when editing filter graphs.

## Decisions

- Agent guidance lives in `AGENTS.md`; `CLAUDE.md` only imports it. User-facing material goes in `README.md`, the workflow in `editing.md`.
- License is MIT (`LICENSE`). Nothing third-party is bundled. Give any bundled third-party file a note with its source, checksum and license next to it.
- Speech denoising uses DeepFilterNet3 through the `deep-filter` 0.5.6 binary (not bundled, found by `paths.DEEP_FILTER_BIN`), replacing RNNoise. It runs once at full strength per segment; the strength is a dry/denoised blend in the Stage 3 graph (`DENOISE_MIX` 0.45, `DENOISE_MIX_MUSIC` 0.72), carried over from the old RNNoise mix values and not yet tuned by ear. `align_source_subs.py` denoises the Whisper input with a 12 dB limit.
- The primary subtitle field keeps the name `fi` in JSON and dataclasses for every language, so existing libraries stay loadable. Only the SRT file name and the MP4 track tag follow `film.json` `language`. With `language: "en"` the primary SRT is `{slug}_primary.srt`, because `{slug}_en.srt` is the translation.
- User marks live in `library/selects.json`, apart from `editorial.json`, so that agent edits and `ingest_footage.py --force` cannot overwrite them. They go before `best_windows`. Agents read this file and never write it.
- The user chooses the style and target. Ask before writing an edit when `film.json` has none, then follow `choose_style.py --show`.
- The unused-clip role is `discard`.
- `lang` on a cue is written only when set, so old libraries stay byte-identical. Cues without it are in the `film.json` language.
- A rescan merges: it never replaces existing cues, and a cue found in `speech_scan.json` but missing from `subtitles_source.json` counts as removed on purpose. A library from before the ledger gets no new cues until `--force`.
- No blank English track: cues without English text are left out of `_en.srt`, an empty file is not written, and the validator warns. English speech (`lang: "en"`) supplies its own English text.
- `duck_gain_db` is an absolute music gain, not an amount of ducking (see `editing.md` section 5b).
- Re-ingest matches files by `rel_path`, then by unique name and duration when the old path is gone. It never deletes library entries without `--force`.

## Status

- Template only: no project is checked in here.
- DeepFilterNet3 replaced RNNoise (code, tests, docs; `assets/models/` removed). Checked with a four-segment master of real footage: output length exact, denoised stems sample-aligned, blend as specified. The sound has not been judged by ear, and no full-film render has been run with it.
- Projects cloned from an older template need the `deep-filter` binary installed (see `README.md`); their first audio master re-denoises every speech stem.
- The language-dependent SRT naming and track tags are covered by unit tests only. No real render has been run with a language other than `fi`.
- Re-ingest, recording-date, frame-rate and `--verify-seam` bugs are fixed (unit tests added; `--verify-seam` passes on real footage at 25 and 29.97 fps). Projects copied from an older template keep the old code.
- The style and target choice (optional Phase 3b) is covered by unit tests and was tried on a real cut. The set in `styles.json` is a first suggestion; the user has not reviewed it.
- The clip review tool (optional Phase 2b) is tested with unit tests and in headless Chromium on real H.264, MPEG-2 and ProRes clips. The user has not tried it yet. Projects copied from an older template do not have it.
- Vertical targets (`reel`, `long_reel`, `story`) are covered by unit tests, and a vertical final and a preview were rendered from real 1080p clips (size, frame count, titles, subtitles, framing and loudness checked). The safe-area margins are third-party estimates and have not been checked in an app.
- The ten planned items (speech check at cuts, `cut_context.py`, `--shot-loudness`, `check_overlap.py`, hallucination filter and rescan ledger, English-track checks, `--clock-offset` and `date_overrides.json`, `--language auto`, `split_reels.py`, handbook section 5b) are done and covered by unit tests with synthetic data and ffmpeg-generated clips. None has been run on real footage, and the real Whisper model was never used for the filter and `--language auto` (a scripted fake stood in; `multilingual` needs faster-whisper 1.1+). The thresholds (speech edge 0.15 s, overlap 0.85 and 4 frames, loudness 6 dB, `scdet` 7.0, filter limits) are first guesses.

## Next steps

- Try the new tools on a real project and adjust the thresholds listed above.
- Known loose ends, to pick up only if wanted:
  1. `build.py --verify-seam` still writes `cache/plans/seam_verify_fi.srt` whatever the language (a cache fixture, not a deliverable).
  2. `video_engine._SUBTITLE_LANGS` lists 12 languages; other two-letter codes get the MP4 tag `und`.
  3. `DENOISE_MIX` and `DENOISE_MIX_MUSIC` wait for the user's listening verdict (comparison files are kept outside the repo).
  4. Mastering in `audio_engine.py` is fixed at -14 LUFS, so another `delivery.target_lufs` only makes the final check fail. The picture is always 1920×1080 or 1080×1920; `delivery.width` and `height` only choose the shape. In 16:9, a source with another shape is stretched.
  5. There is no dependency manifest (`requirements.txt` or `pyproject.toml`); the install line is in `README.md`.
  6. `check_overlap.py` compares the source frames, not the rendered ones: stabilisation, vertical crops by `focus_x` and speed ramps are not reproduced. `audit_audio.py --shot-loudness` has no K-weighting and skips cutaway ambience. `split_reels.py` re-encodes once per shot (slow for long reels).
