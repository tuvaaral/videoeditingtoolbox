# Video editing toolbox

A template repository for code-driven documentary edits: JSON edit decisions compiled by Python into FFmpeg renders. `editing.md` is the handbook (8-phase workflow, CLI reference, technical rules); read it before changing render behaviour. This file covers what the handbook does not.

## Commands

```bash
# All tests (pure logic: no ffmpeg, footage or film.json needed; runs in well under a second)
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

- **Inputs:** `film.json` (manifest, unit list, music cues anchored to segment/beat edges), `days/*.json` (units, each with segments, each with beats), `library/{technical,editorial,subtitles_source}.json` (clip facts). All of these are gitignored; only the `*.example` templates are tracked.
- **`scripts/v2/models.py`:** every dataclass plus its JSON loader and writer, for both the authored inputs and the compiled plan. A new JSON field needs the dataclass, `_x_from_dict` and `_x_to_dict` changed together; a round-trip test covers this.
- **`scripts/v2/validator.py`:** runs before every render and blocks it on errors (slices under 1.0 s, clip reuse, overlapping overlays or speech).
- **`scripts/v2/compiler.py`:** turns a scope into a frame-snapped `CompiledPlan` (30000/1001 fps): a video edit list per segment, speech track A and ambience track B with duck windows and crossfades, projected overlays, and music cues clipped to the scope. The plan is saved under `cache/plans/`.
- **Render stages** (`build.py:_run_render_mode`):
  1. `media.py` renders per-beat video and audio slices.
  2. `video_engine.py` builds one video per segment (overlays, fades, preview HUD, burned-in subtitles); `audio_engine.py` builds two stems per segment.
  3. `audio_engine.py` masters the whole scope (music, ducking, two-pass loudnorm, limiter); `video_engine.mux_scope` concatenates segment videos with stream copy and muxes audio and soft subtitles.
  The result is then verified for frame count, audio/video drift and loudness.
- **Caching:** each stage names its output by a hash of its inputs, so a change re-renders only what depends on it. A new render parameter must be added to the matching hash function (`video_slice_hash`, `audio_slice_hash`, `segment_video_hash`, `_stem_hash`), or stale cache files are reused.
- **`--audio-only`:** re-renders audio slices, stems and the master, then remuxes into the existing MP4 without re-encoding video.
- **Subtitles:** `subtitle_engine.py` projects source-anchored cues onto the compiled timeline and writes ASS (burn-in) and SRT. The primary cue field is named `fi` whatever the language; the primary SRT name and the soft-track language tag follow `film.json` `language` (`video_engine._SUBTITLE_LANGS` maps codes to MP4 tags).
- **Titles:** `titles_engine.py` renders the HyperFrames compositions in `assets/graphics/compositions/` to `cache/titles/`, with a `.sig` file per title for skip-if-unchanged. Previews fall back to drawn text when a title is missing.

## Things that are easy to get wrong

- `scripts/v2/paths.py` computes every path and discovers tool binaries at import time. `PROJECT_DIR` is the repository root; `ROOT` is its parent directory and serves as a fallback location for footage and `tools/gyroflow`. `build.py` reassigns `paths.RAW_MEDIA_ROOT` after loading `film.json`, so read it as `paths.RAW_MEDIA_ROOT` at call time rather than importing the name.
- Tests build a synthetic project in a temporary directory and patch `paths.ROOT`, `paths.PROJECT_DIR` and `paths.RAW_MEDIA_ROOT`. Code that captures a path at import time escapes that patching.
- Scripts in `scripts/` add their own directory to `sys.path` and import `from v2 import ...`. Run them as files, not as modules.
- Output names: full-scope finals go to `out/{output_slug}_1080p[_nosubs].mp4`; previews and partial-scope finals go to `out/previews/{scope_slug}_{720p|1080p}[_nosubs].mp4`.
- The editorial `role` is free text to the code: only `a_roll` and `hybrid` are tested for (by `align_source_subs.py`). The documented set is `a_roll`, `b_roll`, `hybrid`, `discard`.
- The FFmpeg rules in `editing.md` section 5 (zero B-frames, stitchable CFR, `asetpts=N/SR/TB`, limiter after resample, no RNNoise on ambience) each fix a real seam or loudness defect. Keep them when editing filter graphs.

## Decisions

- Agent guidance lives in `AGENTS.md`; `CLAUDE.md` only imports it. User-facing material goes in `README.md`, the workflow in `editing.md`.
- License is MIT (`LICENSE`). It does not cover the third-party model `assets/models/sh.rnnn`; its source, checksum and copyright status are in `assets/models/README.md`. Give any new bundled third-party file the same kind of note.
- The primary subtitle field keeps the name `fi` in JSON and dataclasses for every language, so existing libraries stay loadable. Only the SRT file name and the MP4 track tag follow `film.json` `language`. With `language: "en"` the primary SRT is `{slug}_primary.srt`, because `{slug}_en.srt` is the translation.
- The unused-clip role is `discard`.

## Status

- Template only: no project is checked in here. Nothing in progress; `main` is pushed to `origin`.
- The language-dependent SRT naming and track tags are covered by unit tests only. No real render has been run with a language other than `fi`.

## Next steps

- None planned. Known loose ends, to pick up only if wanted:
  1. `build.py --verify-seam` still writes `cache/plans/seam_verify_fi.srt` whatever the language (a cache fixture, not a deliverable).
  2. `video_engine._SUBTITLE_LANGS` lists 12 languages; other two-letter codes get the MP4 tag `und`.
  3. There is no dependency manifest (`requirements.txt` or `pyproject.toml`); the install line is in `README.md`.
