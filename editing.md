# Code-Driven Documentary Video Editing Toolbox

A reusable, script-driven editing pipeline for multi-day trip documentaries and outdoor films. Designed as a self-contained project template that you can clone or copy as a starting point for any new video edit.

---

## 1. Quick Start for a New Project

```bash
# 1. Clone or copy the template into a new project folder
git clone <repo-url> my_project
cd my_project

# (Optional) Create & activate a Python 3.12 virtualenv
python3 -m venv .venv
source .venv/bin/activate
pip install faster-whisper pillow numpy

# 2. Create your starter config from the examples
cp film.json.example film.json
cp days/00_opening.json.example days/00_opening.json
cp days/01_day1.json.example days/01_day1.json
cp days/09_outro.json.example days/09_outro.json
# Edit film.json: set project, output_slug, raw_media_root, language, whisper_prompt, thumbnail

# 3. Ingest raw footage into library/{technical,editorial,subtitles_source}.json
python scripts/ingest_footage.py --raw-dir /path/to/raw_footage --scan-speech --language fi

# 4. Generate per-day contact sheets & 1 fps vetting strips
python scripts/vet_clips.py --all-strips

# 5. Author days/*.json, validate, and review storyboards
python scripts/build.py --validate
python scripts/build.py --storyboard

# 6. Render HyperFrames titles, stabilize action-cam clips, preview, and master
python scripts/render_titles.py
python scripts/stabilize_gyroflow.py --visible
python scripts/build.py --full --preview
python scripts/audit_audio.py --mp4 out/previews/full_720p.mp4
python scripts/build.py --full --final --no-burn-subs
```

---

## 2. Tools & Environment

All tools run locally and offline on Linux:

| Tool | Role | Notes / Configuration |
|---|---|---|
| **FFmpeg 8.x** (`ffmpeg`, `ffprobe`) | Cutting, HLG→Rec.709 tonemapping, cropping, compositing, ASS burn-in, dual-stem audio mixing, EBU R128 mastering, lossless concat | System binary (`libx264`, `libvpx-vp9`, `aac`, `ass`, `arnndn`, `loudnorm`, `alimiter`) |
| **Python 3.12 venv** | Pipeline orchestration, validation, subtitle projection, thumbnail generation | Packages: `faster-whisper`, `Pillow`, `numpy` |
| **faster-whisper** (`small` / `medium`, CPU `int8`) | Fast full-footage speech scan (`small`) and word-level alignment (`medium`) | Always decode via FFmpeg to 16 kHz mono WAV → numpy `float32` (PyAV loader breaks on some action-cam metadata); works offline with `local_files_only=True` |
| **RNNoise** (`arnndn` + `sh.rnnn`) | Wind & road noise suppression on speech (`stem_a`) only | Bundled at `assets/models/sh.rnnn`; exact 480-sample latency trim applied |
| **HyperFrames + Playwright Chromium** | HTML/CSS/GSAP motion graphics (opening title, day cards, location badges, outro credits) | Auto-discovered by `paths.py` (`~/.npm/_npx/.../hyperframes` or `PATH`, `~/.cache/ms-playwright/...`); always run with `--no-browser-gpu` and `HYPERFRAMES_CHROME_SANDBOX=0` |
| **Gyroflow CLI v1.7.1+** | GPU Vulkan 3D optical stabilization for action-cam footage (DJI Osmo, GoPro, etc.) | Auto-discovered via `GYROFLOW_BIN` env var, `./tools/gyroflow/Gyroflow/gyroflow`, `../tools/gyroflow/Gyroflow/gyroflow`, or `PATH`; set `GYROFLOW_LD_PATH` if `libc++.so.1` lives in a non-standard path (e.g. `/usr/lib64/rocm/llvm/lib`) |

Optional environment overrides supported by `scripts/v2/paths.py`:
- `VIDEO_RAW_MEDIA_ROOT` — overrides `raw_media_root` from `film.json`
- `GYROFLOW_BIN` / `GYROFLOW_LD_PATH` — custom Gyroflow binary or `LD_LIBRARY_PATH`
- `VIDEO_FONT_BOLD` / `VIDEO_FONT_MED` — custom `.ttf` fonts for thumbnail generation

---

## 3. Project Architecture

Raw clip metadata is strictly separated from edit decisions so you can re-cut freely without ever losing clip vetting notes or subtitle timestamps:

```text
project/
├── editing.md                   # This handbook
├── film.json                    # Project manifest: slug, raw_media_root, delivery spec, unit list, music cues, thumbnail
├── library/                     # Clip truth (populated once, refined during vetting)
│   ├── technical.json           # Immutable ffprobe metadata (duration, fps, codec, HLG flag, camera)
│   ├── editorial.json           # Human/AI vetting: role, rating, lens_issues, best_windows, crops, visual_summary
│   └── subtitles_source.json    # Source-clip-anchored primary/English cues (survive any timeline recut)
├── days/                        # Modular edit units (cold open, opening, day1..dayN, outro)
│   ├── 00_opening.json
│   ├── 01_day1.json
│   └── 09_outro.json
├── assets/
│   ├── models/sh.rnnn           # RNNoise speech denoiser model
│   ├── music/                   # CC-BY 4.0 music files + CREDITS.md
│   └── graphics/compositions/   # HyperFrames HTML templates (opening, day_stage, landmark_badge, outro)
├── scripts/
│   ├── ingest_footage.py        # Scan raw clips -> library/*.json (+ optional Whisper speech scan)
│   ├── vet_clips.py             # Contact sheets & 1 fps tonemapped vetting strips
│   ├── align_source_subs.py     # Word-level Whisper medium alignment into subtitles_source.json
│   ├── stabilize_gyroflow.py    # GPU Vulkan Gyroflow batch stabilization into cache/gyroflow/
│   ├── render_titles.py         # Offline HyperFrames renderer + YouTube thumbnail generator
│   ├── audit_audio.py           # Whole-film audio continuity & RMS loudness jump auditor
│   ├── build.py                 # Main modular validator, storyboarder, previewer, and 1080p masterer
│   └── v2/                      # Core reusable Python package
├── review/                      # Generated markdown storyboards & subtitle review tables
├── cache/                       # Content-hashed slices, segments, audio stems, titles, gyroflow
├── out/                         # Final 1080p MP4s, SRTs, youtube_description.txt, thumbnail
└── tests/                       # Integration test suite
```

---

## 4. End-to-End Editing Workflow

### Phase 1 — Ingest & Organize Raw Footage
Scan your footage directory to create `library/technical.json`, a starter `library/editorial.json`, and `library/subtitles_source.json`. Adding `--scan-speech` runs a fast CPU `int8` `faster-whisper small` pass to flag which clips have speech:

```bash
python scripts/ingest_footage.py --raw-dir /path/to/raw_footage --scan-speech --language fi
```

Use `--dry-run` first to check camera detection and day grouping. Existing verified entries in `editorial.json` and `subtitles_source.json` are preserved unless you pass `--force`.

### Phase 2 — 1 fps Visual Vetting (Critical for Quality)
Never cut blind from filenames or Whisper transcripts alone. Generate per-day contact sheets and 1 fps HLG-tonemapped vetting strips:

```bash
python scripts/vet_clips.py --all-strips
```

Inspect the strips in `cache/vetting/strips/` and populate `library/editorial.json`:
- **`role`:** `a_roll` (spoken story spine), `b_roll` (visuals/ambience), `hybrid`, or `discard`.
- **`best_windows`:** exact `[in, out]` clean segments so every beat picks the strongest framing.
- **`lens_issues`:** timestamped `finger`, `raindrop`, `shake`, or `obstruction` ranges (`validator.py` warns whenever an edit overlaps one).
- **`crop`:** 4K crop expressions (e.g. `iw*0.78:ih*0.78:0:0`) to save great spoken clips that have a finger or strap in one corner without losing 1080p sharpness.

### Phase 3 — Source-Anchored Speech Alignment
Run `faster-whisper medium` on shortlisted speech clips to align word-level timestamps directly in source-clip seconds (`library/subtitles_source.json`):

```bash
python scripts/align_source_subs.py --all-missing
```

Because subtitles are anchored to **source clip seconds** (never global timeline timestamps), you can trim, reorder, or split clips later and `subtitle_engine.py` automatically projects every cue cleanly onto the new timeline. Review any `check: true` cues — for noisy wind-blown segments, extract the clip with FFmpeg (highpass + RNNoise) and verify tough lines by ear.

### Phase 4 — Modular Story Authoring (Days → Segments → A+B Roll)
Structure the film in `film.json` + modular unit files under `days/`:
- **A-roll beats (`type: "a_roll"`):** Spoken narrative spine on `stem_a`. Supports `cutaways` (visual B-roll laid over continuous A-roll speech with optional `ambience_db`) plus `j_cut_s` / `l_cut_s` audio overhangs.
- **B-roll beats (`type: "b_roll"`):** Standalone scenic/action shots on `stem_b`. Supports `speed` (e.g. `0.5` for 60 fps slow-mo with `1.0×` natural audio via `audio_in`) and `audio_gain_db`.
- **Transitions & Pacing:** Use `fade_in_v` / `fade_out_v` with custom `fade_out_dur_s` (e.g. `1.8s` between days, `2.5s` into end credits). Video fades do **not** fade audio unless intended.
- **Overlays:** `day_card` per day unit (`11.4s` total ≈ `10s` full hold) and `landmark_badge` per key location (`11.0s` total ≈ `10s` full hold).
- **Music Cues:** Anchored to `(segment, beat, edge)` in `film.json` rather than hardcoded timestamps, so editing earlier days never breaks music sync.

Validate and generate ASCII storyboards before rendering a single pixel:

```bash
python scripts/build.py --validate
python scripts/build.py --storyboard
```

The validator blocks:
- Video flash-frame slivers `< 1.0s` (`MIN_VIDEO_SLICE_S = 1.0`)
- Cross-segment clip reuse or overlapping source windows within Day units
- Overlapping upper-left titles or overlays crossing segment boundaries
- Unintended `a_roll` speech overlaps

### Phase 5 — Motion Graphics & GPU Optical Stabilization
Render HyperFrames titles offline (`.sig` content-hashed, so unchanged assets skip instantly):

```bash
python scripts/render_titles.py
python scripts/render_titles.py --check-only
```

Stabilize visible action-cam clips once your rough edit clip list is settled (saves huge time vs stabilizing unused raw clips):

```bash
# Preview which clips will be stabilized
python scripts/stabilize_gyroflow.py --visible --dry-run

# Batch-stabilize all visible action-cam clips (default --camera OSMO; use --camera ALL or --clips c001,c002)
python scripts/stabilize_gyroflow.py --visible --continue-on-error
```

`media.py` automatically detects `cache/gyroflow/{stem}_stabilized.mp4` and includes its mtime/size in the slice cache hash — no timeline changes required.

### Phase 6 — Iterative Modular Previews
Render fast 720p previews with a burn-in HUD (segment ID, beat ID, clip ID, source timecode) so you can log exact timestamped notes while watching:

```bash
# Single segment (seconds to render)
python scripts/build.py --segment d1_s01_intro --preview

# Single day or range
python scripts/build.py --day day3 --preview
python scripts/build.py --range day1..day3 --preview

# Full 720p preview
python scripts/build.py --full --preview
```

Other `build.py` options:
- `--segment`, `--day`, and `--range` require `--preview` or `--final`; without a scope flag the scope is `--full`.
- `--no-music` leaves music cues out of the audio master.
- `--fast-audio` skips RNNoise in the audio master for a quicker turnaround.
- `--verify-seam` renders a short 1080p fixture from the first clips in `library/technical.json` and checks the concat seam (frame count, A/V drift, loudness).

### Phase 7 — Whole-Film Audio Continuity Audit
Before final mastering, run `audit_audio.py` on the preview or final MP4 to catch subtle audio rough edges automatically:

```bash
python scripts/audit_audio.py --mp4 out/previews/full_720p.mp4
```

What to watch for:
- **Cutaway → B-roll on the same continuous clip:** Match `cutaway.ambience_db` and the following `b_roll.audio_gain_db` (e.g. both `-9.0 dB`) so ambience doesn't jump instantaneously mid-shot.
- **Loud non-music action-cam B-roll (`RMS > -17 dB`):** Un-denoised handlebar/action-cam wind or road roar can sound louder than RNNoised speech right beside it; trim `audio_gain_db` by `-4` to `-8 dB`.
- **Speech tails during music cues:** If an `a_roll` beat has a long silent tail after the last line, split it on a frame boundary into `a_roll` (speech) + `b_roll` (tail, with low `audio_gain_db` like `-24 dB` if noisy) so music rises right when speech ends without bringing wind noise up with it.

When tweaking audio gains or music levels only, use **`--audio-only`** to re-master Stage 3 audio and losslessly remux in ~2 minutes with zero video re-encoding:

```bash
python scripts/build.py --full --final --no-burn-subs --audio-only
```

### Phase 8 — Final 1080p Mastering & YouTube Delivery
Render either (or both) 1080p masters:

```bash
# Clean 1080p video (recommended for YouTube multi-language CC) + soft primary & English mov_text tracks
python scripts/build.py --full --final --no-burn-subs

# Burned-in primary-language subtitles + soft English mov_text track
python scripts/build.py --full --final
```

Outputs in `out/`:
- `{slug}_1080p_nosubs.mp4` / `{slug}_1080p.mp4` — `1920×1080`, `30000/1001` CFR H.264 High L4.1 (`bt709`, `+faststart`), stereo AAC 256 kbps, two-pass EBU R128 (`-14.0 ± 0.5 LUFS`, `TP ≤ -1.0 dBFS`).
- `{slug}_{language}.srt` (primary language from `film.json`, e.g. `_fi.srt`) and `{slug}_en.srt` — matching cue counts. The cue text field in `library/subtitles_source.json` is named `fi` whatever the language.
- `youtube_description.txt` — exact `MM:SS` chapters starting at `00:00 Intro` + CC-BY 4.0 music attributions.
- `{slug}_thumbnail_1280x720.jpg` — generated if `thumbnail` is configured in `film.json`.

**YouTube multi-language CC upload tips:**
1. Upload `{slug}_1080p_nosubs.mp4` so translated CC doesn't double-stack on burned-in subtitles.
2. Set **Video language** and save as **Unlisted/Private** first.
3. Open **YouTube Studio → Subtitles → click your video** (not the upload popup) → upload the primary `.srt` (*With timing*) on the default row, then click **Add language** to upload additional `.srt` tracks.
4. Note: YouTube cannot swap a video file in place; if you fix video/audio before publishing, upload the fixed MP4 as a new entry and delete the draft.

---

## 5. Technical Rules & Lessons Learned (Baked Into This Toolbox)

These subtle issues are already solved in `scripts/v2/`:

1. **Zero-B-frame stitchable CFR (`video_engine.py`):** Every segment encodes with `-bf 0 -fps_mode cfr -r 30000/1001 -video_track_timescale 30000 -x264-params "keyint=60:min-keyint=30:scenecut=40:stitchable=1:repeat-headers=1"`. Final assembly is a lossless `-c copy` concat with `|v - a| ≈ 0.0001s` and exact `1001`-tick PTS steps.
2. **Eliminating mid-stream audio PTS jumps (`audio_engine.py`):** Always use `asetpts=N/SR/TB` (never `PTS-STARTPTS` alone after `loudnorm`/concat) + `atrim=start_sample=0:end_sample={scope_samples}` so AAC stays sample-locked across all segment seams.
3. **Dual-stem audio separation (`audio_engine.py`):** Speech (`stem_a`) gets two-tier RNNoise (`mix=0.45` normally, `mix=0.72` during music) with exact 480-sample latency compensation; ambience (`stem_b`) gets **zero RNNoise** (prevents metallic gating on rivers/wind) and clean `-5 dB` ducking during music.
4. **Post-resample brickwall true-peak limiter (`audio_engine.py`):** FFmpeg `loudnorm` runs internally at 192 kHz, and downsampling to 48 kHz + 256k AAC coding can ring sharp transients above `-1.0 dBFS`. Running `alimiter=limit=-2.0dB:attack=2:release=50:level=disabled:latency=true` **after** `aresample=48000` keeps post-AAC true peak cleanly around `-1.2` to `-1.4 dBFS` with zero delay shift.
5. **Action-cam RockSteady/EIS clips & Gyroflow (`stabilize_gyroflow.py`):** When in-camera EIS (`eis_status: 1`) is enabled on DJI Osmo cameras, raw IMU gyro data is omitted (`raw_imu: []`). Gyroflow v1.7.1 stabilizes these cleanly via **Vulkan 3D optical flow** (`--optical-correction 100 --optical-per-frame`) into 10-bit **HEVC VAAPI** (`H.265/HEVC` — default H.264 GPU encoding fails on 10-bit inputs) at native 4K so crop headroom is preserved.
6. **Phone HLG HDR → Rec.709 SDR (`media.py`, `vet_clips.py`):** HLG phone clips (`arib-std-b67`) are automatically tonemapped via `zscale` + `tonemap=hable` to `bt709` so colors match SDR action-cam footage.
7. **Clip EOF safety:** Some phone/action-cam files have an audio stream `0.05–0.25s` longer than the video stream. Keep `out` slightly inside the **video** stream duration (`ffprobe -select_streams v:0`) to avoid 1–2 frame EOF mismatches.
8. **Content-hashed caching everywhere:** Stage 1 slices (`cache/video_*`, `cache/audio_clips`), Stage 2 segments (`cache/segments_*`), Gyroflow outputs (`cache/gyroflow`), and HyperFrames titles (`cache/titles/*.sig`) all hash their inputs. Changing one beat or title only re-renders what changed.

---

## 6. Running the Toolbox Self-Test

After cloning or modifying scripts in `scripts/`, verify all pipeline invariants in under 0.1s:

```bash
python -m unittest -v tests/test_pipeline_integration.py
```
