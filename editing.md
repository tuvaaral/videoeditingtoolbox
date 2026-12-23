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

#    (Optional) Watch the clips in a browser and mark the sections you want in the edit
python scripts/review_clips.py

#    (Optional) Choose the editing style and the target of the film
python scripts/choose_style.py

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
| **FFmpeg 8.x** (`ffmpeg`, `ffprobe`) | Cutting, HLG→Rec.709 tonemapping, cropping, compositing, ASS burn-in, dual-stem audio mixing, EBU R128 mastering, lossless concat | System binary (`libx264`, `libvpx-vp9`, `aac`, `ass`, `loudnorm`, `alimiter`) |
| **Python 3.12 venv** | Pipeline orchestration, validation, subtitle projection, thumbnail generation | Packages: `faster-whisper`, `Pillow`, `numpy` |
| **faster-whisper** (`small` / `medium`, CPU `int8`) | Fast full-footage speech scan (`small`) and word-level alignment (`medium`) | Always decode via FFmpeg to 16 kHz mono WAV → numpy `float32` (PyAV loader breaks on some action-cam metadata); works offline with `local_files_only=True` |
| **DeepFilterNet3** (`deep-filter` 0.5.6 CLI) | Wind & road noise suppression on speech (`stem_a`) only, and on the Whisper alignment input | Not bundled: auto-discovered via `DEEP_FILTER_BIN` env var, `./tools/deepfilternet/deep-filter`, `../tools/deepfilternet/deep-filter`, or `PATH`; runs on CPU, reads 48 kHz 16-bit WAV only |
| **HyperFrames + Playwright Chromium** | HTML/CSS/GSAP motion graphics (opening title, day cards, location badges, outro credits) | Auto-discovered by `paths.py` (`~/.npm/_npx/.../hyperframes` or `PATH`, `~/.cache/ms-playwright/...`); always run with `--no-browser-gpu` and `HYPERFRAMES_CHROME_SANDBOX=0` |
| **Gyroflow CLI v1.7.1+** | GPU Vulkan 3D optical stabilization for action-cam footage (DJI Osmo, GoPro, etc.) | Auto-discovered via `GYROFLOW_BIN` env var, `./tools/gyroflow/Gyroflow/gyroflow`, `../tools/gyroflow/Gyroflow/gyroflow`, or `PATH`; set `GYROFLOW_LD_PATH` if `libc++.so.1` lives in a non-standard path (e.g. `/usr/lib64/rocm/llvm/lib`) |

Optional environment overrides supported by `scripts/v2/paths.py`:
- `VIDEO_RAW_MEDIA_ROOT` — overrides `raw_media_root` from `film.json`
- `GYROFLOW_BIN` / `GYROFLOW_LD_PATH` — custom Gyroflow binary or `LD_LIBRARY_PATH`
- `DEEP_FILTER_BIN` — custom DeepFilterNet `deep-filter` binary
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
│   ├── subtitles_source.json    # Source-clip-anchored primary/English cues (survive any timeline recut)
│   └── selects.json             # Optional: sections the user marked for the edit (written by review_clips.py)
├── days/                        # Modular edit units (cold open, opening, day1..dayN, outro)
│   ├── 00_opening.json
│   ├── 01_day1.json
│   └── 09_outro.json
├── assets/
│   ├── music/                   # CC-BY 4.0 music files + CREDITS.md
│   └── graphics/compositions/   # HyperFrames HTML templates (opening, day_stage, landmark_badge, outro); vertical/ has the 9:16 versions
├── scripts/
│   ├── ingest_footage.py        # Scan raw clips -> library/*.json (+ optional Whisper speech scan)
│   ├── vet_clips.py             # Contact sheets & 1 fps tonemapped vetting strips
│   ├── split_reels.py           # Split an edited reel into one file per shot (scdet)
│   ├── check_overlap.py         # Flag beats that reuse footage from an earlier finished film
│   ├── cut_context.py           # Per-beat image strips from before the in point to after the out point
│   ├── choose_style.py          # Optional: choose the editing style and target from styles.json
│   ├── review_clips.py          # Optional browser tool: watch clips and mark the sections to use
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

Use `--dry-run` first to check camera detection and day grouping. Re-run the command whenever you add footage:
- **Clip ids are permanent.** A known file keeps its id, its editorial entry and its subtitles, also after it is moved to another subfolder. New files get the next free numbers, so ids follow recording order only on the first ingest (`idx` in `technical.json` always does), and `days/*.json` stays valid.
- **`day_num` is recomputed** from the recording dates, so an earlier file can shift the day numbers. Re-render the day contact sheets with `vet_clips.py --all-days --force` then.
- **Missing files keep their entries**, with a warning.
- **`--force`** resets the editorial entries and subtitles and drops clips whose files are gone. The ids of the remaining clips do not change.

The recording time comes from the file name, then the QuickTime `creationdate` tag, then `creation_time`, then the file's modification time.

**Wrong camera clock.** When a camera's clock was off, move its clips with `--clock-offset PATTERN=CLOCK@TRUE` (repeatable): `CLOCK` is what the camera showed and `TRUE` what the real time was at that moment. `PATTERN` is matched against the file name and path without regard to case, as a substring (`DJI_`) or as a glob (`GX*.mp4`); the first matching rule wins. Times are `YYYY-MM-DDTHH:MM:SS` (also `YYYYMMDD_HHMMSS`, or without seconds), or only a time of day (`03:10:00@12:00:00`) when just the hours are wrong, in which case the shorter way round is used.

```bash
python scripts/ingest_footage.py --raw-dir /path/to/raw_footage \
  --clock-offset DJI_=2025-01-01T00:03:10@2025-01-01T12:00:00 --clock-offset GX=03:10:00@12:00:00 --dry-run
```

Give the same options on every re-ingest; they are not stored. **Clips without a usable recording time** (ingest falls back to the file's modification time and warns) get their time in `library/date_overrides.json`, which ingest only reads and so keeps across re-ingests:

```json
{"schema_version": 1, "clips": {"cam_b/clip2.mp4": {"date": "20250102", "tod": "081500", "how": "user"}}}
```

Keys are `rel_path` from `technical.json`, matched without regard to case. An entry is applied after the clock offset and replaces the date and the time (`tod` is optional and then keeps the clip's own time). Moving a clip changes `idx`, `day_num` and the order, never its clip id.

#### The speech scan: hallucination filter and rescans
Whisper invents text on silence, music and wind. `--scan-speech` drops the typical false cues before they reach `library/subtitles_source.json` and prints each one with its reason (the list is also kept in `cache/speech_scan_dropped.json`):
- stock phrases ("Thank you for watching", "Subtitles by the Amara.org community", "Kiitos kun katsoit" and similar in other languages), unless they are part of a longer real sentence;
- the same text three times in a row (the first is kept), and loops such as "no no no no no no no no";
- very low speech probability (`no_speech_prob` ≥ 0.85, or ≥ 0.6 together with a doubtful transcript), a very unsure transcript (`avg_logprob` ≤ -1.7) and Whisper's own gibberish limit (compression ratio above 2.4);
- far more text than the cue's length allows (over 25 characters per second), and long text (80+ characters) in noise.
Cues with status `verified` are never dropped.

A rescan is a merge. Cues that are already in the library are kept exactly as they are (edited text, status, timing). `library/speech_scan.json` is a ledger of everything earlier scans produced: a ledger cue that is no longer in `subtitles_source.json` was removed by the user or an agent, and a rescan does not bring it back. A library from before the ledger keeps its cues and gets no new ones until `--force`, which starts over. Clips with a `verified` or `aligned` cue are still not scanned again.

#### Mixed speech: `--language auto`
When the film has speech in more than one language (for example a few English lines in a Finnish film), scan with `--language auto`:

```bash
python scripts/ingest_footage.py --raw-dir /path/to/raw_footage --scan-speech --language auto
```

Whisper then detects the language per 30-second window while transcribing (`multilingual`, in faster-whisper 1.1 or newer; older versions detect once per file), and the language of every cue is detected again from the cue's own audio. It is stored as `lang` on the cue (ISO code, for example `"en"`); a detection below 0.5 probability is not stored, and the cue counts as the language in `film.json`. Cues without `lang` have always meant the film language. `align_source_subs.py` aligns a clip in the language that all its tagged cues agree on, otherwise in `film.json` `language` (or `--language`). Check the detected languages in the scan output; short cues are the least reliable.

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
- **`focus_x`:** only for vertical video: where the subject is, from `0` (left) through `0.5` (centre, the default) to `1` (right). See Phase 3b.

### Phase 2b (Optional) — Mark the Sections to Use
Watch the clips yourself and mark the parts you want in the film:

```bash
python scripts/review_clips.py                # all clips
python scripts/review_clips.py --days 1,2     # or --clips c001,c002
python scripts/review_clips.py --prepare      # encode all previews first, then exit
```

The page opens in the browser and works on this computer only. The first time you open a clip, a 720p preview is encoded to `cache/clip_previews/`; the next clip is prepared in the background. Previews take about 20 to 45 MB per minute of footage, and the folder can be deleted at any time.

| Key | Action |
|---|---|
| `Space` or `K` | Play or pause |
| `I` / `O` | Set the start / the end of a section |
| `W` | Use the whole clip |
| `X` | Nothing to use in this clip (press again to undo) |
| `←` `→` | One frame; with `Shift` one second; `J` `L` five seconds |
| `N` / `P` | Next / previous clip |
| `Delete` | Remove the selected section |

Click a section to select it, then drag its edges on the timeline or use "Start here" and "End here". A note per section is optional. The timeline also shows the speech cues and the `best_windows` from Phase 2. Every change is saved at once.

The marks go to `library/selects.json`, in source-clip seconds. A clip without an entry has not been reviewed; an empty list means that there is nothing to use. When you write the edit:
- Take shots from inside the marked sections, and leave out clips marked as nothing to use. The marks are the user's decision and go before `best_windows`.
- `build.py --validate` warns when a beat or cutaway goes outside the marks. It does not block the render.
- Only the user's review changes this file. Do not edit it to silence a warning.

### Phase 3 — Source-Anchored Speech Alignment
Run `faster-whisper medium` on shortlisted speech clips to align word-level timestamps directly in source-clip seconds (`library/subtitles_source.json`):

```bash
python scripts/align_source_subs.py --all-missing
```

Because subtitles are anchored to **source clip seconds** (never global timeline timestamps), you can trim, reorder, or split clips later and `subtitle_engine.py` automatically projects every cue cleanly onto the new timeline. Review any `check: true` cues — for noisy wind-blown segments, extract the clip with FFmpeg (highpass) and `deep-filter`, and verify tough lines by ear.

### Phase 3b (Optional) — Choose the Style and Target
The style says how the film is cut; the target says who it is for and how long it is. Choose them when you know the material and before you write the edit:

```bash
python scripts/choose_style.py                                        # asks for both
python scripts/choose_style.py --style action --target highlight      # sets them directly
python scripts/choose_style.py --list                                 # all choices
python scripts/choose_style.py --show                                 # the guide for the current choice
```

| Style | Typical shot | Idea |
|---|---|---|
| `trip_doc` | 4–10 s | The journey day by day, carried by speech |
| `action` | 1.5–4 s | The strongest action, driven by music |
| `behind_the_scenes` | 3–9 s | People and mood, with live sound |
| `cinematic` | 5–12 s | Landscape and calm, few words |
| `portrait` | 4–12 s | One person or group in their own words |
| `event_recap` | 2.5–6 s | The event in order, up to the result |

| Target | Length | For |
|---|---|---|
| `teaser` | 0.5–1 min | Making people want to see the full film |
| `highlight` | 2–5 min | Sharing online |
| `reel` (vertical) | 0.25–0.75 min | One moment for Instagram Reels, TikTok or YouTube Shorts |
| `long_reel` (vertical) | 1–3 min | A small story for the same places |
| `story` (vertical) | 0.25–1 min | A quick update for people who already follow you |
| `short_film` | 8–15 min | One story on YouTube or Vimeo |
| `full_film` | 15–30 min | The whole story on YouTube |
| `home_screening` | 20–45 min | The people who were there |

- The choice is saved in `film.json` as `style` and `target`. A new target also sets `target_runtime_min`, which you can change by hand afterwards, and the picture shape (`delivery.width` and `delivery.height`).
- When you write the edit, follow the guide from `--show`: structure, pictures, speech, music, titles, opening and subtitles. An agent asks the user to choose when `film.json` has no style or target; it does not choose for them. The user's own wishes go before the guide.
- `build.py --validate` and `--storyboard` compare the typical (median) shot length with the style and warn when the cut is faster or slower. The rest of the guide is advice that no script checks. Only the picture shape changes a render.
- The choices are in `styles.json`. Edit them or add your own; the scripts pick them up.
- In `styles.json`, `"frame": "vertical"` makes a target vertical. Without it, the target is 16:9.

#### Vertical video (9:16)
With a vertical target, every render is 1080×1920 (previews 720×1280), and the file names contain `_vertical`, so the 16:9 files stay.

- **Framing:** the pipeline cuts a 9:16 window from each picture. It shows about a third of the width of a 16:9 clip. Set `focus_x` on a beat, a cutaway or an editorial clip: `0` is left, `0.5` centre, `1` right. The beat's or cutaway's own value goes before the clip's value.
- **The window does not move** during a shot. Choose shots where the subject stays in one place, or split the shot into two beats with different `focus_x` values.
- **Sharpness:** a 1080p clip is enlarged about 1.8 times, so it looks softer than in 16:9. A 4K clip stays sharp.
- **Titles and subtitles** have their own vertical layout. They stay out of the top 270, bottom 670, right 120 and left 65 pixels, where the apps usually show their own buttons and texts. These margins are estimates, and the apps change them. Run `render_titles.py` again after you change to a vertical target; the vertical titles are kept in `cache/titles_vertical/`.
- **Keep the long film:** a reel normally needs its own shorter edit. Make it in a copy of the project folder, with `cache/` and `out/` left out. To try one segment of the long film as a vertical video, choose a vertical target and run `build.py --segment <segment_id> --final`, then choose the old target again.
- No YouTube thumbnail is made for a vertical film.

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

It also warns (and never blocks) when the audio edge of a beat or cutaway falls inside a speech cue from `library/subtitles_source.json`, within a tolerance of 0.15 s (`SPEECH_EDGE_TOL_S`). The edges counted are the start (`audio_in` or `in`, minus `j_cut_s`) and the end (plus the duration and `l_cut_s`) of each beat, and the start and end of each cutaway that has sound. The warning names the segment, beat, clip, source time, segment time and the cue text. Move the cut into a pause (see Cutting rules in section 5b).

The validator also checks the languages of the subtitles the edit shows, and only warns:
- **English track empty or partly blank:** when no used cue has English text (`en`), or only some do. Cues without English text are left out of the English `.srt`.
- **English speech in a film of another language:** cues tagged `lang: "en"` while `film.json` `language` is another one (their English text is used for the English track as well), and untagged cues that look like English (a rough check). Tag them with `"lang": "en"` or scan with `--language auto`.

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
- `--fast-audio` skips DeepFilterNet speech denoising in the audio master for a quicker turnaround (and needs no `deep-filter` binary).
- `--verify-seam` renders a short 1080p fixture from the first clips in `library/technical.json` with usable sound and checks the concat seam (frame count, A/V drift, loudness).

#### Looking past the cut
`cut_context.py` makes one image strip per beat (and per cutaway) with frames from 2 s before the in point to 5 s after the out point (`--before`, `--after`, `--step`). The used part has a green border; the frames before the in point are grey and the frames after the out point orange, with their distance from the cut. Use it to catch action that starts just after an out point, or a cut that lands mid-action:

```bash
python scripts/cut_context.py --segment d1_s01_intro
python scripts/cut_context.py --day day1
python scripts/cut_context.py --beat d1_s01_intro/b03 --after 8
```

The strips are written to `review/cut_context/`. Raw media is only read; HLG clips are tonemapped like the vetting strips.

#### Overlap with an earlier film
Before you publish a new cut of the same trip, check that it does not repeat shots from a film you already made:

```bash
python scripts/check_overlap.py --video /path/to/earlier_film.mp4
python scripts/check_overlap.py --video earlier.mp4 --day day2 --json review/overlap.json
```

Every beat and cutaway is cut from its source clip (with its `speed` and `crop`) and fingerprinted at 5 fps as a 32×18 grey picture, rank-normalised so that grade, tonemap and brightness do not matter. The earlier film is fingerprinted once. A shot is flagged only when **at least 4 consecutive frames** match with a similarity above **0.85** at a **steady time offset** in the earlier film (`--min-frames`, `--threshold`); one similar frame, or similar frames from scattered places, are not a match. Frames without structure (black, flat colour) match nothing. The report gives the segment, beat, clip, source range and the matching time in the earlier film. Exit code `1` means at least one shot was flagged, `2` a usage error. Fingerprints are cached in `cache/fingerprints/` (keyed by file size and modification time, so a changed video is read again). Stabilised or vertical renders of the same footage are compared as the source, so a changed `focus_x` window is not taken into account.

#### Splitting an edited reel into its shots
`split_reels.py` cuts a finished reel (for example one you made elsewhere, to reuse its shots or to compare with it) into one file per shot, using FFmpeg's `scdet` scene-change filter:

```bash
python scripts/split_reels.py reel.mp4 --dry-run                 # list the shots, write nothing
python scripts/split_reels.py reel.mp4 --out shots/ --threshold 7 --min-shot 1.5
```

- A cut is a frame whose `scdet` score is at least `--threshold` (default 7.0; lower finds more cuts, soft dissolves need a low value). Shots shorter than `--min-shot` seconds (default 1.5) merge into the shot before them; a short first shot merges into the next.
- Files are `{stem}_shot001.ext`, ... and a manifest `{stem}_shots.json` with the frame and time range, cut score and file of every shot. The default folder is `{stem}_shots/` next to the reel.
- **Intra-only codecs** (ProRes, MJPEG, DNxHD, FFV1, ...) are cut by stream copy, without loss. **Everything else** is cut frame-exactly by decoding and re-encoding (H.264 CRF 12, AAC 256k, `.mp4`); stream copy of H.264 or HEVC would start shots on the wrong frame. The re-encode decodes the reel once per shot, so a long reel takes a while.
- Existing files are never overwritten: if any target file or the manifest exists, nothing is written and the exit code is 1.
- A dissolve or fast whip pan inside a shot can look like a cut, and a hard cut between two similar frames can be missed; check the dry-run list against the reel.

### Phase 7 — Whole-Film Audio Continuity Audit
Before final mastering, run `audit_audio.py` on the preview or final MP4 to catch subtle audio rough edges automatically:

```bash
python scripts/audit_audio.py --mp4 out/previews/full_720p.mp4
```

What to watch for:
- **Cutaway → B-roll on the same continuous clip:** Match `cutaway.ambience_db` and the following `b_roll.audio_gain_db` (e.g. both `-9.0 dB`) so ambience doesn't jump instantaneously mid-shot.
- **Loud non-music action-cam B-roll (`RMS > -17 dB`):** Un-denoised handlebar/action-cam wind or road roar can sound louder than denoised speech right beside it; trim `audio_gain_db` by `-4` to `-8 dB`.
- **Speech tails during music cues:** If an `a_roll` beat has a long silent tail after the last line, split it on a frame boundary into `a_roll` (speech) + `b_roll` (tail, with low `audio_gain_db` like `-24 dB` if noisy) so music rises right when speech ends without bringing wind noise up with it.

#### Loudness per shot
Before you render, `audit_audio.py --shot-loudness` measures the source audio of every `a_roll` and `b_roll` beat (the part that plays, at 1.0× speed from `audio_in`) and compares each shot with the median of its group (speech beats with speech beats, ambience beats with ambience beats):

```bash
python scripts/audit_audio.py --shot-loudness                 # table with suggested audio_gain_db
python scripts/audit_audio.py --shot-loudness --deviation-db 4 --json review/shot_loudness.json
```

- The level is gated loudness in dBFS without K-weighting (an approximation of LUFS); the column `now` includes the beat's current `audio_gain_db`.
- A shot is flagged `loud` or `quiet` when it is 6 dB (`--deviation-db`) or more from the median of the other shots. The suggested `audio_gain_db` brings it to the median, at most 6 dB (`--max-boost-db`) above its current gain, in 0.5 dB steps.
- A shot below -50 dBFS (`--silent-db`) or without any sound is `near_silent`: it gets no suggestion and is left out of the median, so wind hiss or room tone is never boosted.
- A group with fewer than three measurable shots is not compared. The suggestions are advice; set `audio_gain_db` by hand, then check by ear.
- `--strict` exits 1 when a shot is flagged. Cutaway ambience (`ambience_db`) is not measured.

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
- `{slug}_1080p_nosubs.mp4` / `{slug}_1080p.mp4` — `1920×1080`, CFR at `film.json` `delivery.fps` (default `30000/1001`), H.264 High L4.1 (`bt709`, `+faststart`), stereo AAC 256 kbps, two-pass EBU R128 (`-14.0 ± 0.5 LUFS`, `TP ≤ -1.0 dBFS`). With a vertical target the size is `1080×1920` and the name is `{slug}_vertical_1080p.mp4`.
- `{slug}_{language}.srt` (primary language from `film.json`, e.g. `_fi.srt`) and `{slug}_en.srt`. The cue text field in `library/subtitles_source.json` is named `fi` whatever the language. The English file only holds cues that have English text, so its cue count can be lower; when no cue has any, it is **not written** (a file from an earlier run is removed) and no English track is muxed. A cue spoken in English (`lang: "en"`, or the film language is `en`) uses its primary text as its English text.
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

1. **Zero-B-frame stitchable CFR (`video_engine.py`):** Every segment encodes with (values for `30000/1001` fps) `-bf 0 -fps_mode cfr -r 30000/1001 -video_track_timescale 30000 -x264-params "keyint=60:min-keyint=30:scenecut=40:stitchable=1:repeat-headers=1"`. Final assembly is a lossless `-c copy` concat with `|v - a| ≈ 0.0001s` and exact `1001`-tick PTS steps. The rate, timescale, PTS step and GOP length all derive from `film.json` `delivery.fps` in `paths.py`; choose the main camera's rate (e.g. `"25"`) before you start editing, because beats snap to its frames.
2. **Eliminating mid-stream audio PTS jumps (`audio_engine.py`):** Always use `asetpts=N/SR/TB` (never `PTS-STARTPTS` alone after `loudnorm`/concat) + `atrim=start_sample=0:end_sample={scope_samples}` so AAC stays sample-locked across all segment seams.
3. **Dual-stem audio separation (`audio_engine.py`):** Speech (`stem_a`) is denoised per segment with DeepFilterNet3 (cached next to the stem as `*_a_dfn3.flac`) and blended with the untouched stem: 45 % denoised normally (about 5 dB noise reduction), 72 % during music (about 11 dB), set by `DENOISE_MIX` and `DENOISE_MIX_MUSIC`; ambience (`stem_b`) gets **zero denoising** (prevents metallic gating on rivers/wind) and clean `-5 dB` ducking during music.
4. **Post-resample brickwall true-peak limiter (`audio_engine.py`):** FFmpeg `loudnorm` runs internally at 192 kHz, and downsampling to 48 kHz + 256k AAC coding can ring sharp transients above `-1.0 dBFS`. Running `alimiter=limit=-2.0dB:attack=2:release=50:level=disabled:latency=true` **after** `aresample=48000` keeps post-AAC true peak cleanly around `-1.2` to `-1.4 dBFS` with zero delay shift.
5. **Action-cam RockSteady/EIS clips & Gyroflow (`stabilize_gyroflow.py`):** When in-camera EIS (`eis_status: 1`) is enabled on DJI Osmo cameras, raw IMU gyro data is omitted (`raw_imu: []`). Gyroflow v1.7.1 stabilizes these cleanly via **Vulkan 3D optical flow** (`--optical-correction 100 --optical-per-frame`) into 10-bit **HEVC VAAPI** (`H.265/HEVC` — default H.264 GPU encoding fails on 10-bit inputs) at native 4K so crop headroom is preserved.
6. **Phone HLG HDR → Rec.709 SDR (`media.py`, `vet_clips.py`):** HLG phone clips (`arib-std-b67`) are automatically tonemapped via `zscale` + `tonemap=hable` to `bt709` so colors match SDR action-cam footage.
7. **Clip EOF safety:** Some phone/action-cam files have an audio stream `0.05–0.25s` longer than the video stream. Keep `out` slightly inside the **video** stream duration (`ffprobe -select_streams v:0`) to avoid 1–2 frame EOF mismatches.
8. **Content-hashed caching everywhere:** Stage 1 slices (`cache/video_*`, `cache/audio_clips`), Stage 2 segments (`cache/segments_*`), Gyroflow outputs (`cache/gyroflow`), and HyperFrames titles (`cache/titles/*.sig`) all hash their inputs. Changing one beat or title only re-renders what changed.

---

## 5b. Cutting and Sound Rules of Thumb

These are editorial habits, not render rules. The validator checks the first one; the others are for the person or agent who writes the edit.

1. **Cut in speech pauses.** An `in` or `out` (including the overhang of `j_cut_s` and `l_cut_s`, and the edges of a cutaway) that lands inside a spoken sentence cuts the word in half. Put the edge in the gap between two cues of `library/subtitles_source.json`, or at the very start or end of one. `build.py --validate` warns when an audio edge is more than 0.15 s inside a cue, naming the beat, clip, time and cue text. A J or L cut is the tool for moving the picture away from speech without cutting the speech.
2. **Let an action shot run until the action has settled.** Do not leave a shot at the peak of the movement (the rider at the top of the jump, the wave at its crest): the eye expects the landing, the splash or the pause. End when the movement has finished, the camera has stopped, or the subject has left the frame. Look at what happens after your `out`: `cut_context.py` shows the frames up to several seconds past the cut, and the same goes for the frames before the `in` (a shot that starts after the action started feels late). The shortest slice is 1.0 s.
3. **No music over good live sound.** When the clip's own sound is the point (a person speaking, a river, an engine, a crowd, a bell), leave the music cue out of that stretch or end it before. Music only ducks under `a_roll` speech; it never ducks for the live sound of a `b_roll` or cutaway, which is lowered by `ambience_duck_db` for the whole length of the cue and is easily buried. Start music where the sound of the shot is only wind or noise, and end the cue at a cut. See `audit_audio.py --shot-loudness` for shots that are loud or quiet compared with the rest.
4. **`duck_gain_db` is an absolute level, not an amount of ducking.** In `audio_engine.py` the music cue is first normalised to -16 LUFS on its own. Its volume is then `base_gain_db` (default -5.5 dB), and under speech it moves to `duck_gain_db` (default -15.5 dB) with 0.55 s ramps before and after each stretch of `a_roll` speech (stretches less than 0.4 s apart count as one). Both numbers are gains on the same scale, so:
   - the depth of the duck is `base_gain_db - duck_gain_db` (10 dB with the defaults). If you raise `base_gain_db` to -3 and leave `duck_gain_db`, the music ducks 12.5 dB; change both to keep the same depth;
   - a `duck_gain_db` above `base_gain_db` makes the music louder under speech;
   - the values are relative to the normalised music, not to the speech or to the final master. The whole mix is mastered to -14 LUFS afterwards, so only the balance between music and speech is decided here.
   `ambience_duck_db` is different: it is a relative attenuation (default -5.5 dB, `film.json.example` uses -5.0) of the ambience stem (`b_roll` and cutaway sound) over the whole cue, with the cue's fades. Standalone `b_roll` ambience that overlaps `a_roll` speech through a J or L cut is also lowered by a fixed -10 dB (`DEFAULT_DUCK_DB` in `compiler.py`; there is no JSON field for it).

---

## 6. Running the Toolbox Self-Test

After cloning or modifying scripts in `scripts/`, verify the pipeline invariants (about half a minute; the few tests that need `ffmpeg` are skipped when it is missing):

```bash
python -m unittest -v tests/test_pipeline_integration.py
```
