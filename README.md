# Video Editing Toolbox

A template for editing documentary films with code instead of a video editor. You describe the edit in JSON files (which clip, from where to where, what is said, where titles and music go), and Python scripts compile that into FFmpeg renders. It is built for multi-day trip and outdoor films.

From a folder of raw clips you get:

- a 1080p H.264 master, loudness-normalised for YouTube (-14 LUFS)
- subtitle files in the film's language and in English
- a YouTube description with chapter timestamps and music credits
- a 1280×720 thumbnail

See **[editing.md](editing.md)** for the complete tool inventory, 8-phase workflow, CLI reference, and technical rules.

## Requirements

Linux, with everything running locally:

| Tool | Needed for |
|---|---|
| FFmpeg 8.x (`ffmpeg`, `ffprobe`) | Everything |
| Python 3.12 with `numpy`, `Pillow` | Everything |
| `faster-whisper` | Speech scan and subtitle alignment |
| Node.js with HyperFrames 0.10.20 (`npx hyperframes`) and Playwright Chromium | Animated titles |
| Gyroflow CLI 1.7.1+ | Optional: stabilising action-camera clips |

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install faster-whisper pillow numpy
```

Titles and the thumbnail use the Inter font from `/usr/share/fonts/rsms-inter-fonts/`. To use other fonts, set `VIDEO_FONT_BOLD` and `VIDEO_FONT_MED` to `.ttf` paths.

## Quick Start

```bash
git clone <repo-url> my_project
cd my_project

cp film.json.example film.json
cp days/00_opening.json.example days/00_opening.json
cp days/01_day1.json.example days/01_day1.json
cp days/09_outro.json.example days/09_outro.json

# Self-test
python3 -m unittest -v tests/test_pipeline_integration.py
```

Then follow the phases in [editing.md](editing.md), starting with ingesting your footage.

## Where Your Files Go

- **Footage:** `footage/` in the project, or any folder you name in `film.json` as `raw_media_root`.
- **Music:** `assets/music/`. Copy `assets/music/CREDITS.md.example` to `assets/music/CREDITS.md` and list each track, so the YouTube description credits them.
- **Results:** `out/` for final files, `out/previews/` for previews, `review/` for storyboards.

**Your edit is not saved in git by default.** `.gitignore` excludes `film.json`, `days/*.json`, `library/*.json`, footage and music, so that the template stays clean. For a real project, remove the first three of those lines from `.gitignore` or back the files up another way. They hold all your editing work.

## Working With a Coding Agent

The toolbox is designed to be driven by a coding agent such as Claude Code. Open the project folder in the agent; it reads `AGENTS.md` for how the code works and `editing.md` for the workflow. You can then ask in plain language, for example "ingest the footage in `footage/` and make vetting strips" or "preview day 2".

The agent can look at frames, write the JSON, run the renders and fix what the validator or the audio audit reports. Some things remain yours:

- **Listen.** The agent cannot hear. Check the subtitle wording against the speech, and judge the music and ambience mix by ear.
- **Decide the story.** Which moments matter, what order they go in and how long the film is.
- **Choose the music** and confirm its license.
- **Watch the previews.** They show the segment, beat, clip and source timecode on screen, so you can give exact notes such as "d2_s03 b04: cut two seconds earlier".

## Included Scripts

- `scripts/ingest_footage.py` — Scan raw footage into `library/{technical,editorial,subtitles_source}.json` (+ optional Whisper speech scan)
- `scripts/vet_clips.py` — Generate per-day contact sheets and 1 fps HLG-tonemapped vetting strips
- `scripts/align_source_subs.py` — Source-clip-anchored `faster-whisper medium` word alignment
- `scripts/stabilize_gyroflow.py` — GPU Vulkan optical Gyroflow stabilization into `cache/gyroflow/`
- `scripts/render_titles.py` — Offline HyperFrames motion graphics + YouTube thumbnail generator
- `scripts/audit_audio.py` — Whole-film audio continuity & RMS loudness jump auditor
- `scripts/build.py` — Modular validator, storyboarder, 720p HUD previewer, and 1080p EBU R128 masterer (`--final`, `--no-burn-subs`, `--audio-only`)

## License

MIT, see [LICENSE](LICENSE). The bundled RNNoise model `assets/models/sh.rnnn` is third-party work with its own terms: see [assets/models/README.md](assets/models/README.md).
