# Video Editing Toolbox

A modular, code-driven documentary video editing template built around FFmpeg, `faster-whisper`, RNNoise, HyperFrames, and Gyroflow CLI.

See **[editing.md](editing.md)** for the complete tool inventory, 8-phase workflow, CLI reference, and technical rules.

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

## Included Scripts

- `scripts/ingest_footage.py` — Scan raw footage into `library/{technical,editorial,subtitles_source}.json` (+ optional Whisper speech scan)
- `scripts/vet_clips.py` — Generate per-day contact sheets and 1 fps HLG-tonemapped vetting strips
- `scripts/align_source_subs.py` — Source-clip-anchored `faster-whisper medium` word alignment
- `scripts/stabilize_gyroflow.py` — GPU Vulkan optical Gyroflow stabilization into `cache/gyroflow/`
- `scripts/render_titles.py` — Offline HyperFrames motion graphics + YouTube thumbnail generator
- `scripts/audit_audio.py` — Whole-film audio continuity & RMS loudness jump auditor
- `scripts/build.py` — Modular validator, storyboarder, 720p HUD previewer, and 1080p EBU R128 masterer (`--final`, `--no-burn-subs`, `--audio-only`)
