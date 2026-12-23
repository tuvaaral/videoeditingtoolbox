"""Multi-module pipeline integration test suite for the video-editing toolbox."""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import align_source_subs  # noqa: E402
import audit_audio  # noqa: E402
import build as build_cli  # noqa: E402
import check_overlap  # noqa: E402
import choose_style  # noqa: E402
import cut_context  # noqa: E402
import ingest_footage  # noqa: E402
import render_titles  # noqa: E402
import review_clips  # noqa: E402
import split_reels  # noqa: E402
import stabilize_gyroflow  # noqa: E402
import vet_clips  # noqa: E402
from v2 import (  # noqa: E402
    audio_engine,
    compiler,
    media,
    models,
    paths,
    speech_scan,
    storyboard,
    styles,
    subtitle_engine,
    titles_engine,
    validator,
    video_engine,
)


def _make_synthetic_project(
    root: Path,
) -> tuple[
    models.FilmManifest,
    list[models.UnitTimeline],
    tuple[
        dict[str, models.TechnicalClip],
        dict[str, models.EditorialClip],
        dict[str, list[models.SourceSubtitleCue]],
    ],
]:
    """Create a deterministic multi-unit synthetic project + dummy media files under `root`."""
    media_dir = root / "footage"
    media_dir.mkdir(parents=True, exist_ok=True)
    music_dir = root / "project" / "assets" / "music"
    music_dir.mkdir(parents=True, exist_ok=True)

    for fname in (
        "c001_aroll.mp4",
        "c002_broll.mp4",
        "c003_slowmo.mp4",
        "c004_broll.mp4",
        "c005_slowmo.mp4",
        "still.jpg",
    ):
        (media_dir / fname).write_bytes(b"stub")
    for mname in ("cue1_intro.mp3", "cue2_finale.mp3"):
        (music_dir / mname).write_bytes(b"stub-mp3")

    technical = {
        "c001": models.TechnicalClip(
            idx=1,
            filename="c001_aroll.mp4",
            rel_path="c001_aroll.mp4",
            date="20250101",
            tod="090000",
            cam="PHONE",
            width=1920,
            height=1080,
            fps="30000/1001",
            color_transfer="arib-std-b67",
            is_hlg=True,
            src_dur=25.0,
            has_speech_raw=True,
        ),
        "c002": models.TechnicalClip(
            idx=2,
            filename="c002_broll.mp4",
            rel_path="c002_broll.mp4",
            date="20250101",
            tod="100000",
            cam="OSMO",
            width=3840,
            height=2160,
            fps="30000/1001",
            color_transfer="bt709",
            is_hlg=False,
            src_dur=20.0,
            has_speech_raw=False,
        ),
        "c003": models.TechnicalClip(
            idx=3,
            filename="c003_slowmo.mp4",
            rel_path="c003_slowmo.mp4",
            date="20250101",
            tod="110000",
            cam="OSMO",
            width=3840,
            height=2160,
            fps="30000/1001",
            color_transfer="bt709",
            is_hlg=False,
            src_dur=15.0,
            has_speech_raw=False,
        ),
        "c004": models.TechnicalClip(
            idx=4,
            filename="c004_broll.mp4",
            rel_path="c004_broll.mp4",
            date="20250101",
            tod="120000",
            cam="OSMO",
            width=3840,
            height=2160,
            fps="30000/1001",
            color_transfer="bt709",
            is_hlg=False,
            src_dur=20.0,
            has_speech_raw=False,
        ),
        "c005": models.TechnicalClip(
            idx=5,
            filename="c005_slowmo.mp4",
            rel_path="c005_slowmo.mp4",
            date="20250101",
            tod="130000",
            cam="OSMO",
            width=3840,
            height=2160,
            fps="30000/1001",
            color_transfer="bt709",
            is_hlg=False,
            src_dur=15.0,
            has_speech_raw=False,
        ),
    }

    editorial = {
        "c001": models.EditorialClip(
            day_num=1,
            role="a_roll",
            rating=4,
            best_windows=[models.BestWindow(in_s=1.0, out_s=12.0, kind="speech", note="intro")],
        ),
        "c002": models.EditorialClip(day_num=1, role="b_roll", rating=4),
        "c003": models.EditorialClip(
            day_num=1, role="b_roll", rating=5, recommended_speed=0.5, landmark_hint="Waterfall"
        ),
        "c004": models.EditorialClip(day_num=1, role="b_roll", rating=3),
        "c005": models.EditorialClip(
            day_num=1, role="b_roll", rating=5, recommended_speed=0.5, landmark_hint="Waterfall"
        ),
    }

    subtitles_source = {
        "c001": [
            models.SourceSubtitleCue(
                cue_id="c001_01",
                src_in=0.2,
                src_out=2.2,
                fi="Ensimmäinen lause reitillä.",
                en="First sentence on the trail.",
                status="verified",
            ),
            models.SourceSubtitleCue(
                cue_id="c001_02",
                src_in=2.21,  # only 10ms gap -> tests 40ms gap enforcement
                src_out=4.5,
                fi="Toinen lause heti perään.",
                en="Second sentence right after.",
                status="aligned",
            ),
            models.SourceSubtitleCue(
                cue_id="c001_03",
                src_in=4.6,
                src_out=4.8,  # 0.20s < 0.25s -> dropped
                fi="Liian lyhyt.",
                en="Too short.",
                status="verified",
            ),
            models.SourceSubtitleCue(
                cue_id="c001_04",
                src_in=9.0,
                src_out=13.5,  # extends past beat audio_src_out -> clamped
                fi="Kolmas lause leikkautuu reunasta.",
                en="Third sentence gets clamped at edge.",
                status="verified",
            ),
            models.SourceSubtitleCue(
                cue_id="c001_05",
                src_in=15.0,
                src_out=18.0,
                fi="Estetty tai suodatettu tekstitys.",
                en="Suppressed or filtered subtitle.",
                status="verified",
            ),
        ]
    }

    opening_unit = models.UnitTimeline(
        unit_id="opening",
        kind="opening",
        segments=[
            models.Segment(
                id="seg_open",
                title="Opening Hook",
                fade_in_v=True,
                overlays=[
                    models.OverlaySpec(
                        id="opening",
                        type="opening_card",
                        beat="b_open",
                        offset_s=0.2,
                        duration=3.0,
                        title="NORTHERN TRAIL",
                        subtitle="Start to Finish",
                    )
                ],
                beats=[
                    models.Beat(
                        id="b_open",
                        type="a_roll",
                        clip="c001",
                        in_s=10.0,
                        out_s=14.0,
                        subtitle_ids=["c001_04"],
                        cutaways=[
                            models.Cutaway(
                                at=0.0,
                                dur="full",
                                clip="c003",
                                in_s=1.0,
                                speed=0.5,
                                ambience_db=-16.0,
                            )
                        ],
                    )
                ],
            )
        ],
    )

    day01_unit = models.UnitTimeline(
        unit_id="day01",
        kind="day",
        day_number=1,
        date="2026-08-15",
        stage_from="North Camp",
        stage_to="River Bend",
        day_card=models.DayCardSpec(segment="seg_d1_a", beat="b1", offset_s=0.5, duration=3.0),
        segments=[
            models.Segment(
                id="seg_d1_a",
                title="Day 1 Morning",
                beats=[
                    models.Beat(
                        id="b1",
                        type="b_roll",
                        clip="c002",
                        in_s=0.0,
                        out_s=5.0,
                        audio_gain_db=-12.0,
                    ),
                    models.Beat(
                        id="b2",
                        type="a_roll",
                        clip="c001",
                        in_s=1.0,
                        out_s=6.0,
                        j_cut_s=1.0,
                        l_cut_s=0.5,
                        cutaways=[
                            models.Cutaway(
                                at=1.5,
                                dur=2.0,
                                clip="c003",
                                in_s=1.0,
                                speed=0.5,
                                ambience_db=-18.0,
                            )
                        ],
                    ),
                    models.Beat(
                        id="b3",
                        type="b_roll",
                        clip="c004",
                        in_s=2.0,
                        out_s=6.0,
                        j_cut_s=1.0,
                        audio_gain_db=-14.0,
                    ),
                    models.Beat(
                        id="b4",
                        type="b_roll",
                        clip="c002",
                        in_s=5.0,
                        out_s=9.0,
                        j_cut_s=1.0,
                        audio_gain_db=-13.0,
                    ),
                ],
            ),
            models.Segment(
                id="seg_d1_b",
                title="Day 1 Waterfall",
                overlays=[
                    models.OverlaySpec(
                        id="loc_waterfall",
                        type="landmark_badge",
                        beat="b5",
                        offset_s=0.5,
                        duration=2.5,
                        label="High Falls",
                    )
                ],
                beats=[
                    models.Beat(
                        id="b5",
                        type="b_roll",
                        clip="c005",
                        in_s=0.0,
                        out_s=2.0,
                        speed=0.5,
                        audio_gain_db=-15.0,
                    ),
                    models.Beat(
                        id="b6",
                        type="still",
                        source="still.jpg",
                        duration=3.0,
                    ),
                ],
            ),
        ],
    )

    outro_unit = models.UnitTimeline(
        unit_id="outro",
        kind="outro",
        segments=[
            models.Segment(
                id="seg_outro",
                title="Outro",
                fade_out_v=True,
                beats=[
                    models.Beat(
                        id="b7",
                        type="a_roll",
                        clip="c001",
                        in_s=14.5,
                        out_s=18.5,
                        suppress_subtitles=True,
                    ),
                    models.Beat(
                        id="b8",
                        type="outro_card",
                        duration=4.0,
                        title="NORTHERN TRAIL",
                        photo="",
                        lines=["North Camp → River Bend", "Filmed by Test Crew", "Music by Artist"],
                    ),
                ],
            )
        ],
    )

    film = models.FilmManifest(
        project="Northern Trail Documentary",
        output_slug="northern_trail",
        raw_media_root=str(media_dir),
        language="fi",
        whisper_prompt="North Camp, River Bend, High Falls",
        youtube_intro=[
            "Northern Trail Documentary — Custom intro line from film.json.",
            "",
        ],
        thumbnail=None,
        delivery=models.DeliverySpec(),
        target_runtime_min=[0.1, 45.0],
        units=["opening.json", "days/day01.json", "outro.json"],
        music_cues=[
            models.MusicCue(
                id="cue_1_intro",
                label="Intro Theme",
                file="assets/music/cue1_intro.mp3",
                credit="Artist One — Intro Theme (CC-BY 4.0)",
                start_anchor=models.MusicAnchor(segment="seg_open", beat="b_open", edge="start", offset_s=0.0),
                end_anchor=models.MusicAnchor(segment="seg_d1_a", beat="b4", edge="end", offset_s=0.0),
                start_offset_s=5.0,
                fade_in_s=2.5,
                fade_out_s=3.5,
            ),
            models.MusicCue(
                id="cue_2_finale",
                label="Finale Theme",
                file="assets/music/cue2_finale.mp3",
                credit="Artist Two — Finale Theme (CC-BY 4.0)",
                start_anchor=models.MusicAnchor(segment="seg_d1_b", beat="b5", edge="start", offset_s=0.0),
                end_anchor=models.MusicAnchor(segment="seg_outro", beat="b8", edge="end", offset_s=0.0),
                start_offset_s=0.0,
                fade_in_s=2.0,
                fade_out_s=3.0,
                outro_swell_db=-2.0,
            ),
        ],
    )

    return film, [opening_unit, day01_unit, outro_unit], (technical, editorial, subtitles_source)


class PipelineIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.film, self.units, self.library = _make_synthetic_project(self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _validate_in_tmp(
        self,
        film: models.FilmManifest,
        units: list[models.UnitTimeline],
        library: tuple,
        *,
        probe_music: bool = False,
        selects: dict[str, list[models.ClipSection]] | None = None,
    ) -> validator.ValidationReport:
        with (
            patch.object(paths, "ROOT", self.root),
            patch.object(paths, "PROJECT_DIR", self.root / "project"),
            patch.object(paths, "EDIT_V2", self.root / "project"),
            patch.object(paths, "RAW_MEDIA_ROOT", self.root / "footage"),
        ):
            return validator.validate_project(
                film, units, library, probe_music=probe_music, selects=selects
            )

    # ------------------------------------------------------------------
    # 1. End-to-end compilation across all scopes + EDL/Audio Mix rules
    # ------------------------------------------------------------------

    def test_compile_all_scopes_frame_parity_cutaways_ducking_and_crossfade(self) -> None:
        plans_dir = self.root / "plans"
        full_plan = compiler.compile_plan(
            self.film, self.units, self.library, "full", save=True, plans_dir=plans_dir
        )
        day_plan = compiler.compile_plan(
            self.film, self.units, self.library, "day", "day01", save=False
        )
        seg_plan = compiler.compile_plan(
            self.film, self.units, self.library, "segment", "seg_d1_a", save=False
        )
        range_plan = compiler.compile_plan(
            self.film, self.units, self.library, "range", "day01..outro", save=False
        )

        self.assertEqual([s.seg_id for s in full_plan.segments], ["seg_open", "seg_d1_a", "seg_d1_b", "seg_outro"])
        self.assertEqual([s.seg_id for s in day_plan.segments], ["seg_d1_a", "seg_d1_b"])
        self.assertEqual([s.seg_id for s in seg_plan.segments], ["seg_d1_a"])
        self.assertEqual([s.seg_id for s in range_plan.segments], ["seg_d1_a", "seg_d1_b", "seg_outro"])
        self.assertEqual(day_plan.scope_slug, "day_day01")
        self.assertEqual(seg_plan.scope_slug, "seg_seg_d1_a")
        self.assertEqual(range_plan.scope_slug, "range_day01_to_outro")
        self.assertAlmostEqual(day_plan.segments[0].tl_start, 0.0, places=6)

        for plan in (full_plan, day_plan, seg_plan, range_plan):
            self.assertEqual(sum(s.n_frames for s in plan.segments), plan.total_n_frames)
            self.assertAlmostEqual(plan.total_dur_s, plan.total_n_frames / paths.FPS_VAL, places=9)
            for seg in plan.segments:
                self.assertEqual(sum(sl.n_frames for sl in seg.video_edl), seg.n_frames)

        seg_open = full_plan.segments[0]
        self.assertEqual(len(seg_open.video_edl), 1)
        self.assertEqual(seg_open.video_edl[0].kind, "cutaway")
        self.assertEqual(seg_open.video_edl[0].clip_id, "c003")
        self.assertEqual(seg_open.video_edl[0].n_frames, seg_open.n_frames)
        self.assertEqual(len(seg_open.track_a), 1)
        self.assertEqual(seg_open.track_a[0].kind, "speech")

        seg_d1_a = day_plan.segments[0]
        cw_v = next(sl for sl in seg_d1_a.video_edl if sl.kind == "cutaway")
        cw_a = next(sl for sl in seg_d1_a.track_b if sl.kind == "cutaway")
        self.assertAlmostEqual(cw_v.speed, 0.5, places=6)
        self.assertAlmostEqual(cw_v.src_out - cw_v.src_in, cw_v.dur_s * 0.5, places=3)
        self.assertTrue(cw_a.is_slowmo_1x)
        self.assertAlmostEqual(cw_a.src_out - cw_a.src_in, cw_v.dur_s * 1.0, places=3)

        seg_d1_b = day_plan.segments[1]
        slow_v = seg_d1_b.video_edl[0]
        slow_a = seg_d1_b.track_b[0]
        self.assertAlmostEqual(slow_v.speed, 0.5, places=6)
        self.assertTrue(slow_a.is_slowmo_1x)
        self.assertAlmostEqual(slow_a.src_out - slow_a.src_in, slow_v.dur_s, places=3)

        self.assertAlmostEqual(cw_a.gain_db, -18.0, places=6)
        ducked_ids = {dw.audio_id for dw in seg_d1_a.duck_windows}
        self.assertNotIn(cw_a.audio_id, ducked_ids)
        self.assertIn("seg_d1_a_b1_b", ducked_ids)
        self.assertIn("seg_d1_a_b3_b", ducked_ids)
        self.assertIsNone(
            audio_engine._build_track_b_volume_expr(cw_a, seg_d1_a.duck_windows, seg_d1_a.crossfade_pairs)
        )
        b1_slice = next(sl for sl in seg_d1_a.track_b if sl.audio_id == "seg_d1_a_b1_b")
        b1_expr = audio_engine._build_track_b_volume_expr(
            b1_slice, seg_d1_a.duck_windows, seg_d1_a.crossfade_pairs
        )
        self.assertIsNotNone(b1_expr)

        self.assertEqual(len(seg_d1_a.crossfade_pairs), 1)
        xf = seg_d1_a.crossfade_pairs[0]
        self.assertEqual(xf.outgoing_audio_id, "seg_d1_a_b3_b")
        self.assertEqual(xf.incoming_audio_id, "seg_d1_a_b4_b")
        self.assertEqual(xf.curve, "qsin")
        self.assertGreater(xf.end_s, xf.start_s)

        b3_slice = next(sl for sl in seg_d1_a.track_b if sl.audio_id == "seg_d1_a_b3_b")
        b4_slice = next(sl for sl in seg_d1_a.track_b if sl.audio_id == "seg_d1_a_b4_b")
        self.assertIn("cos(", audio_engine._build_track_b_volume_expr(b3_slice, seg_d1_a.duck_windows, seg_d1_a.crossfade_pairs) or "")
        self.assertIn("sin(", audio_engine._build_track_b_volume_expr(b4_slice, seg_d1_a.duck_windows, seg_d1_a.crossfade_pairs) or "")

        with patch.object(paths, "RAW_MEDIA_ROOT", self.root / "footage"):
            v_cmd = media._video_slice_cmd(cw_v, "720p", self.root / "v_tmp.mp4")
            a_cmd = media._audio_slice_cmd(cw_a, self.root / "a_tmp.flac")
        self.assertIn("setpts=2.000000*(PTS-STARTPTS)", v_cmd[v_cmd.index("-vf") + 1])
        self.assertIn("volume=-4dB", a_cmd[a_cmd.index("-af") + 1])

    # ------------------------------------------------------------------
    # 2. Exact ASS vs. SRT cue parity, clamping, <0.25s drop, 40ms gap
    # ------------------------------------------------------------------

    def test_subtitle_projection_and_ass_srt_cue_parity(self) -> None:
        plan = compiler.compile_plan(
            self.film, self.units, self.library, "full", save=False
        )
        subtitle_engine.project_plan_subtitles(plan, self.library[2])

        seg_open, seg_d1_a, seg_d1_b, seg_outro = plan.segments

        self.assertEqual([c.cue_id for c in seg_open.subtitles], ["c001_04"])
        self.assertAlmostEqual(seg_open.subtitles[0].local_start, 0.0, places=3)
        self.assertAlmostEqual(seg_open.subtitles[0].local_end, 3.5, places=3)

        d1_ids = [c.cue_id for c in seg_d1_a.subtitles]
        self.assertEqual(d1_ids, ["c001_01", "c001_02"])
        c1, c2 = seg_d1_a.subtitles
        self.assertGreaterEqual(c2.local_start - c1.local_end, subtitle_engine.MIN_GAP_S - 1e-9)
        for cue in seg_d1_a.subtitles:
            self.assertGreaterEqual(cue.local_start, 0.0)
            self.assertLessEqual(cue.local_end, seg_d1_a.dur_s + 1e-9)
            self.assertGreaterEqual(cue.local_end - cue.local_start, subtitle_engine.MIN_CUE_DUR_S - 1e-9)

        self.assertEqual(seg_d1_b.subtitles, [])
        self.assertEqual(seg_outro.subtitles, [])

        ass_dir = self.root / "subs"
        ass_records: list[tuple[str, str, str]] = []
        for seg in plan.segments:
            ass_path = subtitle_engine.write_segment_ass(seg.subtitles, ass_dir / f"{seg.seg_id}.ass")
            dialogues = [
                line
                for line in ass_path.read_text(encoding="utf-8").splitlines()
                if line.startswith("Dialogue:")
            ]
            self.assertEqual(len(dialogues), len(seg.subtitles))
            for line, cue in zip(dialogues, seg.subtitles):
                parts = line.split(",", 9)
                self.assertEqual(parts[1], subtitle_engine.fmt_ass(cue.local_start))
                self.assertEqual(parts[2], subtitle_engine.fmt_ass(cue.local_end))
                text_no_fad = re.sub(r"^\{\\fad\(\d+,\d+\)\}", "", parts[9])
                expected_fi = subtitle_engine.wrap_lines(cue.fi, subtitle_engine.WRAP_WIDTH)
                self.assertEqual(text_no_fad.replace("\\N", "\n"), expected_fi)
                ass_records.append(
                    (
                        subtitle_engine.fmt_srt(seg.tl_start + cue.local_start),
                        subtitle_engine.fmt_srt(seg.tl_start + cue.local_end),
                        expected_fi,
                    )
                )

        fi_srt, en_srt = subtitle_engine.write_scope_srts(
            plan, ass_dir / "fi.srt", ass_dir / "en.srt"
        )

        def _parse_srt(path: Path) -> list[tuple[int, str, str, str]]:
            blocks = [b.strip() for b in path.read_text(encoding="utf-8").strip().split("\n\n") if b.strip()]
            parsed = []
            for blk in blocks:
                lines = blk.splitlines()
                idx = int(lines[0])
                s_ts, e_ts = lines[1].split(" --> ")
                txt = "\n".join(lines[2:])
                parsed.append((idx, s_ts, e_ts, txt))
            return parsed

        fi_blocks = _parse_srt(fi_srt)
        en_blocks = _parse_srt(en_srt)
        self.assertEqual(len(fi_blocks), len(ass_records))
        self.assertEqual(len(en_blocks), len(ass_records))

        expected_en = [
            subtitle_engine.wrap_lines(cue.en, subtitle_engine.WRAP_WIDTH)
            for seg in plan.segments
            for cue in seg.subtitles
        ]
        for i, ((exp_s, exp_e, exp_fi), fi_b, en_b, exp_en_txt) in enumerate(
            zip(ass_records, fi_blocks, en_blocks, expected_en), start=1
        ):
            self.assertEqual(fi_b, (i, exp_s, exp_e, exp_fi))
            self.assertEqual(en_b, (i, exp_s, exp_e, exp_en_txt))

        review_md = subtitle_engine.write_subtitles_review(
            self.library[2], ass_dir / "subtitles_review.md", plan=plan
        )
        review_text = review_md.read_text(encoding="utf-8")
        self.assertTrue(
            review_text.startswith("# Northern Trail Documentary — Subtitle Review")
        )

    # ------------------------------------------------------------------
    # 3. Storyboards & generalized YouTube description
    # ------------------------------------------------------------------

    def test_storyboards_and_youtube_description(self) -> None:
        plan = compiler.compile_plan(
            self.film, self.units, self.library, "full", save=False
        )
        subtitle_engine.project_plan_subtitles(plan, self.library[2])

        review_dir = self.root / "review"
        written = storyboard.write_storyboards(plan, review_dir=review_dir, film=self.film)
        full_md = review_dir / "storyboard_full.md"
        day01_md = review_dir / "days" / "day01.md"
        self.assertIn(full_md, written)
        self.assertIn(day01_md, written)
        self.assertTrue((review_dir / "days" / "opening.md").is_file())
        self.assertTrue((review_dir / "days" / "outro.md").is_file())

        full_text = full_md.read_text(encoding="utf-8")
        self.assertIn("# Storyboard Overview", full_text)
        self.assertIn("[Day 1](days/day01.md)", full_text)
        self.assertIn("North Camp → River Bend", full_text)
        self.assertIn("`cue_1_intro`", full_text)
        self.assertIn("`cue_2_finale`", full_text)

        day_text = day01_md.read_text(encoding="utf-8")
        for track_prefix in ("V1  |", "A1  |", "A2  |", "M   |", "T   |", "S   |"):
            self.assertIn(track_prefix, day_text)
        self.assertIn("<", day_text)
        self.assertIn(">", day_text)
        self.assertIn("v", day_text)
        self.assertIn("X", day_text)
        self.assertIn("~", day_text)

        yt_path = self.root / "out" / "youtube_description.txt"
        storyboard.write_youtube_description(plan, out_path=yt_path, film=self.film)
        yt_text = yt_path.read_text(encoding="utf-8")
        self.assertIn("Northern Trail Documentary — Custom intro line from film.json.", yt_text)
        self.assertIn("00:00 Intro", yt_text)
        day1_ts = storyboard.fmt_mmss_int(plan.unit_starts[1]["tl_start"])
        self.assertIn(f"{day1_ts} Day 1: North Camp → River Bend", yt_text)
        self.assertIn("CC-BY 4.0", yt_text)
        self.assertIn("Intro Theme", yt_text)
        self.assertIn("Finale Theme", yt_text)

    # ------------------------------------------------------------------
    # 4. Stage 3 audio filtergraph invariants
    # ------------------------------------------------------------------

    def test_stage3_filtergraph_denoise_blend_partial_scope_and_outro_swell(self) -> None:
        full_plan = compiler.compile_plan(
            self.film, self.units, self.library, "full", save=False
        )
        day_plan = compiler.compile_plan(
            self.film, self.units, self.library, "day", "day01", save=False
        )

        seg_open_dur = full_plan.segments[0].dur_s
        c1_day = next(c for c in day_plan.music_cues if c.id == "cue_1_intro")
        c2_day = next(c for c in day_plan.music_cues if c.id == "cue_2_finale")
        self.assertTrue(c1_day.clipped_start)
        self.assertFalse(c1_day.clipped_end)
        self.assertAlmostEqual(c1_day.start_offset_s, 5.0 + seg_open_dur, places=6)
        self.assertFalse(c2_day.clipped_start)
        self.assertTrue(c2_day.clipped_end)
        self.assertFalse(c2_day.outro_in_scope)

        fc_day = audio_engine.build_stage3_filtergraph(day_plan)
        fc_full = audio_engine.build_stage3_filtergraph(full_plan)
        fc_nomus = audio_engine.build_stage3_filtergraph(day_plan, no_music=True)
        fc_fast = audio_engine.build_stage3_filtergraph(day_plan, fast_audio=True)

        for fc in (fc_day, fc_full, fc_nomus):
            chains = [c.strip() for c in fc.split(";\n") if c.strip()]
            stem_b_lines = [c for c in chains if c.endswith("[stem_b]")]
            self.assertEqual(len(stem_b_lines), 1)
            self.assertTrue(stem_b_lines[0].startswith("[1:a]"))
            self.assertNotIn("arnndn", fc)

            # stem_a = dry stem (input 0) blended with its denoised copy (the last input).
            stem_a_lines = [c for c in chains if c.endswith("[stem_a]")]
            self.assertEqual(len(stem_a_lines), 1)
            self.assertTrue(stem_a_lines[0].startswith("[a_dry][a_wet]amix=inputs=2"))
            dry_lines = [c for c in chains if c.endswith("[a_dry]")]
            wet_lines = [c for c in chains if c.endswith("[a_wet]")]
            self.assertEqual((len(dry_lines), len(wet_lines)), (1, 1))
            self.assertTrue(dry_lines[0].startswith("[0:a]"))
            n_cues = sum(1 for c in chains if re.search(r"\[mc\d+\]$", c))
            self.assertTrue(wet_lines[0].startswith(f"[{2 + n_cues}:a]"))

        # Two music cues in scope: the blend follows the music envelope between the two mixes.
        self.assertIn("[4:a]", fc_day)
        self.assertIn("volume='0.4500+0.2700*(", fc_day)
        self.assertIn("volume='1-(0.4500+0.2700*(", fc_day)
        # No music: a constant blend, with the denoised copy as input 2.
        self.assertIn("[0:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,volume=0.5500[a_dry]", fc_nomus)
        self.assertIn("[2:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,volume=0.4500[a_wet]", fc_nomus)
        # --fast-audio: no denoised input at all.
        self.assertNotIn("[a_wet]", fc_fast)
        self.assertNotIn("[4:a]", fc_fast)

        mc0_day = next(ln for ln in fc_day.splitlines() if "[mc0]" in ln)
        mc1_day = next(ln for ln in fc_day.splitlines() if "[mc1]" in ln)
        self.assertIn("afade=t=in:st=0:d=0.2500", mc0_day)
        self.assertIn("afade=t=out:", mc0_day)
        self.assertIn(":d=3.5000", mc0_day)
        self.assertIn("afade=t=in:st=0:d=2.0000", mc1_day)
        self.assertIn(":d=0.2500", mc1_day)

        mc1_full = next(ln for ln in fc_full.splitlines() if "[mc1]" in ln)
        outro_lin = audio_engine._db_to_lin(-2.0)
        base_lin = audio_engine._db_to_lin(-5.5)
        swell_coeff = f"({outro_lin - base_lin:.4f})"
        self.assertNotIn(swell_coeff, mc1_day)
        self.assertIn(swell_coeff, mc1_full)

        hud = video_engine._preview_hud_filters(day_plan.segments[0])
        self.assertGreaterEqual(len(hud), 2)

    # ------------------------------------------------------------------
    # 5. Validator rules
    # ------------------------------------------------------------------

    def test_validator_accepts_valid_split_edits_and_rejects_violations(self) -> None:
        ok_report = self._validate_in_tmp(self.film, self.units, self.library, probe_music=False)
        self.assertTrue(ok_report.ok, msg=f"Unexpected errors: {ok_report.errors}")

        units_overlap = [
            models.UnitTimeline(
                unit_id="u1",
                kind="day",
                day_number=1,
                segments=[
                    models.Segment(
                        id="s1",
                        title="Overlap test",
                        beats=[
                            models.Beat(id="b1", type="a_roll", clip="c001", in_s=0.0, out_s=4.0),
                            models.Beat(
                                id="b2", type="a_roll", clip="c001", in_s=6.0, out_s=10.0, j_cut_s=1.0
                            ),
                        ],
                    )
                ],
            )
        ]
        rep_ov = self._validate_in_tmp(
            replace(self.film, units=["u1.json"], music_cues=[]),
            units_overlap,
            self.library,
        )
        self.assertFalse(rep_ov.ok)
        self.assertTrue(any("speech overlap" in e for e in rep_ov.errors))

        units_overlap[0].segments[0].beats[1].allow_speech_overlap = True
        rep_ov_ok = self._validate_in_tmp(
            replace(self.film, units=["u1.json"], music_cues=[]),
            units_overlap,
            self.library,
        )
        self.assertTrue(rep_ov_ok.ok, msg=f"Unexpected errors: {rep_ov_ok.errors}")

        units_slow_overrun = [
            models.UnitTimeline(
                unit_id="u_slow",
                kind="day",
                day_number=1,
                segments=[
                    models.Segment(
                        id="s_slow",
                        title="Slowmo overrun",
                        beats=[
                            models.Beat(
                                id="b_beat_ov",
                                type="b_roll",
                                clip="c003",
                                in_s=10.0,
                                out_s=14.0,
                                speed=0.5,
                            ),
                            models.Beat(
                                id="b_cw_ov",
                                type="a_roll",
                                clip="c001",
                                in_s=0.0,
                                out_s=5.0,
                                cutaways=[
                                    models.Cutaway(at=0.5, dur=4.0, clip="c003", in_s=12.0, speed=0.5)
                                ],
                            ),
                        ],
                    )
                ],
            )
        ]
        rep_slow = self._validate_in_tmp(
            replace(self.film, units=["u_slow.json"], music_cues=[]),
            units_slow_overrun,
            self.library,
        )
        self.assertFalse(rep_slow.ok)
        self.assertTrue(any("slow-mo 1.0x audio overrun" in e for e in rep_slow.errors))
        self.assertTrue(any("cutaway 1.0x audio overrun" in e for e in rep_slow.errors))

        units_cross = [
            models.UnitTimeline(
                unit_id="u_cross",
                kind="day",
                day_number=1,
                segments=[
                    models.Segment(
                        id="s_cross",
                        title="Cross seg",
                        beats=[
                            models.Beat(
                                id="b_j",
                                type="a_roll",
                                clip="c001",
                                in_s=2.0,
                                out_s=5.0,
                                j_cut_s=1.0,
                                l_cut_s=1.0,
                            )
                        ],
                    )
                ],
            )
        ]
        rep_cross = self._validate_in_tmp(
            replace(self.film, units=["u_cross.json"], music_cues=[]),
            units_cross,
            self.library,
        )
        self.assertFalse(rep_cross.ok)
        self.assertTrue(any("j_cut_s crosses segment start boundary" in e for e in rep_cross.errors))
        self.assertTrue(any("l_cut_s crosses segment end boundary" in e for e in rep_cross.errors))

        bad_music_film = replace(
            self.film,
            music_cues=[
                models.MusicCue(
                    id="cue_inv",
                    label="Inverted",
                    file="assets/music/cue1_intro.mp3",
                    credit="Test",
                    start_anchor=models.MusicAnchor(segment="seg_d1_a", beat="b4", edge="end"),
                    end_anchor=models.MusicAnchor(segment="seg_d1_a", beat="b1", edge="start"),
                ),
                models.MusicCue(
                    id="cue_over",
                    label="Overrun",
                    file="assets/music/cue1_intro.mp3",
                    credit="Test",
                    start_anchor=models.MusicAnchor(segment="seg_open", beat="b_open", edge="start"),
                    end_anchor=models.MusicAnchor(segment="seg_outro", beat="b8", edge="end"),
                    start_offset_s=10.0,
                ),
            ],
        )
        with patch.object(validator, "probe_audio_duration", return_value=12.0):
            rep_mus = self._validate_in_tmp(bad_music_film, self.units, self.library, probe_music=True)
        self.assertFalse(rep_mus.ok)
        self.assertTrue(any("inverted or zero-length cue" in e for e in rep_mus.errors))
        self.assertTrue(any("cue exceeds probed track duration" in e for e in rep_mus.errors))

    # ------------------------------------------------------------------
    # 6. Silent-scope audio master fallback (input_i == "-inf")
    # ------------------------------------------------------------------

    def test_silent_scope_audio_master_skips_pass2_loudnorm(self) -> None:
        plan = compiler.compile_plan(
            self.film, self.units, self.library, "segment", "seg_d1_b", save=False
        )
        stem_a = self.root / "stem_a.flac"
        stem_b = self.root / "stem_b.flac"
        stem_a.write_bytes(b"fLaC-stub-a")
        stem_b.write_bytes(b"fLaC-stub-b")
        out_m4a = self.root / "out" / "silent_master.m4a"

        calls: list[list[str]] = []

        def fake_run(cmd: list[str], capture_output: bool = False, text: bool = False):
            calls.append(list(cmd))
            cmd_str = " ".join(cmd)
            if "linear=true" in cmd_str or "measured_I=" in cmd_str:
                raise AssertionError(f"Pass-2 loudnorm must NOT run on silent scope: {cmd_str}")
            if "print_format=json" in cmd_str:
                stderr = json.dumps(
                    {
                        "input_i": "-inf",
                        "input_tp": "-inf",
                        "input_lra": "0.00",
                        "input_thresh": "-70.00",
                        "target_offset": "0.00",
                    }
                )
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=stderr)
            Path(cmd[-1]).write_bytes(b"stub-output")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with (
            patch.object(audio_engine, "denoise_stem_a", side_effect=lambda sa, n: sa),
            patch.object(audio_engine.subprocess, "run", side_effect=fake_run),
        ):
            res_path, meta = audio_engine.build_scope_audio_master(
                plan,
                [(stem_a, stem_b)],
                out_m4a,
                fast_preview=False,
                no_music=True,
            )

        self.assertEqual(res_path, out_m4a)
        self.assertTrue(out_m4a.is_file())
        self.assertTrue(meta["silent"])
        self.assertEqual(meta["mode"], "silent")
        self.assertEqual(meta["input_i"], "-inf")
        self.assertEqual(len(calls), 3)

    def test_denoise_stem_a_cache_name_and_missing_binary(self) -> None:
        stem_a = self.root / "seg_x_0123456789_a.flac"
        stem_a.write_bytes(b"fLaC" + b"\0" * 2000)
        wet = stem_a.with_name("seg_x_0123456789_a_dfn3.flac")

        with patch.object(paths, "DEEP_FILTER_BIN", self.root / "no-such-deep-filter"):
            with self.assertRaises(FileNotFoundError) as ctx:
                audio_engine.denoise_stem_a(stem_a, 48000)
            self.assertIn("--fast-audio", str(ctx.exception))

            # A cached denoised stem is returned without running anything.
            wet.write_bytes(b"fLaC" + b"\0" * 2000)
            with patch.object(
                audio_engine.subprocess, "run", side_effect=AssertionError("must not run")
            ):
                self.assertEqual(audio_engine.denoise_stem_a(stem_a, 48000), wet)

    # ------------------------------------------------------------------
    # 7. models.py round-trip & align_source_subs verified preservation
    # ------------------------------------------------------------------

    def test_models_round_trip_and_backwards_compatible_film_json(self) -> None:
        tech_path = str(self.root / "lib" / "technical.json")
        ed_path = str(self.root / "lib" / "editorial.json")
        sub_path = str(self.root / "lib" / "subtitles_source.json")
        unit_path = str(self.root / "days" / "day01.json")
        film_path = str(self.root / "film.json")
        plan_path = str(self.root / "plans" / "full.json")

        technical, editorial, subs = self.library
        editorial_with_nulls = dict(editorial)
        editorial_with_nulls["c001"] = models.EditorialClip(
            day_num=1,
            role="a_roll",
            rating=5,
            crop=None,
            landmark_hint=None,
            lens_issues=[models.LensIssue(in_s=0.5, out_s=1.2, kind="raindrop")],
            best_windows=[models.BestWindow(in_s=1.0, out_s=6.0, kind="speech", note="clean")],
        )

        models.save_technical(technical, tech_path)
        models.save_editorial(editorial_with_nulls, ed_path)
        models.save_subtitles_source(subs, sub_path)
        self.assertEqual(models.load_technical(tech_path), technical)
        self.assertEqual(models.load_editorial(ed_path), editorial_with_nulls)
        self.assertEqual(models.load_subtitles_source(sub_path), subs)

        raw_ed = json.loads(Path(ed_path).read_text(encoding="utf-8"))
        raw_ed["clips"]["c002"]["best_windows"] = None
        Path(ed_path).write_text(json.dumps(raw_ed), encoding="utf-8")
        self.assertEqual(models.load_editorial(ed_path)["c002"].best_windows, [])

        unit_nulls = replace(
            self.units[1],
            segments=[
                replace(
                    self.units[1].segments[0],
                    beats=[
                        replace(
                            self.units[1].segments[0].beats[0],
                            audio_gain_db=None,
                            subtitle_ids=None,
                            cutaways=[
                                models.Cutaway(at=0.5, dur="full", clip="c003", ambience_db=None)
                            ],
                        )
                    ],
                )
            ],
        )
        models.save_unit(unit_nulls, unit_path)
        self.assertEqual(models.load_unit(unit_path), unit_nulls)

        # FilmManifest with all extended fields round-trips cleanly
        film_with_thumb = replace(
            self.film,
            thumbnail={
                "source": "footage/still.jpg",
                "title": "NORTHERN TRAIL",
                "subtitle": "3 DAYS",
                "crop_y_frac": 0.45,
            },
        )
        models.save_film(film_with_thumb, film_path)
        self.assertEqual(models.load_film(film_path), film_with_thumb)

        # Backwards compatibility: minimal legacy film.json without new keys still loads
        legacy_path = self.root / "legacy_film.json"
        legacy_payload = {
            "schema_version": 1,
            "project": "Legacy Trip 2025",
            "delivery": {
                "width": 1920,
                "height": 1080,
                "fps": "30000/1001",
                "target_lufs": -14.0,
                "max_tp_db": -1.0,
            },
            "target_runtime_min": [20.0, 30.0],
            "units": ["days/01_day1.json"],
            "music_cues": [],
        }
        legacy_path.write_text(json.dumps(legacy_payload), encoding="utf-8")
        legacy_film = models.load_film(legacy_path)
        self.assertEqual(legacy_film.project, "Legacy Trip 2025")
        self.assertEqual(legacy_film.resolved_output_slug(), "Legacy_Trip_2025")
        self.assertEqual(legacy_film.language, "fi")
        self.assertEqual(legacy_film.whisper_prompt, "")
        self.assertEqual(legacy_film.youtube_intro, [])
        self.assertIsNone(legacy_film.thumbnail)

        plan = compiler.compile_plan(
            self.film, self.units, self.library, "full", save=False
        )
        subtitle_engine.project_plan_subtitles(plan, subs)
        models.save_compiled_plan(plan, plan_path)
        loaded_plan = models.load_compiled_plan(plan_path)
        self.assertEqual(loaded_plan, plan)
        self.assertIsNone(loaded_plan.scope_value)

    def test_align_cues_to_words_preserves_verified_untouched(self) -> None:
        v1 = models.SourceSubtitleCue(
            cue_id="c010_01",
            src_in=1.000,
            src_out=3.500,
            fi="Varmistettu teksti pysyy koskemattomana.",
            en="Verified text stays untouched.",
            status="verified",
            check=False,
            whisper_raw="orig_raw",
        )
        v2 = models.SourceSubtitleCue(
            cue_id="c010_03",
            src_in=8.000,
            src_out=10.000,
            fi="Toinen varmistettu rivi.",
            en="Second verified line.",
            status="verified",
            check=False,
            whisper_raw="",
        )
        draft = models.SourceSubtitleCue(
            cue_id="c010_02",
            src_in=4.0,
            src_out=6.0,
            fi="Matka jatkuu kohti huippua",
            en="",
            status="draft_small",
            check=True,
            whisper_raw="matka jatkuu kohti huippua",
        )
        words = [
            ("varmistettu", "totally", 1.2, 1.8),
            ("different", "words", 2.0, 2.8),
            ("matka", "Matka", 4.4, 4.9),
            ("jatkuu", "jatkuu", 4.95, 5.4),
            ("kohti", "kohti", 5.45, 5.8),
            ("huippua", "huippua.", 5.85, 6.4),
            ("uusi", "Uusi", 11.0, 11.4),
            ("lause", "lause.", 11.5, 12.1),
        ]

        aligned = align_source_subs.align_cues_to_words(
            [v1, draft, v2], words, clip_dur=15.0, clip_id="c010"
        )

        by_id = {c.cue_id: c for c in aligned}
        self.assertEqual(by_id["c010_01"], v1)
        self.assertEqual(by_id["c010_03"], v2)

        non_verified = [c for c in aligned if c.status != "verified"]
        self.assertGreaterEqual(len(non_verified), 2)
        for c in non_verified:
            self.assertEqual(c.status, "aligned")
            self.assertTrue(c.check)
            for vc in (v1, v2):
                self.assertFalse(
                    c.src_in < vc.src_out + align_source_subs.MIN_CUE_GAP_S - 1e-6
                    and c.src_out > vc.src_in - align_source_subs.MIN_CUE_GAP_S + 1e-6
                )

    # ------------------------------------------------------------------
    # 8. Generalized paths, --no-burn-subs, titles, ingest & audit checks
    # ------------------------------------------------------------------

    def test_paths_resolve_raw_media_root_and_titles_generalization(self) -> None:
        with patch.dict(os.environ, {"VIDEO_RAW_MEDIA_ROOT": str(self.root / "env_raw")}):
            self.assertEqual(paths.resolve_raw_media_root(), self.root / "env_raw")
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VIDEO_RAW_MEDIA_ROOT", None)
            self.assertEqual(
                paths.resolve_raw_media_root(str(self.root / "footage")),
                self.root / "footage",
            )
            self.assertEqual(paths.resolve_raw_media_root(None), paths.PROJECT_DIR / "footage")

        # Graceful skip when film.thumbnail is None
        self.assertIsNone(titles_engine.build_youtube_thumbnail(film=self.film))

        # Outro variables collected cleanly from outro_card beat
        jobs = titles_engine.collect_title_jobs(self.units)
        outro_job = next(j for j in jobs if j["kind"] == "outro_card")
        self.assertEqual(outro_job["vars"]["title"], "NORTHERN TRAIL")
        self.assertEqual(outro_job["vars"]["route"], "North Camp → River Bend")
        self.assertEqual(outro_job["vars"]["credit_line"], "Filmed by Test Crew")
        self.assertEqual(outro_job["vars"]["music_lines"], "Music by Artist")
        self.assertEqual(outro_job["vars"]["duration"], 4)

    def test_no_burn_subs_outputs_and_soft_subtitle_mux(self) -> None:
        plan = compiler.compile_plan(
            self.film, self.units, self.library, "full", save=False
        )
        out_burn = build_cli._scope_output_paths("final", plan, film=self.film, burn_subs=True)
        out_nosubs = build_cli._scope_output_paths("final", plan, film=self.film, burn_subs=False)
        self.assertEqual(out_burn["mp4"].name, "northern_trail_1080p.mp4")
        self.assertEqual(out_nosubs["mp4"].name, "northern_trail_1080p_nosubs.mp4")
        self.assertEqual(out_nosubs["fi_srt"].name, "northern_trail_fi.srt")
        self.assertEqual(out_nosubs["en_srt"].name, "northern_trail_en.srt")

        # Primary SRT name and soft-track tag follow film.json 'language'
        sv_film = replace(self.film, language="sv")
        out_sv = build_cli._scope_output_paths("final", plan, film=sv_film, burn_subs=False)
        self.assertEqual(out_sv["fi_srt"].name, "northern_trail_sv.srt")
        en_film = replace(self.film, language="en")
        out_en = build_cli._scope_output_paths("final", plan, film=en_film, burn_subs=False)
        self.assertNotEqual(out_en["fi_srt"], out_en["en_srt"])
        self.assertEqual(video_engine._subtitle_track_tag("sv"), ("swe", "Swedish"))
        self.assertEqual(video_engine._subtitle_track_tag("xx")[0], "und")

        # Verify mux_scope maps both FI and EN mov_text streams when fi_srt + en_srt are provided
        seg_mp4s = []
        for idx, _ in enumerate(plan.segments):
            p = self.root / f"seg_{idx}.mp4"
            p.write_bytes(b"mp4-stub")
            seg_mp4s.append(p)
        audio_m4a = self.root / "master.m4a"
        audio_m4a.write_bytes(b"m4a-stub")
        fi_srt = self.root / "fi.srt"
        en_srt = self.root / "en.srt"
        fi_srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nHei\n", encoding="utf-8")
        en_srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nHi\n", encoding="utf-8")

        captured_cmds: list[list[str]] = []

        def fake_mux(cmd: list[str], capture_output: bool = False, text: bool = False):
            captured_cmds.append(list(cmd))
            Path(cmd[-1]).write_bytes(b"muxed-stub")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with patch.object(video_engine.subprocess, "run", side_effect=fake_mux):
            video_engine.mux_scope(
                plan, seg_mp4s, audio_m4a, en_srt, self.root / "out.mp4", fi_srt=fi_srt
            )
        self.assertEqual(len(captured_cmds), 1)
        cmd_str = " ".join(captured_cmds[0])
        self.assertIn("-c:s mov_text", cmd_str)
        self.assertIn("language=fin", cmd_str)
        self.assertIn("language=eng", cmd_str)

    def test_ingest_footage_and_audit_audio_core_logic(self) -> None:
        # Camera rules and detection
        rules = ingest_footage.parse_camera_rules(["CAMX_=ACTION,HERO=GOPRO"])
        self.assertEqual(
            ingest_footage.detect_camera("CAMX_001.mp4", "CAMX_001.mp4", custom_rules=rules),
            "ACTION",
        )
        self.assertEqual(
            ingest_footage.detect_camera("DJI_20250101_101500.MP4", "DJI_20250101_101500.MP4"),
            "OSMO",
        )
        self.assertEqual(
            ingest_footage.detect_camera("20250101_101500.mp4", "20250101_101500.mp4", is_hlg=True),
            "PHONE",
        )
        self.assertEqual(
            ingest_footage.detect_camera("GX010123.MP4", "GX010123.MP4"),
            "GOPRO",
        )

        # CLI parsers construct cleanly across all top-level scripts
        self.assertIsNotNone(ingest_footage.build_arg_parser())
        self.assertIsNotNone(audit_audio.build_arg_parser())
        self.assertIsNotNone(build_cli.build_parser())
        self.assertIsNotNone(stabilize_gyroflow.build_parser())
        self.assertIsNotNone(vet_clips.build_arg_parser())
        self.assertIsNotNone(align_source_subs.build_arg_parser())
        self.assertTrue(callable(render_titles.main))

        # Audit timeline + acoustic RMS jump / loud b_roll detection on synthetic numpy waveform
        plan = compiler.compile_plan(
            self.film, self.units, self.library, "day", "day01", save=False
        )
        subtitle_engine.project_plan_subtitles(plan, self.library[2])
        tl_findings = audit_audio.audit_timeline(plan, self.units, self.library[2])
        self.assertIn("jl_overhang_without_speech", tl_findings)

        sr = audit_audio.AUDIT_SR
        n_samples = int(round((plan.total_dur_s + 1.0) * sr))
        wav = np.full(n_samples, 0.01, dtype=np.float32)  # -40 dBFS baseline
        # Inject a loud jump right after beat b1 (at ~5.0s)
        cut_idx = int(round(plan.segments[0].video_edl[1].tl_local_start * sr))
        wav[cut_idx : cut_idx + sr] = 0.5  # -6 dBFS -> +34 dB jump
        ac_findings = audit_audio.audit_mp4_acoustics(
            plan, wav, sr=sr, jump_db=9.0, loud_broll_db=-18.0
        )
        self.assertTrue(len(ac_findings["cut_rms_jumps"]) >= 1)

    # ------------------------------------------------------------------
    # Delivery frame rate
    # ------------------------------------------------------------------
    def test_delivery_fps_parsing_and_derived_constants(self) -> None:
        for raw, expected in (
            ("25", "25"),
            (25, "25"),
            (25.0, "25"),
            ("30000/1001", "30000/1001"),
            ("29.97", "30000/1001"),
            (23.976, "24000/1001"),
        ):
            self.assertEqual(str(paths.parse_fps(raw)), expected)
        for bad in ("", "abc", "0", "25/0", "-25", "1000"):
            with self.assertRaises(ValueError):
                paths.parse_fps(bad)
        with self.assertRaisesRegex(ValueError, "delivery.fps"):
            models._delivery_from_dict(
                {"width": 1920, "height": 1080, "fps": "abc", "target_lufs": -14, "max_tp_db": -1},
                Path("film.json"),
                "delivery",
            )

        # The constants are computed at import, so each rate needs a fresh interpreter.
        code = (
            "from v2 import paths, media, video_engine as v;"
            "print(paths.FPS_STR, v.TIMESCALE, v.FRAME_PTS_STEP, paths.H264_LEVEL,"
            " paths.X264_PARAMS.split(':scenecut')[0])"
        )
        for fps, expected in (
            (None, "30000/1001 30000 1001 4.1 keyint=60:min-keyint=30"),
            ("25", "25 25000 1000 4.1 keyint=50:min-keyint=25"),
            ("50", "50 50000 1000 4.2 keyint=100:min-keyint=50"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                project = Path(tmp) / "project"
                shutil.copytree(
                    SCRIPTS_DIR,
                    project / "scripts",
                    ignore=shutil.ignore_patterns("__pycache__"),
                )
                if fps is not None:
                    (project / "film.json").write_text(json.dumps({"delivery": {"fps": fps}}))
                out = subprocess.run(
                    [sys.executable, "-B", "-c", code],
                    cwd=project / "scripts",
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout.strip()
            self.assertEqual(out, expected)

    def test_frame_rate_is_part_of_the_cache_keys(self) -> None:
        plan = compiler.compile_plan(
            self.film, self.units, self.library, "day", "day01", save=False
        )
        sl = plan.segments[0].video_edl[0]
        before = media.video_slice_hash(sl, "720p")
        with patch.object(paths, "FPS_STR", "25"):
            self.assertNotEqual(media.video_slice_hash(sl, "720p"), before)

    # ------------------------------------------------------------------
    # Seam fixture
    # ------------------------------------------------------------------
    def test_seam_fixture_skips_clips_without_usable_sound(self) -> None:
        eligible = [
            cid
            for cid, c in sorted(self.library[0].items(), key=lambda kv: kv[1].idx)
            if c.src_dur >= 3.0
        ]
        self.assertGreaterEqual(len(eligible), 3)
        silent = self.library[0][eligible[0]].filename

        def fixture_clips(sound_ok) -> tuple[list[str], bool]:
            with patch.object(build_cli, "_seam_sound_ok", side_effect=sound_ok):
                _, units, checkable = build_cli._build_seam_fixture(self.library)
            clips = [b.clip for u in units for seg in u.segments for b in seg.beats if b.clip]
            return list(dict.fromkeys(clips)), checkable

        clips, checkable = fixture_clips(lambda src: src.name != silent)
        self.assertEqual(clips, eligible[1:3])
        self.assertTrue(checkable)

        clips, checkable = fixture_clips(lambda src: False)
        self.assertEqual(clips, eligible[:2])
        self.assertFalse(checkable)

    # ------------------------------------------------------------------
    # Re-ingest
    # ------------------------------------------------------------------
    def _ingest(self, root: Path, files: dict[str, tuple[str, str]], *extra: str) -> int:
        """Run ingest over stub files. `files` maps rel_path to (date, tod)."""
        raw = root / "raw"
        shutil.rmtree(raw, ignore_errors=True)
        for rel in files:
            (raw / rel).parent.mkdir(parents=True, exist_ok=True)
            (raw / rel).write_bytes(b"stub")

        def probe(path: Path) -> dict:
            date, tod = files[path.relative_to(raw).as_posix()]
            return {
                "date": date,
                "tod": tod,
                "width": 1920,
                "height": 1080,
                "fps": "25/1",
                "color_transfer": "bt709",
                "is_hlg": False,
                "src_dur": 10.0,
                "has_audio": True,
                "encoder": "",
            }

        with (
            patch.object(ingest_footage, "probe_video_file", side_effect=probe),
            patch.object(paths, "TECHNICAL_JSON", root / "technical.json"),
            patch.object(paths, "EDITORIAL_JSON", root / "editorial.json"),
            patch.object(paths, "SUBTITLES_SOURCE_JSON", root / "subtitles_source.json"),
            patch.object(paths, "SELECTS_JSON", root / "selects.json"),
            patch.object(paths, "ensure_dirs"),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            return ingest_footage.main(["--raw-dir", str(raw), *extra])

    def test_reingest_keeps_clip_ids_and_their_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tech_json = root / "technical.json"
            ed_json = root / "editorial.json"
            subs_json = root / "subtitles_source.json"
            b, c = {"B.mp4": ("20250102", "100000")}, {"C.mp4": ("20250103", "100000")}
            self.assertEqual(self._ingest(root, {**b, **c}), 0)

            editorial = models.load_editorial(ed_json)
            editorial["c001"].role = "discard"
            editorial["c002"].role = "a_roll"
            models.save_editorial(editorial, ed_json)
            cue = models.SourceSubtitleCue(
                cue_id="c002_01", src_in=1.0, src_out=2.0, fi="Moi", en="Hi", status="verified"
            )
            models.save_subtitles_source({"c002": [cue]}, subs_json)

            # An earlier file takes a new id, and every known clip keeps its own data.
            new = {"A.mp4": ("20250101", "100000")}
            self.assertEqual(self._ingest(root, {**new, **b, **c}), 0)
            tech = models.load_technical(tech_json)
            editorial = models.load_editorial(ed_json)
            self.assertEqual(
                {cid: (t.rel_path, t.idx) for cid, t in tech.items()},
                {"c003": ("A.mp4", 1), "c001": ("B.mp4", 2), "c002": ("C.mp4", 3)},
            )
            self.assertEqual(
                {cid: (e.role, e.day_num) for cid, e in editorial.items()},
                {"c003": ("b_roll", 1), "c001": ("discard", 2), "c002": ("a_roll", 3)},
            )
            self.assertEqual(list(models.load_subtitles_source(subs_json)), ["c002"])

            # A missing file keeps its entry; a moved file keeps its id.
            moved = {"cam/C.mp4": ("20250103", "100000")}
            self.assertEqual(self._ingest(root, {**new, **moved}), 0)
            tech = models.load_technical(tech_json)
            self.assertEqual(tech["c002"].rel_path, "cam/C.mp4")
            self.assertEqual(tech["c001"].rel_path, "B.mp4")
            self.assertEqual(models.load_editorial(ed_json)["c001"].role, "discard")

            # --force resets the edits and drops missing clips, but keeps the ids.
            self.assertEqual(self._ingest(root, {**new, **moved}, "--force"), 0)
            tech = models.load_technical(tech_json)
            self.assertEqual({k: t.rel_path for k, t in tech.items()}, {"c003": "A.mp4", "c002": "cam/C.mp4"})
            self.assertEqual(models.load_editorial(ed_json)["c002"].role, "b_roll")

            # Without technical.json the other two files cannot be matched to footage.
            tech_json.unlink()
            self.assertEqual(self._ingest(root, new), 1)
            ed_json.unlink()
            subs_json.unlink()
            models.save_selects({"c002": []}, root / "selects.json")
            self.assertEqual(self._ingest(root, new), 1)

    def test_same_named_new_files_do_not_take_over_a_missing_clip(self) -> None:
        clip = models.TechnicalClip(
            idx=1, filename="A.mp4", rel_path="old/A.mp4", date="20250101", tod="100000",
            cam="CAM", width=1920, height=1080, fps="25/1", color_transfer="bt709",
            is_hlg=False, src_dur=10.0, has_speech_raw=False,
        )  # fmt: skip
        match = ingest_footage.match_existing_clips
        self.assertEqual(match([("x/A.mp4", 10.0)], {"c001": clip}), {"x/A.mp4": "c001"})
        self.assertEqual(match([("x/A.mp4", 12.0)], {"c001": clip}), {})
        self.assertEqual(match([("x/A.mp4", 10.0), ("y/A.mp4", 10.0)], {"c001": clip}), {})

    def test_ingest_prefers_quicktime_recording_date(self) -> None:
        info = {
            "format": {
                "duration": "10.0",
                "tags": {
                    "creation_time": "2024-06-04T18:00:00.000000Z",
                    "com.apple.quicktime.creationdate": "2024-06-01T09:30:15+0200",
                },
            },
            "streams": [
                {
                    "codec_type": "video",
                    "width": 1920,
                    "height": 1080,
                    "avg_frame_rate": "25/1",
                    "r_frame_rate": "25/1",
                    "duration": "10.0",
                }
            ],
        }
        done = subprocess.CompletedProcess([], 0, stdout=json.dumps(info), stderr="")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "clip.mov"
            src.write_bytes(b"stub")
            with patch.object(ingest_footage.subprocess, "run", return_value=done):
                meta = ingest_footage.probe_video_file(src)
        self.assertEqual((meta["date"], meta["tod"]), ("20240601", "093015"))

    # ------------------------------------------------------------------
    # Clip review: the sections marked by the user
    # ------------------------------------------------------------------
    def test_validator_warns_outside_marked_sections(self) -> None:
        film, units, library = self.film, self.units, self.library
        ctx, beat = next(
            (f"/{seg.id}/{b.id}:", b)
            for u in units
            for seg in u.segments
            for b in seg.beats
            if b.type == "b_roll" and b.clip
        )
        cid, start, end = beat.clip, beat.in_s, beat.out_s
        middle = (start + end) / 2

        def warnings(*sections: tuple[float, float]) -> list[str]:
            selects = {cid: [models.ClipSection(a, b) for a, b in sections]}
            report = self._validate_in_tmp(film, units, library, selects=selects)
            self.assertTrue(report.ok)
            return [w for w in report.warnings if "the user marked" in w and ctx in w]

        self.assertEqual(warnings((start, end)), [])
        # Sections that touch count as one, whatever their order.
        self.assertEqual(warnings((middle, end), (start, middle)), [])
        self.assertIn("goes outside", warnings((start, middle))[0])
        self.assertIn("goes outside", warnings((middle, end))[0])
        self.assertIn("nothing to use", warnings()[0])
        report = self._validate_in_tmp(film, units, library, selects={})
        self.assertFalse([w for w in report.warnings if "the user marked" in w])

    def _choose(self, film_path: Path, *argv: str, answers: tuple = ()) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with (
            patch.object(paths, "FILM_JSON", film_path),
            patch("builtins.input", side_effect=list(answers) or EOFError),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            return choose_style.main(list(argv)), out.getvalue(), err.getvalue()

    def test_choose_style_changes_only_the_choice_in_film_json(self) -> None:
        film_path = self.root / "choice" / "film.json"
        film_path.parent.mkdir()
        example = json.loads((SCRIPTS_DIR.parent / "film.json.example").read_text(encoding="utf-8"))
        example["my_own_key"] = "kept"
        film_path.write_text(json.dumps(example), encoding="utf-8")

        def saved() -> dict:
            return json.loads(film_path.read_text(encoding="utf-8"))

        code, out, _ = self._choose(film_path, "--style", "action", "--target", "highlight")
        self.assertEqual(code, 0)
        self.assertIn("STYLE: Action cut", out)
        want = {**example, "style": "action", "target": "highlight", "target_runtime_min": [2.0, 5.0]}
        self.assertEqual(saved(), want)
        film = models.load_film(film_path)
        self.assertEqual((film.style, film.target), ("action", "highlight"))
        self.assertEqual(models.FilmManifest.from_dict(film.to_dict()), film)

        # A new style alone, or the same target again, keeps a length set by hand.
        film_path.write_text(json.dumps({**want, "target_runtime_min": [3.0, 4.0]}), encoding="utf-8")
        self.assertEqual(self._choose(film_path, "--style", "portrait")[0], 0)
        self.assertEqual(saved()["target_runtime_min"], [3.0, 4.0])
        code, _, _ = self._choose(film_path, answers=("99", "behind_the_scenes", ""))
        self.assertEqual(code, 0)
        self.assertEqual(saved()["style"], "behind_the_scenes")
        self.assertEqual(saved()["target_runtime_min"], [3.0, 4.0])

        # A wrong id and an interrupted question change nothing.
        before = film_path.read_bytes()
        code, _, err = self._choose(film_path, "--style", "nope")
        self.assertEqual(code, 1)
        self.assertIn("trip_doc", err)
        self.assertEqual(self._choose(film_path, answers=("1", EOFError))[0], 1)
        self.assertEqual(film_path.read_bytes(), before)
        code, _, err = self._choose(film_path.with_name("none.json"), "--style", "action")
        self.assertEqual(code, 1)
        self.assertIn("none.json", err)

    def test_vertical_target_sets_the_delivery_size(self) -> None:
        film_path = self.root / "shape" / "film.json"
        film_path.parent.mkdir()
        example = json.loads((SCRIPTS_DIR.parent / "film.json.example").read_text(encoding="utf-8"))
        film_path.write_text(json.dumps(example), encoding="utf-8")

        def delivery() -> dict:
            return json.loads(film_path.read_text(encoding="utf-8"))["delivery"]

        with patch.object(paths, "FILM_JSON", film_path):
            self.assertFalse(paths._delivery_vertical())
            code, out, _ = self._choose(film_path, "--target", "reel")
            self.assertEqual(code, 0)
            self.assertTrue(paths._delivery_vertical())
        self.assertIn("delivery size changed from 1920x1080 to 1080x1920", out)
        self.assertIn("Picture: vertical 9:16", out)
        self.assertEqual(delivery(), {**example["delivery"], "width": 1080, "height": 1920})

        # A landscape target sets it back; a size that already has the right shape stays.
        self.assertIn("1080x1920 to 1920x1080", self._choose(film_path, "--target", "teaser")[1])
        self.assertEqual(delivery(), example["delivery"])
        self.assertNotIn("delivery size", self._choose(film_path, "--target", "highlight")[1])

        plan = compiler.compile_plan(self.film, self.units, self.library, "full", save=False)
        lines = styles.check_plan(plan, replace(self.film, target="reel"), styles.load_styles())
        self.assertTrue(any("is vertical, but film.json delivery is 1920x1080" in ln for ln in lines))

    def test_focus_x_round_trip_precedence_and_limits(self) -> None:
        unit_path = self.root / "unit.json"

        def load(raw: list[dict]) -> list[models.UnitTimeline]:
            loaded = []
            for u in raw:
                unit_path.write_text(json.dumps(u), encoding="utf-8")
                loaded.append(models.load_unit(unit_path))
            return loaded

        def dump(parsed: list[models.UnitTimeline]) -> list[dict]:
            return [json.loads(models.save_unit(u, unit_path).read_text(encoding="utf-8")) for u in parsed]

        units = dump(self.units)
        beat = next(
            b for u in units for s in u["segments"] for b in s["beats"] if b["id"] == "b2"
        )
        cutaway = beat["cutaways"][0]
        beat["focus_x"] = 0.2
        loaded = load(units)
        self.assertEqual(dump(loaded), units)
        editorial = dict(self.library[1])
        editorial[cutaway["clip"]] = replace(editorial[cutaway["clip"]], focus_x=0.8)
        library = (self.library[0], editorial, self.library[2])

        plan = compiler.compile_plan(self.film, loaded, library, "full", save=False)
        slices = [sl for seg in plan.segments for sl in seg.video_edl]
        # The shot's own value, then the clip's value, then the centre.
        self.assertEqual(
            {sl.focus_x for sl in slices if sl.beat_id == beat["id"] and sl.clip_id == beat["clip"]}, {0.2}
        )
        self.assertIn(0.8, {sl.focus_x for sl in slices if sl.clip_id == cutaway["clip"]})
        self.assertIn(0.5, {sl.focus_x for sl in slices})
        plan_path = models.save_compiled_plan(plan, self.root / "plan.json")
        self.assertEqual(models.load_compiled_plan(plan_path), plan)

        self.assertFalse([e for e in self._validate_in_tmp(self.film, loaded, library).errors if "focus_x" in e])
        beat["focus_x"], cutaway["focus_x"] = 1.5, -0.1
        editorial[cutaway["clip"]] = replace(editorial[cutaway["clip"]], focus_x=2.0)
        bad = load(units)
        report = self._validate_in_tmp(self.film, bad, library)
        self.assertEqual(len([e for e in report.errors if "focus_x must be between" in e]), 3)
        square = replace(self.film, delivery=replace(self.film.delivery, width=1080, height=1080))
        report = self._validate_in_tmp(square, self.units, self.library)
        self.assertTrue(any("renders as 1920x1080" in w for w in report.warnings))

    def test_vertical_sizes_names_titles_and_subtitles(self) -> None:
        plan = compiler.compile_plan(self.film, self.units, self.library, "full", save=False)
        sl = next(s for seg in plan.segments for s in seg.video_edl if s.clip_id)
        moved = replace(sl, focus_x=0.9)
        self.assertEqual(media.video_slice_hash(sl, "720p"), media.video_slice_hash(moved, "720p"))
        landscape = media.video_slice_hash(sl, "720p")
        self.assertEqual(paths.frame_size("1080p"), (1920, 1080))
        long_line = "This subtitle is much too long for one line of a vertical picture"
        cue = models.ProjectedCue("q1", "b1", "c001", 0.0, 4.0, 0.0, 4.0, fi=long_line, en="")

        with patch.object(paths, "VERTICAL", True):
            self.assertEqual(paths.frame_size("1080p"), (1080, 1920))
            self.assertEqual(paths.frame_size("720p"), (720, 1280))
            self.assertNotEqual(media.video_slice_hash(sl, "720p"), landscape)
            self.assertNotEqual(media.video_slice_hash(sl, "720p"), media.video_slice_hash(moved, "720p"))
            names = build_cli._scope_output_paths("final", plan, film=self.film, burn_subs=True)
            self.assertEqual(names["mp4"].name, "northern_trail_vertical_1080p.mp4")
            self.assertEqual(names["fi_srt"].name, "northern_trail_vertical_fi.srt")
            ass = subtitle_engine.write_segment_ass([cue], self.root / "v.ass").read_text(encoding="utf-8")
            self.assertIn("PlayResY: 1920", ass)
            text = [ln for ln in ass.splitlines() if ln.startswith("Dialogue:")][0].split(",,")[-1]
            text = re.sub(r"\{[^}]*\}", "", text)
            rows = text.split("\\N")
            self.assertTrue(all(len(r) <= subtitle_engine.VERTICAL_WRAP_WIDTH for r in rows), rows)
            self.assertEqual(" ".join(rows), long_line)
            for job in titles_engine.collect_title_jobs(self.units):
                self.assertIn("compositions/vertical/", job["comp"])
                comp = SCRIPTS_DIR.parent / "assets" / "graphics" / job["comp"]
                self.assertIn('data-height="1920"', comp.read_text(encoding="utf-8"))

    def test_style_pace_check(self) -> None:
        book = styles.load_styles()
        for style in book.styles.values():
            self.assertTrue(set(style.suits) <= set(book.targets), style.id)
            self.assertEqual(set(style.texts), set(styles.STYLE_TEXTS), style.id)

        plan = compiler.compile_plan(self.film, self.units, self.library, "full", save=False)
        sl = models.VideoSlice(slice_id="a", beat_id="a", kind="b_roll", clip_id="c1", src_out=2.0, dur_s=2.0)
        edl = [
            sl,
            replace(sl, src_in=2.0, src_out=5.0, dur_s=3.0),  # same shot, runs on
            replace(sl, src_in=9.0, src_out=12.0, dur_s=3.0),  # jump in the same clip
            replace(sl, clip_id="c2", src_in=0.0, src_out=1.0, dur_s=1.0),
            replace(sl, kind="outro_card", clip_id=None, dur_s=20.0),
        ]
        plan = replace(plan, segments=[replace(plan.segments[0], video_edl=edl)])
        self.assertEqual(styles.shot_lengths(plan), [5.0, 3.0, 1.0])

        def check(style: str | None, target: str | None = None) -> list[str]:
            return styles.check_plan(plan, replace(self.film, style=style, target=target), book)

        self.assertIn("fits 'Action cut'", check("action")[0])
        self.assertIn("[WARN]  Pace: 3 shots, median length 3.0s; faster", check("cinematic")[0])
        self.assertEqual(check(None), [])
        self.assertIn("'gone' is not in styles.json", check(None, "gone")[0])

    def test_review_sections_and_byte_ranges(self) -> None:
        parsed = review_clips.parse_sections(
            [{"in": 8, "out": 99, "note": " end "}, {"in": -1, "out": 2.00049}], 10.0
        )
        self.assertEqual(
            [(s.in_s, s.out_s, s.note) for s in parsed], [(0.0, 2.0, ""), (8.0, 10.0, "end")]
        )
        for bad in (
            {}, ["x"], [{"in": 1}], [{"in": 3, "out": 2}], [{"in": 11, "out": 12}],
            [{"in": True, "out": 2}], [{"in": float("nan"), "out": 2}], [{"in": 1, "out": 2, "note": 5}],
        ):  # fmt: skip
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                review_clips.parse_sections(bad, 10.0)

        self.assertIsNone(review_clips.parse_range(None, 100))
        self.assertEqual(review_clips.parse_range("bytes=0-", 100), (0, 99))
        self.assertEqual(review_clips.parse_range("bytes=10-500", 100), (10, 99))
        self.assertEqual(review_clips.parse_range("bytes=-5", 100), (95, 99))
        with self.assertRaises(ValueError):
            review_clips.parse_range("bytes=100-", 100)

        self.assertEqual(review_clips.frame_rate("25/1"), 25.0)
        self.assertEqual(review_clips.frame_rate("240/1"), 240.0)
        self.assertEqual(review_clips.frame_rate("0/0"), 25.0)

    def test_review_server_saves_marks_of_one_clip(self) -> None:
        selects_json = self.root / "selects.json"
        with patch.object(paths, "SELECTS_JSON", selects_json):
            self.assertEqual(models.load_selects(), {})
            models.save_selects({"c002": [models.ClipSection(1.0, 2.0, "keep")]})
            app = review_clips.ReviewApp(["c001", "c002"], self.library)
            server = review_clips.ReviewServer(0, app)
            thread = threading.Thread(target=server.serve_forever)
            thread.start()

            def call(method: str, path: str, body: str = "", **headers: str) -> tuple[int, dict]:
                conn = HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
                try:
                    conn.request(method, path, body or None, headers)
                    res = conn.getresponse()
                    return res.status, json.loads(res.read())
                finally:
                    conn.close()

            def put(cid: str, sections: object) -> tuple[int, dict]:
                body = json.dumps({"sections": sections})
                return call("PUT", f"/api/sections/{cid}", body, **{"Content-Type": "application/json"})

            try:
                status, data = call("GET", "/api/clips")
                self.assertEqual(status, 200)
                self.assertEqual(
                    [(c["id"], c["sections"]) for c in data["clips"]],
                    [("c001", None), ("c002", [{"in": 1.0, "out": 2.0, "note": "keep"}])],
                )

                self.assertEqual(put("c001", [{"in": 3, "out": 4.5, "note": "ä"}])[0], 200)
                saved = models.load_selects()
                self.assertEqual(saved["c001"], [models.ClipSection(3.0, 4.5, "ä")])
                self.assertEqual(saved["c002"], [models.ClipSection(1.0, 2.0, "keep")])

                # An empty list means reviewed; null means not reviewed.
                self.assertEqual(put("c001", []), (200, {"sections": []}))
                self.assertEqual(models.load_selects()["c001"], [])
                self.assertEqual(put("c001", None), (200, {"sections": None}))
                before = selects_json.read_bytes()
                self.assertEqual(list(models.load_selects()), ["c002"])

                self.assertEqual(put("c001", [{"in": 5, "out": 2}])[0], 400)
                self.assertEqual(put("c004", [])[0], 404)  # Known clip, outside this review.
                self.assertEqual(call("GET", "/media/..%2Fselects.json")[0], 404)
                self.assertEqual(call("GET", "/api/clips", Host="example.com")[0], 403)
                text = {"Content-Type": "text/plain"}
                self.assertEqual(call("PUT", "/api/sections/c002", '{"sections": null}', **text)[0], 415)
                self.assertEqual(selects_json.read_bytes(), before)
            finally:
                server.shutdown()
                server.server_close()
                thread.join()


def _one_segment_unit(*beats: models.Beat, unit_id: str = "u1") -> models.UnitTimeline:
    return models.UnitTimeline(
        unit_id=unit_id,
        kind="day",
        day_number=1,
        segments=[models.Segment(id="s1", title="Test", beats=list(beats))],
    )


class ToolboxItemTests(unittest.TestCase):
    """Tests for the planned toolbox items; none need footage or ffmpeg."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.film, self.units, self.library = _make_synthetic_project(self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _validate(self, unit: models.UnitTimeline) -> validator.ValidationReport:
        film = replace(self.film, units=["u1.json"], music_cues=[])
        with (
            patch.object(paths, "ROOT", self.root),
            patch.object(paths, "PROJECT_DIR", self.root / "project"),
            patch.object(paths, "EDIT_V2", self.root / "project"),
            patch.object(paths, "RAW_MEDIA_ROOT", self.root / "footage"),
        ):
            return validator.validate_project(film, [unit], self.library, probe_music=False)

    # -- item 1: speech check at cuts ---------------------------------

    def test_validator_warns_when_an_audio_edge_cuts_through_speech(self) -> None:
        # c001 cues: [0.2, 2.2] "Ensimmäinen...", [2.21, 4.5], [9.0, 13.5].
        def speech_warnings(*beats: models.Beat) -> list[str]:
            report = self._validate(_one_segment_unit(*beats))
            self.assertTrue(report.ok, report.errors)
            return [w for w in report.warnings if "cuts through speech" in w]

        # Edges in pauses or at cue edges: no warning.
        self.assertEqual(
            speech_warnings(models.Beat(id="b1", type="a_roll", clip="c001", in_s=2.2, out_s=4.5)),
            [],
        )
        # Start inside a cue; the end (6.0 s) is in silence.
        got = speech_warnings(models.Beat(id="b1", type="a_roll", clip="c001", in_s=1.0, out_s=6.0))
        self.assertEqual(len(got), 1)
        for needle in ("u1/s1/b1", "start", "1.00s", "c001", "c001_01", "Ensimmäinen lause"):
            self.assertIn(needle, got[0])
        # A tolerance of a few frames around a cue edge is not a cut.
        self.assertEqual(
            speech_warnings(models.Beat(id="b1", type="b_roll", clip="c001", in_s=2.3, out_s=4.4)),
            [],
        )
        # The end of a b_roll beat inside a cue, and the l_cut moving it into one.
        got = speech_warnings(models.Beat(id="b1", type="b_roll", clip="c001", in_s=5.0, out_s=10.0))
        self.assertTrue(got and "end" in got[0] and "c001_04" in got[0] and "10.00s" in got[0])
        self.assertEqual(
            speech_warnings(models.Beat(id="b1", type="a_roll", clip="c001", in_s=5.0, out_s=8.0)), []
        )
        other = models.Beat(id="b2", type="b_roll", clip="c002", in_s=0.0, out_s=3.0)
        got = speech_warnings(
            models.Beat(id="b1", type="a_roll", clip="c001", in_s=5.0, out_s=8.0, l_cut_s=2.0), other
        )
        self.assertEqual(len(got), 1)
        self.assertIn("10.00s", got[0])
        # j_cut_s moves the start edge: 2.6 - 1.0 = 1.6 s is inside c001_01.
        got = speech_warnings(
            other, models.Beat(id="b1", type="a_roll", clip="c001", in_s=2.6, out_s=4.5, j_cut_s=1.0)
        )
        self.assertTrue(got and "1.60s" in got[0])
        # audio_in replaces `in` as the audio start.
        got = speech_warnings(
            models.Beat(id="b1", type="b_roll", clip="c001", in_s=6.0, out_s=8.0, audio_in=1.0)
        )
        self.assertTrue(got and "1.00s" in got[0])

    def test_speech_check_covers_cutaways_and_skips_muted_ones(self) -> None:
        def cutaway_beat(**kw: object) -> models.Beat:
            cw = models.Cutaway(at=0.0, dur=2.0, clip="c001", in_s=1.0, **kw)
            return models.Beat(id="b1", type="b_roll", clip="c002", in_s=0.0, out_s=4.0, cutaways=[cw])

        report = self._validate(_one_segment_unit(cutaway_beat()))
        warn = [w for w in report.warnings if "cuts through speech" in w]
        self.assertTrue(any("cutaway[0]" in w and "start" in w and "c001_01" in w for w in warn))
        self.assertTrue(any("cutaway[0]" in w and "end" in w and "3.00s" in w for w in warn))
        report = self._validate(_one_segment_unit(cutaway_beat(ambience_db=None)))
        self.assertFalse([w for w in report.warnings if "cuts through speech" in w])
        # Never an error.
        self.assertTrue(report.ok)

    # -- item 2: view past the cut --------------------------------------

    def test_cut_context_plans_frames_around_the_used_part(self) -> None:
        picks = cut_context.plan_frames(10.0, 14.0, 30.0, before_s=1.0, after_s=2.0, step_s=0.5)
        before = [p.t for p in picks if p.region == "before"]
        after = [p.t for p in picks if p.region == "after"]
        used = [p.t for p in picks if p.region == "used"]
        self.assertEqual(before, [9.0, 9.5])
        self.assertEqual(after, [14.5, 15.0, 15.5, 16.0])
        self.assertTrue(10.0 <= used[0] < used[-1] <= 14.0)
        self.assertEqual([p.region for p in picks], ["before"] * 2 + ["used"] * len(used) + ["after"] * 4)
        # Clamped at the clip start and end; a long used part is sampled.
        picks = cut_context.plan_frames(0.5, 29.0, 30.0, before_s=2.0, after_s=5.0)
        self.assertFalse([p for p in picks if p.region == "before" and p.t < 0])
        self.assertEqual([p.t for p in picks if p.region == "before"], [0.0])
        self.assertTrue(all(p.t <= 29.9 for p in picks))
        self.assertEqual(len([p for p in picks if p.region == "used"]), cut_context.MAX_USED_FRAMES)
        with self.assertRaises(ValueError):
            cut_context.plan_frames(1.0, 2.0, 5.0, step_s=0)

    def test_cut_context_shots_and_strip_image(self) -> None:
        shots = cut_context.select_shots(self.units)
        labels = [s.label for s in shots]
        self.assertIn("seg_d1_a__b1", labels)
        cws = [s for s in shots if "_cw" in s.label]
        self.assertTrue(cws)
        only = cut_context.select_shots(self.units, beats=["seg_d1_a/b1"])
        self.assertEqual({s.label.split("_cw")[0] for s in only}, {"seg_d1_a__b1"})
        self.assertEqual(cut_context.select_shots(self.units, segment="nope"), [])

        shot = shots[0]
        picks = cut_context.plan_frames(shot.src_in, shot.src_out, 60.0, 1.0, 1.0, 0.5)
        frames = [None if i == 0 else Image.new("RGB", (64, 36), (i * 5 % 255, 90, 90)) for i in range(len(picks))]
        img = cut_context.render_strip_image(shot, picks, frames)
        rows = -(-len(picks) // cut_context.COLS)
        self.assertEqual(img.size[0], cut_context.COLS * cut_context.TILE_W)
        self.assertEqual(img.size[1], cut_context.HEADER_H + rows * (cut_context.TILE_H + cut_context.LABEL_H))
        # The used tiles carry the green border, the after tiles the orange one.
        used_i = next(i for i, p in enumerate(picks) if p.region == "used")
        after_i = next(i for i, p in enumerate(picks) if p.region == "after")

        def border(i: int) -> tuple:
            x = (i % cut_context.COLS) * cut_context.TILE_W + 1
            y = cut_context.HEADER_H + (i // cut_context.COLS) * (cut_context.TILE_H + cut_context.LABEL_H) + 20
            return img.getpixel((x, y))

        self.assertEqual(border(used_i), cut_context.COLOR_USED)
        self.assertEqual(border(after_i), cut_context.COLOR_AFTER)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_cut_context_extracts_real_frames_from_a_generated_clip(self) -> None:
        clip = self.root / "ctx.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=25:duration=8",
             "-pix_fmt", "yuv420p", str(clip)],
            check=True,
        )
        tech = replace(self.library[0]["c002"], src_dur=8.0, is_hlg=False, rel_path=str(clip))
        shot = cut_context.Shot("seg__b1", "seg/b1", "c002", 3.0, 5.0)
        out = cut_context.make_strip(
            shot, tech, clip, self.root / "o" / "strip.jpg",
            before_s=1.0, after_s=2.0, step_s=0.5, tmp_dir=self.root,
        )
        self.assertTrue(out.is_file() and out.stat().st_size > 1000)

    # -- item 3: loudness per shot ---------------------------------------

    def test_gated_loudness_ignores_silence_and_measures_a_tone(self) -> None:
        sr = audit_audio.AUDIT_SR
        t = np.arange(sr * 3) / sr
        tone = (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)  # RMS -23.0 dB
        self.assertAlmostEqual(audit_audio.gated_loudness_db(tone), -23.01, places=1)
        # Half silence does not pull the gated level down.
        padded = np.concatenate([tone, np.zeros(sr * 3, dtype=np.float32)])
        self.assertAlmostEqual(audit_audio.gated_loudness_db(padded), -23.01, delta=0.5)
        self.assertIsNone(audit_audio.gated_loudness_db(np.zeros(sr, dtype=np.float32)))
        self.assertIsNone(audit_audio.gated_loudness_db(np.zeros(0, dtype=np.float32)))
        short = tone[: sr // 10]  # Shorter than one block still gives a value.
        self.assertIsNotNone(audit_audio.gated_loudness_db(short))

    def test_shot_loudness_flags_outliers_and_never_boosts_near_silence(self) -> None:
        def shot(i: int, level: float | None, gain: float = 0.0, group: str = "ambience"):
            return audit_audio.ShotLoudness(f"s/b{i}", "c001", group, 0.0, 4.0, gain, level)

        shots = [
            shot(1, -26.0), shot(2, -25.0), shot(3, -27.0), shot(4, -26.5),
            shot(5, -12.0),  # far too loud
            shot(6, -42.0),  # far too quiet, still real sound
            shot(7, -61.0),  # near-silent
            shot(8, None),  # digital silence
            shot(9, -15.0, gain=-11.0),  # loud source, already trimmed: fine
            shot(10, -20.0, group="speech"),  # a group of one: nothing to compare with
        ]
        audit_audio.analyze_shot_loudness(shots)
        by_id = {s.shot_id: s for s in shots}
        self.assertEqual(by_id["s/b1"].status, "ok")
        self.assertEqual(by_id["s/b9"].status, "ok")
        loud = by_id["s/b5"]
        self.assertEqual(loud.status, "loud")
        self.assertLess(loud.suggested_gain_db, -10.0)
        self.assertAlmostEqual(loud.measured_db + loud.suggested_gain_db, -26.0, delta=1.5)
        quiet = by_id["s/b6"]
        self.assertEqual(quiet.status, "quiet")
        self.assertEqual(quiet.suggested_gain_db, audit_audio.SHOT_MAX_BOOST_DB)  # Boost limit.
        for sid in ("s/b7", "s/b8"):
            self.assertEqual(by_id[sid].status, "near_silent")
            self.assertIsNone(by_id[sid].suggested_gain_db)
        self.assertEqual(by_id["s/b10"].status, "unmeasured")
        self.assertIsNone(by_id["s/b10"].suggested_gain_db)
        text = audit_audio.format_shot_loudness(shots)
        self.assertIn("audio_gain_db -", text)
        self.assertIn("near-silent", text)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_shot_loudness_measures_generated_clips(self) -> None:
        footage = self.root / "footage"
        for name, amp in (("c002_broll.mp4", 1.0), ("c004_broll.mp4", 4.0)):  # sine amplitude is 0.125 * volume
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x36:r=25:d=6",
                 "-f", "lavfi", "-i", f"sine=frequency=300:duration=6,volume={amp}",
                 "-shortest", "-pix_fmt", "yuv420p", str(footage / name)],
                check=True,
            )
        units = [
            _one_segment_unit(
                models.Beat(id="q", type="b_roll", clip="c002", in_s=1.0, out_s=4.0),
                models.Beat(id="l", type="b_roll", clip="c004", in_s=1.0, out_s=4.0, audio_gain_db=-6.0),
            )
        ]
        with patch.object(paths, "RAW_MEDIA_ROOT", footage):
            shots = audit_audio.collect_shot_loudness(units, self.library[0])
        by_id = {s.shot_id.split("/")[1]: s for s in shots}
        self.assertAlmostEqual(by_id["q"].measured_db, 20 * np.log10(0.125 * 1.0 / 2**0.5), delta=0.7)
        self.assertAlmostEqual(by_id["l"].measured_db, 20 * np.log10(0.125 * 4.0 / 2**0.5), delta=0.7)
        self.assertAlmostEqual(by_id["l"].gain_db, -6.0)

    # -- item 4: overlap with an earlier film ----------------------------

    @staticmethod
    def _random_frames(n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        small = rng.integers(0, 256, size=(n, 6, 9)).astype(np.float64)
        big = np.kron(small, np.ones((1, 3, 4)))[:, :18, :32]  # Blocky, so frames are structured.
        big += rng.normal(0, 3, size=big.shape)
        return np.clip(big, 0, 255).reshape(n, -1)

    def test_overlap_needs_a_run_of_frames_at_a_steady_offset(self) -> None:
        film_raw = self._random_frames(120, seed=1)
        film = check_overlap.rank_normalise(film_raw)

        def run(beat_raw: np.ndarray):
            return check_overlap.find_run(check_overlap.rank_normalise(beat_raw), film)

        # Eight frames of the film with another grade (brightness and contrast): a match.
        graded = np.clip(film_raw[40:48] * 0.6 + 30, 0, 255)
        found = run(graded)
        self.assertIsNotNone(found)
        offset, first, length, mean_sim, _ = found
        self.assertEqual(first + offset, 40)
        self.assertEqual(length, 8)
        self.assertGreater(mean_sim, 0.95)
        # A beat that only starts inside the earlier film's stretch: offset is still found.
        found = run(np.vstack([self._random_frames(3, seed=9), film_raw[70:76]]))
        self.assertIsNotNone(found)
        self.assertEqual((found[1] + found[0], found[2]), (70, 6))
        # One similar frame, or three in a row, is not a match.
        lone = self._random_frames(10, seed=5)
        lone[4] = film_raw[10]
        self.assertIsNone(run(lone))
        self.assertIsNone(run(np.vstack([film_raw[20:23], self._random_frames(7, seed=6)])))
        self.assertIsNotNone(run(np.vstack([film_raw[20:24], self._random_frames(7, seed=6)])))
        # Frames from scattered places are not a steady offset.
        scattered = np.vstack([film_raw[i] for i in (3, 30, 61, 90, 8, 77, 50)])
        self.assertIsNone(run(scattered))
        # Unrelated footage, and frames without structure (black), never match.
        self.assertIsNone(run(self._random_frames(10, seed=77)))
        black = np.zeros((10, check_overlap.FP_DIM))
        self.assertIsNone(check_overlap.find_run(check_overlap.rank_normalise(black), film))
        self.assertIsNone(check_overlap.find_run(film[:3], film))  # Shorter than the run.

    def test_overlap_check_reports_shots_and_main_exit_code(self) -> None:
        film_raw = self._random_frames(100, seed=2)
        film = check_overlap.rank_normalise(film_raw)
        items = check_overlap.collect_items(
            self.units, self.library[0], self.library[1], segment="seg_d1_a"
        )
        self.assertTrue(items and all(i.shot_id.startswith("seg_d1_a/") for i in items))
        self.assertTrue(any("cutaway[" in i.shot_id for i in items))
        reused = items[0].shot_id
        fps = {
            i.shot_id: check_overlap.rank_normalise(
                film_raw[10:30] * 0.8 if i.shot_id == reused else self._random_frames(20, seed=40 + n)
            )
            for n, i in enumerate(items)
        }
        matches = check_overlap.check_items(items, film, lambda it: fps[it.shot_id])
        self.assertEqual([m.shot_id for m in matches], [reused])
        self.assertAlmostEqual(matches[0].film_start_s, 10 / check_overlap.FP_FPS)
        self.assertAlmostEqual(matches[0].film_end_s, 30 / check_overlap.FP_FPS)
        text = check_overlap.format_matches(matches, len(items))
        self.assertIn(f"FLAG {reused}", text)
        self.assertIn("1 of", text)
        self.assertEqual(check_overlap.format_matches([], 3).strip(), "0 of 3 shot(s) flagged.")

    def test_overlap_check_usage_errors_exit_2(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(check_overlap.main(["--video", str(self.root / "missing.mp4")]), 2)
            video = self.root / "v.mp4"
            video.write_bytes(b"x")
            self.assertEqual(check_overlap.main(["--video", str(video), "--threshold", "1.5"]), 2)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_overlap_check_on_generated_videos_and_fingerprint_cache(self) -> None:
        def make(name: str, src: str, extra: list[str] = ()) -> Path:
            out = self.root / name
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", src, *extra,
                 "-pix_fmt", "yuv420p", str(out)],
                check=True,
            )
            return out

        def noise(size: str) -> str:
            # Different random picture in every frame, so no two moments look alike. (The
            # generator's state is per picture size, so another size gives other pictures.)
            return f"nullsrc=size={size}:rate=25,format=gray,geq=lum='255*random(1)'"

        source = make("source.mp4", noise("320x180"), ["-t", "12", "-crf", "4"])
        other = make("other.mp4", noise("322x182"), ["-t", "12", "-crf", "4"])
        # The "earlier film": the source's seconds 2-8 re-graded, then the first 6 s of `other`.
        earlier = self.root / "earlier.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-ss", "2", "-t", "6", "-i", str(source),
             "-i", str(other), "-filter_complex",
             "[0:v]scale=480:270:flags=bilinear,eq=brightness=0.12:contrast=0.8,fps=25,setsar=1,format=yuv420p[a];"
             "[1:v]trim=duration=6,setpts=PTS-STARTPTS,scale=480:270,fps=25,setsar=1,format=yuv420p[b];[a][b]concat=n=2:v=1:a=0",
             "-pix_fmt", "yuv420p", str(earlier)],
            check=True,
        )
        cache = self.root / "fp_cache"
        film_fp = check_overlap.cached_video_fingerprints(earlier, cache)
        self.assertEqual(film_fp.shape[1], check_overlap.FP_DIM)
        self.assertEqual(len(list(cache.glob("*.npy"))), 1)
        with patch.object(check_overlap, "fingerprint_video", side_effect=AssertionError("not cached")):
            again = check_overlap.cached_video_fingerprints(earlier, cache)
        np.testing.assert_allclose(again, film_fp)

        def item(path: Path, a: float, b: float) -> check_overlap.Item:
            return check_overlap.Item("s/b", "c001", str(path), a, b, 1.0, None)

        def match(it: check_overlap.Item):
            fp = check_overlap.cached_window_fingerprints(it, Path(it.rel_path), cache)
            return check_overlap.find_run(fp, film_fp)

        found = match(item(source, 3.0, 6.0))  # Inside the reused stretch (earlier film 1-4 s).
        self.assertIsNotNone(found)
        offset, first, length, _, _ = found
        self.assertAlmostEqual((first + offset) / check_overlap.FP_FPS, 1.0, delta=0.4)
        self.assertGreaterEqual(length, 10)
        self.assertIsNone(match(item(source, 9.0, 12.0)))  # Same source, not used in it.
        self.assertIsNone(match(item(other, 8.0, 11.0)))  # Not in the earlier film.
        self.assertIsNotNone(match(item(other, 1.0, 4.0)))  # Its second part is.

    # -- item 5: Whisper hallucination filter and rescan ----------------

    @staticmethod
    def _cand(text: str, start: float = 1.0, end: float = 3.0, **kw) -> speech_scan.Candidate:
        return speech_scan.Candidate(start, end, text, **kw)

    def test_hallucination_filter_rules(self) -> None:
        c = self._cand
        why = lambda cand: speech_scan.classify(cand)  # noqa: E731
        self.assertIn("stock phrase", why(c("Thank you for watching!")))
        self.assertIn("stock phrase", why(c("Kiitos kun katsoit.")))
        self.assertIn("stock phrase", why(c("Subtitles by the Amara.org community")))
        # A real sentence that merely contains a stock phrase stays.
        self.assertIsNone(why(c("Okay so that was the whole trail, and thank you for watching all of this with me today", 1.0, 9.0)))
        self.assertIn("speech probability", why(c("Jotain", no_speech_prob=0.93)))
        self.assertIn("speech probability", why(c("Jotain", no_speech_prob=0.7, avg_logprob=-1.3)))
        self.assertIsNone(why(c("Jotain", no_speech_prob=0.7, avg_logprob=-0.4)))
        self.assertIn("unsure", why(c("Jotain", avg_logprob=-1.9)))
        self.assertIn("repetitive", why(c("ja ja ja ja ja ja ja ja ja ja")))
        self.assertIn("repetitive", why(c("Normaalin näköinen", compression_ratio=3.1)))
        self.assertIn("too much text", why(c("Tämä lause on aivan liian pitkä yhdelle sekunnille puhuttavaksi", 1.0, 2.0)))
        long_text = "Tämä on pitkä teksti jota kukaan ei sanonut " * 3
        self.assertIn("long text in noise", why(c(long_text, 1.0, 12.0, no_speech_prob=0.55)))
        self.assertIsNone(why(c(long_text, 1.0, 12.0, no_speech_prob=0.1, avg_logprob=-0.3)))
        self.assertEqual(why(c("   ")), "empty text")
        # Verified cues are never dropped, whatever they look like.
        self.assertIsNone(why(c("Thank you for watching", status="verified", no_speech_prob=0.99)))

    def test_hallucination_filter_repeated_text_and_reporting(self) -> None:
        cands = [self._cand(t, i * 3.0, i * 3.0 + 2.0) for i, t in enumerate(
            ["Hyvä lause.", "Samaa tekstiä", "samaa tekstiä!", "Samaa tekstiä", "Samaa tekstiä", "Loppu lause"]
        )]
        kept, dropped = speech_scan.filter_candidates(cands)
        self.assertEqual([k.text for k in kept], ["Hyvä lause.", "Samaa tekstiä", "samaa tekstiä!", "Loppu lause"])
        self.assertEqual(len(dropped), 2)
        self.assertTrue(all("repeated text" in d.reason for d in dropped))
        self.assertEqual(dropped[0].text, "Samaa tekstiä")
        # In the library: verified cues are untouched, drafts are cleaned.
        cues = [
            models.SourceSubtitleCue("c1_01", 0, 2, "Thanks for watching", "", "verified"),
            models.SourceSubtitleCue("c1_02", 3, 5, "Thanks for watching", "", "draft_small"),
            models.SourceSubtitleCue("c1_03", 6, 9, "Oikea lause tässä", "", "draft_small"),
        ]
        kept_cues, dropped = speech_scan.drop_hallucinated_cues(cues)
        self.assertEqual([c.cue_id for c in kept_cues], ["c1_01", "c1_03"])
        self.assertEqual(len(dropped), 1)

    def test_rescan_merge_keeps_edits_and_does_not_restore_removed_cues(self) -> None:
        def cue(n: int, a: float, b: float, text: str = "teksti") -> models.SourceSubtitleCue:
            return models.SourceSubtitleCue(f"c1_{n:02d}", a, b, text, "", "draft_small", True, text)

        first = [cue(1, 1, 3), cue(2, 5, 7)]
        res = speech_scan.merge_rescan("c1", [], None, first)
        self.assertEqual((len(res.cues), res.added, len(res.ledger)), (2, 2, 2))
        # The user edits cue 1 and removes cue 2; the scan finds both again plus a new one.
        existing = [replace(res.cues[0], fi="Muokattu", status="verified")]
        rescan = [cue(1, 1.1, 3.2), cue(2, 5.1, 7.0), cue(3, 9, 11)]
        res2 = speech_scan.merge_rescan("c1", existing, res.ledger, rescan)
        self.assertEqual([(c.cue_id, c.fi) for c in res2.cues], [("c1_01", "Muokattu"), ("c1_03", "teksti")])
        self.assertEqual((res2.added, res2.kept_removed, res2.already_there), (1, 1, 1))
        # A third scan with the same result changes nothing.
        res3 = speech_scan.merge_rescan("c1", res2.cues, res2.ledger, rescan)
        self.assertEqual((res3.added, [c.cue_id for c in res3.cues]), (0, ["c1_01", "c1_03"]))
        # Everything removed: the ledger still stops all of it from returning.
        res4 = speech_scan.merge_rescan("c1", [], res3.ledger, rescan)
        self.assertEqual((res4.cues, res4.kept_removed), ([], 3))
        # A library from before the ledger: existing cues stay, nothing is added.
        res5 = speech_scan.merge_rescan("c1", [cue(1, 1, 3)], None, rescan)
        self.assertEqual((res5.added, len(res5.cues)), (0, 1))
        # A colliding id gets the next free number.
        res6 = speech_scan.merge_rescan("c1", [cue(1, 20, 22)], [], [cue(1, 1, 3)])
        self.assertEqual([c.cue_id for c in res6.cues], ["c1_02", "c1_01"])

    def test_cue_lang_ledger_and_date_override_files_round_trip(self) -> None:
        subs = {
            "c001": [
                models.SourceSubtitleCue("c001_01", 1.0, 2.0, "Hello", "", "draft_small", lang="en"),
                models.SourceSubtitleCue("c001_02", 3.0, 4.0, "Moi", "Hi", "verified"),
            ]
        }
        path = self.root / "subs.json"
        models.save_subtitles_source(subs, path)
        raw = json.loads(path.read_text())
        self.assertEqual(raw["clips"]["c001"][0]["lang"], "en")
        self.assertNotIn("lang", raw["clips"]["c001"][1])  # Old libraries stay byte-identical.
        self.assertEqual(models.load_subtitles_source(path), subs)

        ledger = {"c001": [models.ScannedCue(1.0, 2.0, "Hello")]}
        lp = self.root / "speech_scan.json"
        models.save_speech_scan(ledger, lp)
        self.assertEqual(models.load_speech_scan(lp), ledger)
        self.assertEqual(models.load_speech_scan(self.root / "none.json"), {})

        ov = {"Cam/A.mp4": models.DateOverride("20250102", "093000", "user")}
        op = self.root / "date_overrides.json"
        models.save_date_overrides(ov, op)
        self.assertEqual(models.load_date_overrides(op), {"cam/a.mp4": ov["Cam/A.mp4"]})
        self.assertEqual(models.load_date_overrides(self.root / "none.json"), {})
        op.write_text('{"schema_version": 1, "clips": {"a.mp4": {"date": "2025-01-02"}}}')
        with self.assertRaises(ValueError):
            models.load_date_overrides(op)
        op.write_text('{"schema_version": 1, "clips": {"a.mp4": {"date": "20250132"}}}')
        with self.assertRaises(ValueError):
            models.load_date_overrides(op)

    def _scan(
        self,
        root: Path,
        batches: list[list[SimpleNamespace]],
        *extra: str,
        files: dict[str, tuple[str, str]] | None = None,
    ) -> int:
        """Run ingest --scan-speech over stub files with a scripted fake Whisper."""
        raw = root / "raw"
        files = files or {"A.mp4": ("20250101", "100000")}
        for rel in files:
            (raw / rel).parent.mkdir(parents=True, exist_ok=True)
            (raw / rel).write_bytes(b"stub")

        def probe(path: Path) -> dict:
            date, tod = files[path.relative_to(raw).as_posix()]
            return {"date": date, "tod": tod, "width": 1920, "height": 1080, "fps": "25/1",
                    "color_transfer": "bt709", "is_hlg": False, "src_dur": 20.0,
                    "has_audio": True, "encoder": "", "date_source": "name"}

        calls: list[dict] = []

        class FakeModel:
            def __init__(self, *a, **k) -> None:
                pass

            def transcribe(self, audio, **kwargs):
                calls.append(kwargs)
                return iter(batches[min(len(calls_done), len(batches) - 1)]), SimpleNamespace(language="fi")

        calls_done: list[int] = []
        fake_module = SimpleNamespace(WhisperModel=FakeModel)
        with (
            patch.dict(sys.modules, {"faster_whisper": fake_module}),
            patch.object(ingest_footage, "probe_video_file", side_effect=probe),
            patch.object(ingest_footage, "_extract_mono_16k", return_value=np.zeros(16000, dtype=np.float32)),
            patch.object(paths, "TECHNICAL_JSON", root / "technical.json"),
            patch.object(paths, "EDITORIAL_JSON", root / "editorial.json"),
            patch.object(paths, "SUBTITLES_SOURCE_JSON", root / "subtitles_source.json"),
            patch.object(paths, "SELECTS_JSON", root / "selects.json"),
            patch.object(paths, "SPEECH_SCAN_JSON", root / "speech_scan.json"),
            patch.object(paths, "DATE_OVERRIDES_JSON", root / "date_overrides.json"),
            patch.object(paths, "CACHE_DIR", root / "cache"),
            patch.object(paths, "ensure_dirs"),
            contextlib.redirect_stdout(io.StringIO()) as out,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            code = ingest_footage.main(["--raw-dir", str(raw), "--scan-speech", *extra])
        self._scan_out = out.getvalue()
        self._scan_calls = calls
        calls_done.append(1)
        return code

    @staticmethod
    def _seg(text: str, a: float, b: float, **kw) -> SimpleNamespace:
        base = dict(avg_logprob=-0.3, no_speech_prob=0.05, compression_ratio=1.2)
        return SimpleNamespace(text=text, start=a, end=b, **{**base, **kw})

    def test_scan_speech_filters_reports_and_keeps_removed_cues_removed(self) -> None:
        seg = self._seg
        round1 = [
            seg("Tämä on ensimmäinen lause", 1, 3),
            seg("Kiitos kun katsoit!", 4, 6),
            seg("no no no no no no no no no", 7, 9),
            seg("Toinen oikea lause", 10, 12),
        ]
        round2 = round1 + [seg("Kolmas lause löytyi nyt", 14, 16)]
        root = self.root / "ing"
        self.assertEqual(self._scan(root, [round1]), 0)
        subs = models.load_subtitles_source(root / "subtitles_source.json")
        self.assertEqual([c.fi for c in subs["c001"]], ["Tämä on ensimmäinen lause", "Toinen oikea lause"])
        self.assertIn("Hallucination filter dropped 2", self._scan_out)
        self.assertIn("stock phrase", self._scan_out)
        dropped = json.loads((root / "cache" / "speech_scan_dropped.json").read_text())
        self.assertEqual(len(dropped["c001"]), 2)
        self.assertEqual(len(models.load_speech_scan(root / "speech_scan.json")["c001"]), 2)
        self.assertTrue(models.load_technical(root / "technical.json")["c001"].has_speech_raw)

        # An agent removes the second cue and corrects the first; a rescan keeps both as they are.
        subs["c001"] = [replace(subs["c001"][0], fi="Korjattu lause")]
        models.save_subtitles_source(subs, root / "subtitles_source.json")
        self.assertEqual(self._scan(root, [round2]), 0)
        subs = models.load_subtitles_source(root / "subtitles_source.json")
        self.assertEqual([c.fi for c in subs["c001"]], ["Korjattu lause", "Kolmas lause löytyi nyt"])
        self.assertIn("1 removed earlier, not brought back", self._scan_out)

        # Removing every cue leaves a clip without speech, and it stays that way.
        models.save_subtitles_source({}, root / "subtitles_source.json")
        self.assertEqual(self._scan(root, [round2]), 0)
        self.assertEqual(models.load_subtitles_source(root / "subtitles_source.json"), {})
        self.assertFalse(models.load_technical(root / "technical.json")["c001"].has_speech_raw)

        # --force starts over: everything the scan finds is back.
        self.assertEqual(self._scan(root, [round2], "--force"), 0)
        subs = models.load_subtitles_source(root / "subtitles_source.json")
        self.assertEqual(len(subs["c001"]), 3)

        # A clip with a verified cue is not scanned again at all.
        subs["c001"][0] = replace(subs["c001"][0], status="verified")
        models.save_subtitles_source(subs, root / "subtitles_source.json")
        self.assertEqual(self._scan(root, [[seg("Aivan muuta", 1, 3)]]), 0)
        after = models.load_subtitles_source(root / "subtitles_source.json")
        self.assertEqual([c.fi for c in after["c001"]], [c.fi for c in subs["c001"]])

    # -- item 8: --language auto -------------------------------------------

    def test_scan_speech_language_auto_detects_the_language_per_cue(self) -> None:
        seg = self._seg
        batch = [
            seg("Tämä on suomea ja pitkähkö lause", 1, 4),
            seg("And this part is in English", 6, 9),
            seg("Hmm", 12, 12.6),  # Short: detection gets some audio around it.
            seg("Tuntematon kieli jossain", 15, 18),
        ]
        root = self.root / "auto"
        detect_calls: list[int] = []
        answers = iter([("fi", 0.97), ("en", 0.91), ("fi", 0.3), ("sv", 0.88)])

        class Model:
            def __init__(self, *a, **k) -> None:
                pass

            def transcribe(self, audio, language=None, multilingual=False, **kw):
                seen["language"], seen["multilingual"] = language, multilingual
                return iter(batch), SimpleNamespace(language="fi")

            def detect_language(self, audio=None, **kw):
                detect_calls.append(len(audio))
                return (*next(answers), {})

        seen: dict = {}
        raw = root / "raw"
        (raw).mkdir(parents=True, exist_ok=True)
        (raw / "A.mp4").write_bytes(b"stub")
        probe_row = {"date": "20250101", "tod": "100000", "width": 1920, "height": 1080, "fps": "25/1",
                     "color_transfer": "bt709", "is_hlg": False, "src_dur": 20.0, "has_audio": True,
                     "encoder": "", "date_source": "name"}
        with (
            patch.dict(sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=Model)}),
            patch.object(ingest_footage, "probe_video_file", return_value=probe_row),
            patch.object(ingest_footage, "_extract_mono_16k", return_value=np.zeros(16000 * 20, dtype=np.float32)),
            patch.object(paths, "TECHNICAL_JSON", root / "technical.json"),
            patch.object(paths, "EDITORIAL_JSON", root / "editorial.json"),
            patch.object(paths, "SUBTITLES_SOURCE_JSON", root / "subtitles_source.json"),
            patch.object(paths, "SELECTS_JSON", root / "selects.json"),
            patch.object(paths, "SPEECH_SCAN_JSON", root / "speech_scan.json"),
            patch.object(paths, "DATE_OVERRIDES_JSON", root / "date_overrides.json"),
            patch.object(paths, "CACHE_DIR", root / "cache"),
            patch.object(paths, "ensure_dirs"),
            contextlib.redirect_stdout(io.StringIO()) as out,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            code = ingest_footage.main(["--raw-dir", str(raw), "--scan-speech", "--language", "auto"])
        self.assertEqual(code, 0)
        self.assertEqual(seen, {"language": None, "multilingual": True})
        cues = models.load_subtitles_source(root / "subtitles_source.json")["c001"]
        # The unsure detection (0.3) leaves the cue in the film language.
        self.assertEqual([c.lang for c in cues], ["fi", "en", "", "sv"])
        self.assertEqual(len(detect_calls), 4)
        self.assertGreaterEqual(detect_calls[2], int(16000 * 1.5))  # The short cue got context.
        self.assertIn("languages en 1, fi 1, sv 1", out.getvalue())

        # A fixed language is passed as it is and no language is recorded.
        seen.clear()
        answers = iter([])
        with (
            patch.dict(sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=Model)}),
            patch.object(ingest_footage, "probe_video_file", return_value=probe_row),
            patch.object(ingest_footage, "_extract_mono_16k", return_value=np.zeros(16000 * 20, dtype=np.float32)),
            patch.object(paths, "TECHNICAL_JSON", root / "technical.json"),
            patch.object(paths, "EDITORIAL_JSON", root / "editorial.json"),
            patch.object(paths, "SUBTITLES_SOURCE_JSON", root / "subtitles2.json"),
            patch.object(paths, "SELECTS_JSON", root / "selects.json"),
            patch.object(paths, "SPEECH_SCAN_JSON", root / "speech_scan2.json"),
            patch.object(paths, "CACHE_DIR", root / "cache"),
            patch.object(paths, "ensure_dirs"),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            batch[:] = batch[:1]
            self.assertEqual(ingest_footage.main(["--raw-dir", str(raw), "--scan-speech", "--language", "fi"]), 0)
        self.assertEqual(seen, {"language": "fi", "multilingual": False})
        self.assertEqual([c.lang for c in models.load_subtitles_source(root / "subtitles2.json")["c001"]], [""])

    def test_align_uses_the_language_the_cues_of_a_clip_agree_on(self) -> None:
        def cue(lang: str) -> models.SourceSubtitleCue:
            return models.SourceSubtitleCue("c1_01", 0, 1, "x", "", lang=lang)

        self.assertEqual(align_source_subs.clip_language([cue("en"), cue("en")], "fi"), "en")
        self.assertEqual(align_source_subs.clip_language([cue("en"), cue("")], "fi"), "en")
        self.assertEqual(align_source_subs.clip_language([cue("en"), cue("sv")], "fi"), "fi")
        self.assertEqual(align_source_subs.clip_language([cue("")], "fi"), "fi")

    # -- item 6: empty or blank English subtitle track ---------------------

    def _with_subs(self, subs: dict) -> None:
        self.library = (self.library[0], self.library[1], subs)

    def _lang_warnings(self, beat: models.Beat | None = None, language: str = "fi") -> list[str]:
        beat = beat or models.Beat(id="b1", type="a_roll", clip="c001", in_s=0.0, out_s=5.0)
        film = replace(self.film, units=["u1.json"], music_cues=[], language=language)
        with (
            patch.object(paths, "ROOT", self.root),
            patch.object(paths, "PROJECT_DIR", self.root / "project"),
            patch.object(paths, "EDIT_V2", self.root / "project"),
            patch.object(paths, "RAW_MEDIA_ROOT", self.root / "footage"),
        ):
            report = validator.validate_project(
                film, [_one_segment_unit(beat)], self.library, probe_music=False
            )
        self.assertTrue(report.ok, report.errors)
        return [
            w for w in report.warnings
            if "English subtitle track" in w or "no English text" in w or "English speech" in w
            or "look like English" in w
        ]

    def test_validator_warns_about_an_empty_or_partly_blank_english_track(self) -> None:
        cues = self.library[2]["c001"]
        self.assertEqual(self._lang_warnings(), [])  # The synthetic project has translations.

        self._with_subs({"c001": [replace(c, en="") for c in cues]})
        got = self._lang_warnings()
        self.assertEqual(len(got), 1)
        self.assertIn("would be empty", got[0])

        partly = [replace(cues[0], en=""), cues[1], replace(cues[2], en="  ")]
        self._with_subs({"c001": partly})
        got = self._lang_warnings()
        self.assertEqual(len(got), 1)
        self.assertIn("no English text", got[0])
        self.assertIn("c001/c001_01", got[0])
        self.assertNotIn("would be empty", got[0])

        # Cues that the edit does not use are not counted.
        beat = models.Beat(id="b1", type="a_roll", clip="c001", in_s=2.3, out_s=4.5, subtitle_ids=["c001_02"])
        self.assertEqual(self._lang_warnings(beat), [])

    def test_english_speech_in_a_film_of_another_language(self) -> None:
        cues = self.library[2]["c001"]
        english = [replace(c, fi=f"Hello there, this is the {i} part of the trail", en="", lang="en")
                   for i, c in enumerate(cues)]
        self._with_subs({"c001": english})
        got = self._lang_warnings(language="fi")
        # Tagged English speech has English text (its own), so the track is not empty,
        # but the language mismatch is reported.
        self.assertTrue(any("English speech" in w and "film.json language is 'fi'" in w for w in got))
        self.assertFalse(any("would be empty" in w or "no English text" in w for w in got))
        self.assertEqual(self._lang_warnings(language="en"), [])
        # Untagged English text in a Finnish film: a hint to tag it, and the track is empty.
        untagged = [replace(c, lang="") for c in english]
        self._with_subs({"c001": untagged})
        got = self._lang_warnings(language="fi")
        self.assertTrue(any("look like English" in w and "--language auto" in w for w in got))
        self.assertTrue(any("would be empty" in w for w in got))
        self.assertFalse(models.looks_english("Tämä on suomea ja se menee näin"))
        self.assertTrue(models.looks_english("this is what they would do"))

    def test_english_track_text_projection_and_srt_without_blank_cues(self) -> None:
        subs = self.library[2]
        cue = subs["c001"][0]
        self.assertEqual(models.english_text(replace(cue, en="Hi"), "fi"), "Hi")
        self.assertEqual(models.english_text(replace(cue, en="", lang="en"), "fi"), cue.fi)
        self.assertEqual(models.english_text(replace(cue, en=""), "en"), cue.fi)
        self.assertEqual(models.english_text(replace(cue, en="", lang="sv"), "en"), "")
        self.assertEqual(models.english_text(replace(cue, en="", lang="sv"), "fi"), "")

        plan = compiler.compile_plan(self.film, self.units, self.library, "full", save=False)
        ass = self.root / "srt"

        def write(sub_map: dict, language: str = "fi") -> tuple[Path, Path, list]:
            subtitle_engine.project_plan_subtitles(plan, sub_map, language)
            n = sum(len(seg.subtitles) for seg in plan.segments)
            fi, en = subtitle_engine.write_scope_srts(plan, ass / "fi.srt", ass / "en.srt")
            return fi, en, [n, [c for seg in plan.segments for c in seg.subtitles]]

        _, en, (n, projected) = write(subs)
        self.assertGreater(n, 1)
        self.assertTrue(en.is_file())

        # Some cues blank: the English file only has the others, numbered from 1.
        half = {"c001": [replace(c, en="") if i % 2 == 0 else c for i, c in enumerate(subs["c001"])]}
        fi, en, (n2, projected) = write(half)
        blocks = [b for b in en.read_text(encoding="utf-8").strip().split("\n\n") if b.strip()]
        self.assertEqual(len(blocks), sum(1 for c in projected if c.en))
        self.assertEqual([b.splitlines()[0] for b in blocks], [str(i) for i in range(1, len(blocks) + 1)])
        self.assertTrue(all(b.splitlines()[2].strip() for b in blocks))
        self.assertEqual(len([b for b in fi.read_text(encoding="utf-8").strip().split("\n\n") if b.strip()]), n2)

        # All blank: no English file, and the one from the earlier run is removed.
        none = {"c001": [replace(c, en="") for c in subs["c001"]]}
        fi, en, _ = write(none)
        self.assertTrue(fi.is_file())
        self.assertFalse(en.exists())
        # English speech supplies its own English text.
        spoken = {"c001": [replace(c, en="", lang="en") for c in subs["c001"]]}
        _, en, (_, projected) = write(spoken)
        self.assertTrue(en.is_file())
        self.assertTrue(all(c.en for c in projected))

    def test_blank_srt_is_not_muxed(self) -> None:
        blank = self.root / "blank.srt"
        blank.write_text("1\n00:00:01,000 --> 00:00:02,000\n\n\n2\n00:00:03,000 --> 00:00:04,000\n \n", encoding="utf-8")
        real = self.root / "real.srt"
        real.write_text("1\n00:00:01,000 --> 00:00:02,000\nHello\n", encoding="utf-8")
        self.assertFalse(video_engine._srt_has_text(blank))
        self.assertTrue(video_engine._srt_has_text(real))

    # -- item 7: clock offset and date overrides -----------------------------

    def test_clock_offset_rules_parse_and_apply(self) -> None:
        rules = ingest_footage.parse_clock_offsets(
            [
                "DJI_=2025-01-01T00:03:10@2025-01-01T12:00:00",
                "gx*.mp4=20250105_235900@20250106_000100",
                "Cam B=03:10:00@12:00:00",
                "late=23:50:00@00:10:00",
            ]
        )
        self.assertEqual(
            [r.delta.total_seconds() for r in rules],
            [11 * 3600 + 56 * 60 + 50, 120, 8 * 3600 + 50 * 60, 20 * 60],
        )
        apply = lambda d, t, rel, rs=rules: ingest_footage.apply_clock_offset(d, t, rel, rel.rsplit("/", 1)[-1], rs)[:2]  # noqa: E731
        self.assertEqual(apply("20250101", "090000", "cam/DJI_0001.mp4"), ("20250101", "205650"))
        self.assertEqual(apply("20250105", "235950", "GX010001.MP4"), ("20250106", "000150"))  # Past midnight.
        self.assertEqual(apply("20250105", "100000", "cam b/x.mp4"), ("20250105", "185000"))
        self.assertEqual(apply("20250105", "235000", "late.mp4"), ("20250106", "001000"))  # Shorter way round.
        self.assertEqual(apply("20250105", "100000", "other.mp4"), ("20250105", "100000"))
        for bad in ("nopattern", "x=2025-01-01T00:00:00", "x=00:00:00@2025-01-01T00:00:00", "=1:00:00@2:00:00", "x=abc@def"):
            with self.assertRaises(ValueError, msg=bad):
                ingest_footage.parse_clock_offsets([bad])

    def _ingest_dates(self, root: Path, files: dict, *extra: str) -> tuple[int, str]:
        """Ingest stub files. `files` maps rel_path to (date, tod, date_source)."""
        raw = root / "raw"
        shutil.rmtree(raw, ignore_errors=True)
        for rel in files:
            (raw / rel).parent.mkdir(parents=True, exist_ok=True)
            (raw / rel).write_bytes(b"stub")

        def probe(path: Path) -> dict:
            date, tod, src = files[path.relative_to(raw).as_posix()]
            return {"date": date, "tod": tod, "width": 1920, "height": 1080, "fps": "25/1",
                    "color_transfer": "bt709", "is_hlg": False, "src_dur": 10.0,
                    "has_audio": True, "encoder": "", "date_source": src}

        err = io.StringIO()
        with (
            patch.object(ingest_footage, "probe_video_file", side_effect=probe),
            patch.object(paths, "TECHNICAL_JSON", root / "technical.json"),
            patch.object(paths, "EDITORIAL_JSON", root / "editorial.json"),
            patch.object(paths, "SUBTITLES_SOURCE_JSON", root / "subtitles_source.json"),
            patch.object(paths, "SELECTS_JSON", root / "selects.json"),
            patch.object(paths, "DATE_OVERRIDES_JSON", root / "date_overrides.json"),
            patch.object(paths, "ensure_dirs"),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(err),
        ):
            code = ingest_footage.main(["--raw-dir", str(raw), *extra])
        return code, err.getvalue()

    def test_ingest_clock_offset_and_date_overrides_keep_clip_ids(self) -> None:
        root = self.root / "dates"
        files = {
            "A_cam/DJI_0001.mp4": ("20250101", "090000", "name"),
            "B_phone/clip1.mp4": ("20250101", "100000", "quicktime"),
            "B_phone/Clip2.MP4": ("20250104", "120000", "mtime"),  # Copied: not a recording time.
        }
        code, err = self._ingest_dates(root, files)
        self.assertEqual(code, 0)
        self.assertIn("1 clip(s) have no recording time", err)
        self.assertIn("B_phone/Clip2.MP4", err)
        tech = models.load_technical(root / "technical.json")
        ids = {t.rel_path: cid for cid, t in tech.items()}
        self.assertEqual([t.idx for t in tech.values()], [1, 2, 3])

        # The camera clock was 11 h 56 min 50 s slow, so its clip belongs on the evening before.
        code, err = self._ingest_dates(
            root, files, "--clock-offset", "dji_=2025-01-01T00:03:10@2025-01-01T12:00:00",
            "--clock-offset", "nomatch=10:00:00@11:00:00",
        )
        self.assertEqual(code, 0)
        self.assertIn("--clock-offset 'nomatch=10:00:00@11:00:00' matches no file", err)
        tech = models.load_technical(root / "technical.json")
        dji = tech[ids["A_cam/DJI_0001.mp4"]]
        self.assertEqual((dji.date, dji.tod), ("20250101", "205650"))
        self.assertEqual({t.rel_path: cid for cid, t in tech.items()}, ids)  # Ids are permanent.
        self.assertEqual(tech[ids["A_cam/DJI_0001.mp4"]].idx, 2)  # ... but the order follows time.
        # A date override (matched without regard to case) goes after the offset and replaces it.
        models.save_date_overrides(
            {
                "b_phone/clip2.mp4": models.DateOverride("20250102", "081500", "user"),
                "A_CAM/dji_0001.MP4": models.DateOverride("20241231", "", "agent"),
                "gone.mp4": models.DateOverride("20250103", "000000"),
            },
            root / "date_overrides.json",
        )
        before = (root / "date_overrides.json").read_bytes()
        code, err = self._ingest_dates(
            root, files, "--clock-offset", "dji_=2025-01-01T00:03:10@2025-01-01T12:00:00"
        )
        self.assertEqual(code, 0)
        self.assertNotIn("have no recording time", err)
        self.assertIn("'gone.mp4' matches no file", err)
        tech = models.load_technical(root / "technical.json")
        editorial = models.load_editorial(root / "editorial.json")
        c2 = tech[ids["B_phone/Clip2.MP4"]]
        self.assertEqual((c2.date, c2.tod), ("20250102", "081500"))
        dji = tech[ids["A_cam/DJI_0001.mp4"]]
        self.assertEqual((dji.date, dji.tod), ("20241231", "205650"))  # Date replaced, time kept.
        self.assertEqual(editorial[ids["A_cam/DJI_0001.mp4"]].day_num, 1)
        self.assertEqual(editorial[ids["B_phone/clip1.mp4"]].day_num, 2)
        self.assertEqual(editorial[ids["B_phone/Clip2.MP4"]].day_num, 3)
        self.assertEqual({t.rel_path: cid for cid, t in tech.items()}, ids)
        # Ingest never rewrites the overrides file, and a new file gets the next free id.
        self.assertEqual((root / "date_overrides.json").read_bytes(), before)
        files["B_phone/new.mp4"] = ("20250103", "090000", "name")
        self._ingest_dates(root, files, "--clock-offset", "dji_=2025-01-01T00:03:10@2025-01-01T12:00:00")
        tech = models.load_technical(root / "technical.json")
        self.assertEqual(tech["c004"].rel_path, "B_phone/new.mp4")
        self.assertEqual({t.rel_path: cid for cid, t in tech.items() if cid != "c004"}, ids)

    def test_ingest_dry_run_shows_date_corrections_and_bad_input_fails(self) -> None:
        root = self.root / "dry"
        files = {"A.mp4": ("20250101", "090000", "name")}
        code, _ = self._ingest_dates(root, files, "--clock-offset", "broken")
        self.assertEqual(code, 1)
        (root).mkdir(parents=True, exist_ok=True)
        (root / "date_overrides.json").write_text('{"schema_version": 1, "clips": {"A.mp4": {"date": "x"}}}')
        code, _ = self._ingest_dates(root, files)
        self.assertEqual(code, 1)

    # -- item 9: split_reels.py --------------------------------------------------

    def test_split_reels_shot_building_and_merging(self) -> None:
        def scores(cuts: dict[int, float], n: int, fps: float = 10.0):
            return [split_reels.FrameScore(i, i / fps, cuts.get(i, 0.3)) for i in range(n)]

        # Cuts at 10 (1.0 s), 14 (1.4 s), 40 (4.0 s) and 45 (4.5 s) of a 6 s reel.
        sc = scores({10: 20.0, 14: 9.0, 40: 30.0, 45: 7.0, 20: 6.9}, 60)
        shots = split_reels.build_shots(sc, 6.0, threshold=7.0, min_shot_s=1.5)
        # 1.0-1.4 joins the shot before it (making 1.4 s, still short, so it joins the next
        # one); 4.0-4.5 is short too and joins the shot before it. 4.5-6.0 is long enough.
        self.assertEqual([(s.start_frame, s.end_frame) for s in shots], [(0, 45), (45, 60)])
        self.assertEqual([round(s.start_s, 1) for s in shots], [0.0, 4.5])
        self.assertEqual([s.index for s in shots], [1, 2])
        self.assertEqual(shots[1].end_s, 6.0)
        self.assertEqual(shots[0].frames + shots[1].frames, 60)
        # Without a minimum, every cut counts; a score just under the threshold does not.
        shots = split_reels.build_shots(sc, 6.0, threshold=7.0, min_shot_s=0.0)
        self.assertEqual([s.start_frame for s in shots], [0, 10, 14, 40, 45])
        self.assertEqual(shots[1].score, 20.0)
        # A short first shot joins the one after it, so the result starts at frame 0.
        shots = split_reels.build_shots(scores({5: 20.0}, 40), 4.0, min_shot_s=1.5)
        self.assertEqual([(s.start_frame, s.end_frame, s.score) for s in shots], [(0, 40, 0.0)])
        self.assertEqual(split_reels.build_shots([], 1.0), [])

        text = "frame:0    pts:0       pts_time:0\nlavfi.scd.score=0.000\nframe:1    pts:512     pts_time:0.04\nlavfi.scd.score=12.5\n"
        parsed = split_reels.parse_scdet_metadata(text)
        self.assertEqual([(f.n, f.t, f.score) for f in parsed], [(0, 0.0, 0.0), (1, 0.04, 12.5)])
        self.assertTrue(split_reels.is_intra_only("ProRes"))
        self.assertFalse(split_reels.is_intra_only("h264"))
        self.assertFalse(split_reels.is_intra_only("hevc"))
        files, manifest = split_reels.plan_targets(Path("x/reel.mov"), Path("o"), 2, copy=True)
        self.assertEqual([f.name for f in files], ["reel_shot001.mov", "reel_shot002.mov"])
        files, manifest = split_reels.plan_targets(Path("x/reel.mov"), Path("o"), 1, copy=False)
        self.assertEqual((files[0].name, manifest.name), ("reel_shot001.mp4", "reel_shots.json"))
        cmd = split_reels.cut_command(Path("in.mp4"), Path("o.mp4"), split_reels.Shot(1, 10, 20, 0.4, 0.8), {"has_audio": True}, False)
        self.assertIn("-n", cmd)  # FFmpeg itself refuses to overwrite.
        self.assertIn("trim=start_frame=10:end_frame=20,setpts=PTS-STARTPTS", cmd)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_split_reels_on_generated_reels_copy_and_reencode(self) -> None:
        def make(name: str, *codec: str) -> Path:
            out = self.root / name
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error",
                 "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=25:duration=2",
                 "-f", "lavfi", "-i", "mandelbrot=size=160x90:rate=25",
                 "-f", "lavfi", "-i", "color=c=red:size=160x90:rate=25:duration=0.8",
                 "-f", "lavfi", "-i", "mandelbrot=size=160x90:rate=25:start_scale=0.01",
                 "-f", "lavfi", "-i", "sine=frequency=330:duration=6.8",
                 "-filter_complex",
                 "[1:v]trim=duration=2,setpts=PTS-STARTPTS[m];[3:v]trim=duration=2,setpts=PTS-STARTPTS[n];"
                 "[0:v][m][2:v][n]concat=n=4:v=1:a=0,format=yuv420p[v]",
                 "-map", "[v]", "-map", "4:a", *codec, str(out)],
                check=True,
            )
            return out

        def frames(path: Path) -> int:
            res = subprocess.run(
                ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v",
                 "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)],
                capture_output=True, text=True, check=True,
            )
            return int(res.stdout.strip())

        log: list[str] = []
        reel = make("reel.mp4", "-c:v", "libx264", "-c:a", "aac")
        out = self.root / "shots_mp4"
        # Dry run writes nothing.
        self.assertEqual(split_reels.split_reel(reel, out, dry_run=True, log=log.append), 0)
        self.assertFalse(out.exists())
        self.assertEqual(split_reels.split_reel(reel, out, log=log.append), 0)
        manifest = json.loads((out / "reel_shots.json").read_text())
        self.assertEqual(manifest["method"], "reencode")
        shots = manifest["shots"]
        self.assertEqual([(s["start_frame"], s["frames"]) for s in shots], [(0, 50), (50, 70), (120, 50)])
        for sh in shots:  # Frame-exact.
            self.assertEqual(frames(out / sh["file"]), sh["frames"])
        self.assertEqual(sum(frames(out / sh["file"]) for sh in shots), frames(reel))
        # Never overwrites: a second run refuses, and changes nothing.
        before = {p.name: p.read_bytes() for p in out.iterdir()}
        log.clear()
        self.assertEqual(split_reels.split_reel(reel, out, log=log.append), 1)
        self.assertTrue(any("Refusing to overwrite" in line for line in log))
        self.assertEqual({p.name: p.read_bytes() for p in out.iterdir()}, before)
        (out / "reel_shot002.mp4").unlink()  # One missing file: still refuses (manifest exists).
        self.assertEqual(split_reels.split_reel(reel, out, log=log.append), 1)
        self.assertFalse((out / "reel_shot002.mp4").exists())
        # A smaller minimum keeps the 0.8 s shot; a higher threshold finds fewer cuts.
        out2 = self.root / "shots_short"
        self.assertEqual(split_reels.split_reel(reel, out2, min_shot_s=0.5, log=log.append), 0)
        self.assertEqual(len(json.loads((out2 / "reel_shots.json").read_text())["shots"]), 4)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(split_reels.main([str(reel), "--out", str(self.root / "shots_cli"), "--threshold", "50"]), 0)
        self.assertEqual(len(json.loads((self.root / "shots_cli" / "reel_shots.json").read_text())["shots"]), 1)

        enc = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
        if "prores_ks" in enc:
            mov = make("reel.mov", "-c:v", "prores_ks", "-c:a", "pcm_s16le")
            outm = self.root / "shots_mov"
            self.assertEqual(split_reels.split_reel(mov, outm, log=log.append), 0)
            man = json.loads((outm / "reel_shots.json").read_text())
            self.assertEqual(man["method"], "copy")  # Intra-only: stream copy.
            self.assertTrue(all(sh["file"].endswith(".mov") for sh in man["shots"]))
            for sh in man["shots"]:
                self.assertEqual(frames(outm / sh["file"]), sh["frames"])

    def test_split_reels_usage_errors(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(split_reels.main([str(self.root / "missing.mp4")]), 2)
            stub = self.root / "s.mp4"
            stub.write_bytes(b"x")
            self.assertEqual(split_reels.main([str(stub), "--threshold", "0"]), 2)
            self.assertEqual(split_reels.main([str(stub), "--dry-run"]), 1)  # Not a video.


if __name__ == "__main__":
    unittest.main()
