"""Multi-module pipeline integration test suite for the video-editing toolbox."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import align_source_subs  # noqa: E402
import audit_audio  # noqa: E402
import build as build_cli  # noqa: E402
import ingest_footage  # noqa: E402
import render_titles  # noqa: E402
import stabilize_gyroflow  # noqa: E402
import vet_clips  # noqa: E402
from v2 import (  # noqa: E402
    audio_engine,
    compiler,
    media,
    models,
    paths,
    storyboard,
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
    ) -> validator.ValidationReport:
        with (
            patch.object(paths, "ROOT", self.root),
            patch.object(paths, "PROJECT_DIR", self.root / "project"),
            patch.object(paths, "EDIT_V2", self.root / "project"),
            patch.object(paths, "RAW_MEDIA_ROOT", self.root / "footage"),
        ):
            return validator.validate_project(film, units, library, probe_music=probe_music)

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

    def test_stage3_filtergraph_rnnoise_atrim_partial_scope_and_outro_swell(self) -> None:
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

        fc_day = audio_engine.build_stage3_filtergraph(
            day_plan, rnnoise_model=self.root / "sh.rnnn"
        )
        fc_full = audio_engine.build_stage3_filtergraph(
            full_plan, rnnoise_model=self.root / "sh.rnnn"
        )
        fc_nomus = audio_engine.build_stage3_filtergraph(
            day_plan, no_music=True, rnnoise_model=self.root / "sh.rnnn"
        )

        for fc in (fc_day, fc_full, fc_nomus):
            chains = [c.strip() for c in fc.split(";\n") if c.strip()]
            stem_b_lines = [c for c in chains if c.endswith("[stem_b]")]
            self.assertEqual(len(stem_b_lines), 1)
            self.assertNotIn("arnndn", stem_b_lines[0])
            self.assertTrue(stem_b_lines[0].startswith("[1:a]"))

            stem_a_lines = [c for c in chains if c.endswith("[stem_a]")]
            self.assertEqual(len(stem_a_lines), 1)
            self.assertIn("atrim=start_sample=480", stem_a_lines[0])
            self.assertIn("apad=pad_len=480", stem_a_lines[0])
            self.assertIn("arnndn=", fc)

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
        rnnoise_stub = self.root / "sh.rnnn"
        rnnoise_stub.write_bytes(b"rnnn")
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
            patch.object(paths, "RNNOISE_MODEL", rnnoise_stub),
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


if __name__ == "__main__":
    unittest.main()
