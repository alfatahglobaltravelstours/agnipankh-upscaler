"""Smoke tests for Agnipankh Upscaler (no GPU, no model downloads).

Covers the ffmpeg-only paths with a real clip:
probe, frame extract, passthrough upscale, remux, auto-grade analysis,
QC image, EDL render of two short segments, FCPXML/FCP7 export,
consistency check and session checkpoints.

Run:  python -m pytest tests/ -v        (or: python tests/test_smoke.py)
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from upscaler import probe_video  # noqa: E402
from upscaler.consistency import check_continuity  # noqa: E402
from upscaler.edl import render_edl  # noqa: E402
from upscaler.frames import (extract_frames, frames_to_video,  # noqa: E402
                             upscale_passthrough)
from upscaler.grade import auto_grade, get_preset  # noqa: E402
from upscaler.qc import render_qc_image  # noqa: E402
from upscaler.session import SessionStore  # noqa: E402
from upscaler.timeline_xml import export_timeline  # noqa: E402

CLIP = Path.home() / "workspace/imagine_media" / (
    "media-generation-lp-a1-s01-sh01-0-a0fa70b6-a3dd-4acc-a259-2ea0bd00a286.mp4")


@unittest.skipUnless(CLIP.exists(), "sample clip missing")
class SmokeTests(unittest.TestCase):
    def test_probe_and_grade(self):
        info = probe_video(CLIP)
        self.assertGreater(info.duration, 0)
        self.assertEqual(info.width, 1248)
        # Regression: probe must see the audio stream (a -select_streams
        # v:0 bug once made has_audio always False -> silent upscales).
        self.assertTrue(info.has_audio)
        filt, stats = auto_grade(CLIP, duration=2.0)
        self.assertIsInstance(filt, str)
        self.assertIn("y_mean", stats)
        self.assertIn("contrast", get_preset("subtle"))

    def test_frame_pipeline_passthrough(self):
        info = probe_video(CLIP)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            frames = extract_frames(CLIP, tmp / "in", duration=1.0)
            self.assertGreaterEqual(len(frames), 10)
            up = upscale_passthrough(tmp / "in", tmp / "up", scale=2)
            self.assertEqual(len(up), len(frames))
            out = frames_to_video(tmp / "up", info.fps, tmp / "out.mp4",
                                  audio_from=CLIP)
            self.assertTrue(out.exists() and out.stat().st_size > 0)
            out_info = probe_video(out)
            self.assertEqual(out_info.width, info.width * 2)
            # Regression: remux must keep the original audio track.
            self.assertTrue(out_info.has_audio)

    def test_qc_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = render_qc_image(CLIP, 1.0, 4.0, Path(tmp) / "qc.png",
                                  n_frames=6)
            self.assertTrue(out.exists() and out.stat().st_size > 0)

    def test_edl_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            edl = {
                "sources": {"sh01": str(CLIP)},
                "ranges": [
                    {"source": "sh01", "start": 1.0, "end": 3.0,
                     "note": "mill burning"},
                    {"source": "sh01", "start": 4.0, "end": 6.0,
                     "note": "push-in"},
                ],
                "grade": "subtle",
            }
            edl_path = tmp / "edl.json"
            edl_path.write_text(json.dumps(edl))
            out = render_edl(edl_path, tmp / "final.mp4", quality="draft",
                             no_loudnorm=True)
            self.assertTrue(out.exists())
            self.assertAlmostEqual(probe_video(out).duration, 4.0, delta=0.6)

    def test_timeline_xml(self):
        with tempfile.TemporaryDirectory() as tmp:
            clips = [{"path": str(CLIP), "start_at": 0.0, "duration": 5.0,
                      "total_duration": 10.0, "name": "LP-A1-S01-SH01"}]
            outs = export_timeline(clips, Path(tmp), fps=25.0)
            for path in outs.values():
                text = path.read_text()
                self.assertIn("LP-A1-S01-SH01", text)
                self.assertGreater(len(text), 200)

    def test_consistency_and_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            frames = extract_frames(CLIP, tmp / "f", duration=0.5)
            first = frames[0]
            report = check_continuity(first, first)
            self.assertEqual(report["verdict"], "pass")
            self.assertAlmostEqual(report["hist_corr"], 1.0, places=2)
            store = SessionStore(tmp, "test-project")
            sid = store.start_session("smoke", params={})
            store.checkpoint(sid, "clip-a", "done")
            self.assertEqual(store.pending_keys(sid, ["clip-a", "clip-b"]),
                             ["clip-b"])
            store.finish_session(sid)
            self.assertEqual(store.summary(sid)["counts"], {"done": 1})


if __name__ == "__main__":
    unittest.main(verbosity=2)
