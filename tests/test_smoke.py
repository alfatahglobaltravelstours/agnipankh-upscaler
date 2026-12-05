"""Portable tests: they build their own test clips with ffmpeg, so they run
anywhere (laptop, Colab, CI) without the film's media.

    python -m pytest tests/ -v

Fast tests use the `passthrough` backend (no model download). Tests marked
"model" download the small official Real-ESRGAN weights (2-5 MB) once and
run real inference on CPU; skip them with AGNIPANKH_SKIP_MODEL_TESTS=1.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from upscaler import probe_video  # noqa: E402
from upscaler.consistency import check_continuity  # noqa: E402
from upscaler.engine import (EnhanceSettings, count_frames, enhance_video,  # noqa: E402
                             plan_geometry)
from upscaler.frames import extract_frames  # noqa: E402
from upscaler.session import SessionStore  # noqa: E402

SKIP_MODELS = os.environ.get("AGNIPANKH_SKIP_MODEL_TESTS") == "1"


def make_clip(path: Path, w=160, h=90, fps=24, seconds=1.0, audio=True) -> Path:
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi",
           "-i", f"testsrc2=size={w}x{h}:rate={fps}:duration={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
                "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, check=True)
    return path


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        os.environ["AGNIPANKH_WORK"] = str(self.tmp / "work")

    def tearDown(self):
        self._tmp.cleanup()


class GeometryTests(unittest.TestCase):
    def test_scale(self):
        g = plan_geometry(1248, 704, 2, None, "pad")
        self.assertEqual(g["final"], (2496, 1408))

    def test_4k_pad_keeps_aspect(self):
        g = plan_geometry(1248, 704, 2, "4k", "pad")
        self.assertEqual(g["final"], (3840, 2160))
        rw, rh = g["resize"]
        self.assertAlmostEqual(rw / rh, 1248 / 704, delta=0.01)
        self.assertLessEqual(rw, 3840)

    def test_crop_fills(self):
        g = plan_geometry(1248, 704, 2, "1080p", "crop")
        self.assertEqual(g["final"], (1920, 1080))
        self.assertGreaterEqual(g["resize"][0], 1920)
        self.assertGreaterEqual(g["resize"][1], 1080)

    def test_portrait_target(self):
        g = plan_geometry(704, 1248, 2, "1080p", "fit")
        self.assertLessEqual(g["final"][0], 1080)


class PipelineTests(Base):
    def test_passthrough_with_audio(self):
        clip = make_clip(self.tmp / "a.mp4")
        out = self.tmp / "out.mp4"
        rep = enhance_video(clip, out, EnhanceSettings(backend="passthrough"))
        info = probe_video(out)
        self.assertEqual((info.width, info.height), (320, 180))
        self.assertTrue(info.has_audio)
        self.assertEqual(rep["frames"], 24)
        self.assertEqual(count_frames(out), 24)
        self.assertTrue(rep["audio"].startswith("copy"))
        self.assertTrue(Path(str(out) + ".json").exists())
        self.assertFalse((self.tmp / "work").exists() and any((self.tmp / "work").iterdir()))

    def test_silent_clip(self):
        clip = make_clip(self.tmp / "s.mp4", audio=False)
        out = self.tmp / "s_out.mp4"
        enhance_video(clip, out, EnhanceSettings(backend="passthrough", stabilize=0.5))
        self.assertFalse(probe_video(out).has_audio)
        self.assertEqual(count_frames(out), 24)

    def test_preview_range_and_target(self):
        clip = make_clip(self.tmp / "p.mp4", seconds=2.0)
        out = self.tmp / "p_out.mp4"
        rep = enhance_video(clip, out, EnhanceSettings(
            backend="passthrough", target="640x360", fit="pad",
            start=0.5, duration=0.5, grain=0.3, recover_detail=0.3))
        info = probe_video(out)
        self.assertEqual((info.width, info.height), (640, 360))
        self.assertEqual(rep["frames"], 12)
        self.assertAlmostEqual(info.duration, 0.5, delta=0.1)

    def test_repeat_runs_do_not_mix(self):
        clip_long = make_clip(self.tmp / "long.mp4", seconds=1.0)
        clip_short = make_clip(self.tmp / "short.mp4", seconds=0.25)
        out = self.tmp / "same_name.mp4"
        enhance_video(clip_long, out, EnhanceSettings(backend="passthrough"))
        enhance_video(clip_short, out, EnhanceSettings(backend="passthrough"))
        self.assertEqual(count_frames(out), 6)

    def test_legacy_extract_frames_clears_folder(self):
        a = make_clip(self.tmp / "a.mp4", seconds=1.0)
        b = make_clip(self.tmp / "b.mp4", seconds=0.25)
        d = self.tmp / "frames"
        self.assertEqual(len(extract_frames(a, d)), 24)
        self.assertEqual(len(extract_frames(b, d)), 6)

    def test_bad_start_rejected(self):
        clip = make_clip(self.tmp / "x.mp4")
        with self.assertRaises(ValueError):
            enhance_video(clip, self.tmp / "y.mp4",
                          EnhanceSettings(backend="passthrough", start=5.0))


class ContinuityAndSessionTests(Base):
    def test_rotated_frame_warns(self):
        from PIL import Image
        clip = make_clip(self.tmp / "c.mp4")
        first = extract_frames(clip, self.tmp / "f")[0]
        rot = self.tmp / "rot.png"
        Image.open(first).rotate(180).save(rot)
        self.assertEqual(check_continuity(first, first)["verdict"], "pass")
        self.assertEqual(check_continuity(first, rot)["verdict"], "warn")

    def test_session_resume(self):
        store = SessionStore(self.tmp, "t")
        sid = store.start_session("smoke", params={})
        store.checkpoint(sid, "a", "done")
        self.assertEqual(store.pending_keys(sid, ["a", "b"]), ["b"])


class EditToolTests(Base):
    """The non-upscale tools (QC images, EDL render, NLE XML, grading)."""

    def setUp(self):
        super().setUp()
        self.clip = make_clip(self.tmp / "edit.mp4", w=320, h=180, seconds=7.0)

    def test_qc_image(self):
        from upscaler.qc import render_qc_image
        out = render_qc_image(self.clip, 1.0, 4.0, self.tmp / "qc.png", n_frames=4)
        self.assertTrue(out.exists() and out.stat().st_size > 0)

    def test_edl_render(self):
        from upscaler.edl import render_edl
        edl = {"sources": {"sh01": str(self.clip)},
               "ranges": [{"source": "sh01", "start": 1.0, "end": 3.0},
                          {"source": "sh01", "start": 4.0, "end": 6.0}],
               "grade": "subtle"}
        p = self.tmp / "edl.json"
        p.write_text(json.dumps(edl))
        out = render_edl(p, self.tmp / "final.mp4", quality="draft", no_loudnorm=True)
        self.assertAlmostEqual(probe_video(out).duration, 4.0, delta=0.6)

    def test_timeline_xml(self):
        from upscaler.timeline_xml import export_timeline
        clips = [{"path": str(self.clip), "start_at": 0.0, "duration": 5.0,
                  "total_duration": 7.0, "name": "LP-TEST-SH01"}]
        for path in export_timeline(clips, self.tmp, fps=24.0).values():
            self.assertIn("LP-TEST-SH01", path.read_text())

    def test_auto_grade(self):
        from upscaler.grade import auto_grade, get_preset
        filt, stats = auto_grade(self.clip, duration=2.0)
        self.assertIsInstance(filt, str)
        self.assertIn("y_mean", stats)
        self.assertIn("contrast", get_preset("subtle"))


@unittest.skipIf(SKIP_MODELS, "model tests disabled")
class ModelTests(Base):
    """Real inference on CPU with the small compact models."""

    def test_registry_loads_every_small_model_strictly(self):
        from upscaler.models import load_model
        for name in ("realesr-animevideov3", "realesr-general-x4v3"):
            net, spec = load_model(name)          # strict=True inside
            self.assertEqual(spec.native_scale, 4)

    def test_denoise_blend(self):
        from upscaler.models import load_model
        a, _ = load_model("realesr-general-x4v3", denoise=1.0)
        b, _ = load_model("realesr-general-x4v3", denoise=0.0)
        pa = next(a.parameters())
        pb = next(b.parameters())
        self.assertFalse(bool((pa == pb).all()))

    def test_fast_mode_end_to_end(self):
        clip = make_clip(self.tmp / "m.mp4", w=96, h=54, seconds=0.5)
        out = self.tmp / "m_out.mp4"
        rep = enhance_video(clip, out, EnhanceSettings(mode="fast", target="1080p"))
        self.assertEqual(rep["model"], "realesr-general-x4v3")
        self.assertEqual(rep["backend"], "torch")
        info = probe_video(out)
        self.assertEqual((info.width, info.height), (1920, 1080))
        self.assertTrue(info.has_audio)
        data = json.loads(Path(str(out) + ".json").read_text())
        self.assertTrue(any("model gives 4x" in w for w in data["warnings"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
