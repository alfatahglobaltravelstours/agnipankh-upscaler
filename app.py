"""Gradio web UI — Agnipankh Enhance.

Topaz-style workflow: pick an enhancement mode, an exact output size,
tune recover-detail / denoise / stabilize / grain, render a short PREVIEW
first, judge it with the side-by-side video and the 100% crop, then
render the full shot with the same settings.

Every job writes into its own folder (outputs/<job-id>/), so two clips
with the same filename can never overwrite each other.

Runs on Colab (share=True), a Hugging Face GPU Space, or locally.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

import gradio as gr

from upscaler import probe_video
from upscaler.engine import MODES, EnhanceSettings, enhance_video
from upscaler.grade import PHOENIX_PRESETS, PRESETS, get_preset
from upscaler.models import MODELS

OUTPUT_ROOT = Path(os.environ.get("AGNIPANKH_OUTPUT", "outputs")).resolve()
MODE_CHOICES = [(m["label"], k) for k, m in MODES.items()]
TARGET_CHOICES = [("2x source", "x2"), ("4x source", "x4"), ("1080p", "1080p"),
                  ("1440p", "1440p"), ("4K UHD (3840x2160)", "4k")]
GRADE_CHOICES = ["none", "auto"] + sorted(PRESETS) + sorted(PHOENIX_PRESETS)


def _new_job_dir(stem: str) -> Path:
    job = OUTPUT_ROOT / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    job.mkdir(parents=True, exist_ok=False)
    return job


def mode_defaults(mode: str):
    m = MODES[mode]
    show_denoise = m.get("denoise") is not None
    return (gr.update(value=m.get("recover_detail", 0.0)),
            gr.update(value=m.get("denoise") or 0.5, visible=show_denoise),
            gr.update(value=m.get("stabilize", 0.0)))


def run(video_path, mode, target, fit, recover, denoise, stabilize, grain,
        preview, preview_start, preview_secs, model_override, codec, crf,
        do_rife, grade, progress=gr.Progress()):
    if not video_path:
        raise gr.Error("Upload a video first.")
    src = Path(video_path)
    info = probe_video(src)
    job = _new_job_dir(src.stem)
    tag = "preview" if preview else "full"
    out = job / f"{src.stem}_{mode}_{tag}.mp4"

    scale, tgt = (2, None) if target == "x2" else (4, None) if target == "x4" \
        else (2, target)
    s = EnhanceSettings(
        mode=mode, model=None if model_override in (None, "", "(mode default)")
        else model_override, scale=scale, target=tgt, fit=fit,
        recover_detail=recover, stabilize=stabilize,
        denoise=denoise if MODES[mode].get("denoise") is not None else None,
        grain=grain, codec=codec, crf=int(crf),
        start=float(preview_start) if preview else 0.0,
        duration=float(preview_secs) if preview else None)

    def prog(done, total):
        progress(min(done / total, 1.0) * 0.8 if total else 0.4,
                 desc=f"Enhancing {done}/{total or '?'} frames")

    progress(0.01, desc=f"{src.name}: {info.width}x{info.height} @ {info.fps:.2f}fps")
    try:
        report = enhance_video(src, out, s, progress=prog)
    except Exception as exc:
        raise gr.Error(f"Enhance failed: {exc}") from exc
    current = out
    notes = list(report["warnings"])

    if grade and grade != "none":
        progress(0.85, desc=f"Grade: {grade}")
        from upscaler.grade import apply_grade, auto_grade
        filt = auto_grade(current)[0] if grade == "auto" else get_preset(grade)
        graded = job / f"{current.stem}_graded.mp4"
        apply_grade(current, graded, filt)
        current = graded
    if do_rife:
        progress(0.9, desc="Frame interpolation")
        from upscaler.rife import interpolate_with_engine
        rife_out = job / f"{current.stem}_2xfps.mp4"
        _, engine = interpolate_with_engine(current, rife_out, factor=2)
        current = rife_out
        notes.append(f"frame interpolation engine: {engine}")

    progress(0.95, desc="Building comparisons")
    from upscaler.compare import crop_compare, side_by_side
    span_start = s.start
    sbs = side_by_side(src, current, job / "compare_side_by_side.mp4",
                       start=span_start, duration=s.duration)
    mid = min(1.0, max(0.0, (report["frames"] / info.fps) / 2))
    crop_png = crop_compare(_trim_ref(src, s, job), current,
                            job / "compare_crop_100pct.png", t=mid,
                            geometry=report["geometry"])

    summary = (f"{report['source']}  →  {report['result']}\n"
               f"mode={mode}  model={report.get('model')}  backend={report['backend']}  "
               f"device={report['device']}\n"
               f"audio: {report['audio']}   time: {report['seconds_total']}s "
               f"({report['fps_processing']} fps)\n"
               + ("\n".join(f"⚠ {n}" for n in notes) if notes else "no warnings")
               + f"\n\nsaved in: {job}")
    return str(current), str(sbs), str(crop_png), summary, json.dumps(report, indent=2)


def _trim_ref(src: Path, s: EnhanceSettings, job: Path) -> Path:
    """Original trimmed to the same range, so crop timestamps line up."""
    if not s.start and s.duration is None:
        return src
    import subprocess
    ref = job / "original_range.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{s.start:.3f}", "-i", str(src)]
    if s.duration:
        cmd += ["-t", f"{s.duration:.3f}"]
    cmd += ["-map", "0:v:0", "-c:v", "libx264", "-crf", "10", str(ref)]
    subprocess.run(cmd, check=True)
    return ref


with gr.Blocks(title="Agnipankh Enhance") as demo:
    gr.Markdown(
        "# Agnipankh Enhance\n"
        "Topaz-style AI video enhancement on free, open models. "
        "**Preview a few seconds first**, check the 100% crop, then render full.")
    with gr.Row():
        with gr.Column(scale=1):
            video_in = gr.Video(label="Input clip")
            mode = gr.Dropdown(MODE_CHOICES, value="natural", label="Enhancement mode")
            with gr.Row():
                target = gr.Dropdown(TARGET_CHOICES, value="x2", label="Output size")
                fit = gr.Radio(["pad", "fit", "crop"], value="pad",
                               label="Aspect (exact sizes only)")
            recover = gr.Slider(0, 1, value=0.25, step=0.05,
                                label="Recover original detail (higher = less AI look)")
            denoise = gr.Slider(0, 1, value=0.5, step=0.05, visible=False,
                                label="Denoise strength (0 keeps grain, 1 cleans)")
            stabilize = gr.Slider(0, 0.9, value=0.4, step=0.05,
                                  label="Temporal stabilization (anti-flicker)")
            grain = gr.Slider(0, 1, value=0.0, step=0.05, label="Film grain")
            with gr.Row():
                preview = gr.Checkbox(value=True, label="Preview only")
                preview_start = gr.Number(value=0, label="start (s)")
                preview_secs = gr.Number(value=3, label="seconds")
            with gr.Accordion("Advanced", open=False):
                model_override = gr.Dropdown(["(mode default)"] + sorted(MODELS),
                                             value="(mode default)", label="Model override")
                codec = gr.Radio(["h264", "h265"], value="h264", label="Codec")
                crf = gr.Slider(10, 28, value=16, step=1, label="CRF (lower = bigger, better)")
                grade = gr.Dropdown(GRADE_CHOICES, value="none", label="Grade after enhance")
                do_rife = gr.Checkbox(False, label="Double frame rate (RIFE). "
                                      "Keep 24fps unless you need slow motion.")
            btn = gr.Button("Enhance", variant="primary")
        with gr.Column(scale=1):
            video_out = gr.Video(label="Result")
            compare_vid = gr.Video(label="Side by side: original | enhanced")
            compare_img = gr.Image(label="100% crop: plain resize | enhanced")
            status = gr.Textbox(label="Summary", lines=7, interactive=False)
            with gr.Accordion("Full job report (JSON)", open=False):
                report_box = gr.Code(language="json")
    mode.change(mode_defaults, inputs=mode, outputs=[recover, denoise, stabilize])
    btn.click(run, inputs=[video_in, mode, target, fit, recover, denoise, stabilize,
                           grain, preview, preview_start, preview_secs, model_override,
                           codec, crf, do_rife, grade],
              outputs=[video_out, compare_vid, compare_img, status, report_box])

if __name__ == "__main__":
    demo.queue().launch(share=bool(os.environ.get("COLAB_RELEASE_TAG")),
                        allowed_paths=[str(OUTPUT_ROOT)])
