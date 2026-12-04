"""Gradio web UI for Agnipankh Upscaler.

Upload a video -> pick scale + Real-ESRGAN model -> optional RIFE
interpolation, grade preset and burned-in subtitles -> get the upscaled
video back with its original audio.

Runs on a Hugging Face Space as-is (Gradio app), on Colab (share=True),
or locally. Needs a GPU for the AI backends; on CPU use backend
"passthrough" (lanczos) only as a pipeline smoke test.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import gradio as gr

from upscaler import probe_video
from upscaler.edl import composite
from upscaler.grade import PHOENIX_PRESETS, PRESETS, get_preset
from upscaler.realesrgan import MODELS, upscale_video
from upscaler.rife import interpolate

MODEL_CHOICES = [
    (f"{name} — {info[2]}", name) for name, info in MODELS.items()
]
GRADE_CHOICES = ["auto", "none"] + sorted(PRESETS) + sorted(PHOENIX_PRESETS)


def run_upscale(video_path: str, model: str, scale: int,
                do_rife: bool, grade: str, do_subtitles: bool,
                subtitle_text: str, progress=gr.Progress()):
    if not video_path:
        raise gr.Error("Please upload a video first.")
    src = Path(video_path)
    info = probe_video(src)
    progress(0.05, desc=f"Probed {src.name}: {info.width}x{info.height} "
                        f"@{info.fps:.2f}fps, {info.duration:.1f}s")
    with tempfile.TemporaryDirectory(prefix="agnipankh-") as tmp:
        tmp = Path(tmp)
        upscaled = tmp / f"{src.stem}_up{scale}x.mp4"
        progress(0.1, desc="Upscaling with Real-ESRGAN …")
        upscale_video(src, upscaled, model=model, scale=scale,
                      backend="auto", work_dir=tmp / "work")
        current = upscaled
        if do_rife:
            progress(0.7, desc="Interpolating frames (RIFE) …")
            rife_out = tmp / f"{src.stem}_up{scale}x_rife.mp4"
            interpolate(current, rife_out, factor=2)
            current = rife_out
        if grade and grade != "none":
            progress(0.85, desc=f"Applying grade: {grade} …")
            from upscaler.grade import apply_grade, auto_grade
            filt = auto_grade(current)[0] if grade == "auto" else get_preset(grade)
            graded = tmp / f"{src.stem}_up{scale}x_graded.mp4"
            apply_grade(current, graded, filt)
            current = graded
        if do_subtitles and subtitle_text.strip():
            progress(0.92, desc="Burning in subtitles …")
            from upscaler.subtitles import _srt_timestamp
            srt = tmp / "subs.srt"
            srt.write_text(
                f"1\n{_srt_timestamp(0.0)} --> "
                f"{_srt_timestamp(info.duration)}\n"
                f"{subtitle_text.strip().upper()}\n")
            subbed = tmp / f"{src.stem}_up{scale}x_subbed.mp4"
            composite(current, [], srt, subbed, tmp)
            current = subbed
        final = Path(tempfile.gettempdir()) / current.name
        final.write_bytes(current.read_bytes())
        progress(1.0, desc="Done")
        return str(final), (
            f"{src.name}: {info.width}x{info.height} -> "
            f"{info.width * scale}x{info.height * scale} "
            f"({model}, RIFE={'on' if do_rife else 'off'}, "
            f"grade={grade}, subs={'on' if do_subtitles else 'off'})")


with gr.Blocks(title="Agnipankh Upscaler") as demo:
    gr.Markdown(
        "# Agnipankh Upscaler\n"
        "Free, open-source AI video upscaler — Real-ESRGAN + optional RIFE.\n"
        "Built for **The Last Phoenix / Agnipankh**. "
        "Your video never leaves this Space except to be processed.")
    with gr.Row():
        with gr.Column():
            video_in = gr.Video(label="Input video (mp4/mov)")
            model = gr.Dropdown(
                choices=[c[1] for c in MODEL_CHOICES],
                value="realesrgan-x2plus", label="Real-ESRGAN model")
            scale = gr.Radio([2, 4], value=2, label="Upscale factor")
            do_rife = gr.Checkbox(label="RIFE frame interpolation (2x fps)",
                                  value=False)
            grade = gr.Dropdown(choices=GRADE_CHOICES, value="none",
                                label="Grade preset (auto = measured, subtle)")
            do_subtitles = gr.Checkbox(label="Burn in one subtitle line",
                                       value=False)
            subtitle_text = gr.Textbox(
                label="Subtitle text (shown whole clip, UPPERCASE)",
                placeholder="Aag ne usey liya. Aag ne hi usey wapas diya.")
            btn = gr.Button("Upscale", variant="primary")
        with gr.Column():
            video_out = gr.Video(label="Upscaled video")
            status = gr.Textbox(label="Status", interactive=False)
    btn.click(run_upscale,
              inputs=[video_in, model, scale, do_rife, grade,
                      do_subtitles, subtitle_text],
              outputs=[video_out, status])

if __name__ == "__main__":
    demo.launch(share=False)
