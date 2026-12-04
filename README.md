# Agnipankh Upscaler

Free, open-source AI video upscaler — **Real-ESRGAN + optional RIFE**,
with a Gradio web UI. Built for **The Last Phoenix / Agnipankh**
(a Hinglish feature film) to upscale 1248×704 clips to 1080p/4K
without paying for Topaz.

- **Upscale** any mp4/mov 2x or 4x (RealESRGAN-x2plus / x4plus /
  animevideov3), original audio preserved.
- **RIFE interpolation** doubles the frame rate (optional).
- **Grade presets** incl. the film's own looks (DUST, DUSK AMBER,
  ASH NIGHT, FURNACE, MEMORY 2024, THAKRAL COLD) + measured auto-grade.
- **Subtitles** — free Whisper word timestamps → 2-word UPPERCASE cues,
  burned in with the platform safe-zone style.
- **EDL render** — cut a timeline from JSON, graded segments + 30ms
  audio fades, lossless concat, overlays, subtitles last, -14 LUFS.
- **QC images** — filmstrip + waveform PNGs at any time range or cut.
- **Consistency checks** — reference-frame continuity between clips.
- **Batch + resume** — checkpointed folder upscale; interrupted runs
  resume instead of restarting.
- **NLE export** — FCPXML (Final Cut) + FCP7 XML (Premiere/Resolve)
  timelines from your cut.
- **Library registry** — `library.yaml` per media library.

## Quick start — Google Colab (free T4 GPU, recommended)

1. Push this repo to GitHub (see `PUSH_TO_GITHUB.md`).
2. Open `colab/Agnipankh_Upscaler.ipynb` in Colab (GPU runtime).
3. Set `REPO_URL`, run all cells. Put clips in Drive at
   `MyDrive/last-phoenix/clips/` — outputs land in
   `MyDrive/last-phoenix/upscaled-2x/`.
4. Test **one clip first**, check the QC images, then run the batch.

## Run locally / Kaggle

```bash
git clone https://github.com/<you>/agnipankh-upscaler.git
cd agnipankh-upscaler
pip install -r requirements.txt        # needs a GPU for the AI backends
# optional, faster backend (no torch needed):
#   download realesrgan-ncnn-vulkan + rife-ncnn-vulkan releases, put on PATH

# Web UI
python app.py

# One clip (2x, ncnn backend if present, else torch)
python -c "from upscaler.realesrgan import upscale_video; \
  upscale_video('clip.mp4', 'clip_up2x.mp4', scale=2)"

# Whole folder, resumable
python -m batch.upscale_folder --input ./clips --output ./upscaled-2x \
  --project last-phoenix --model realesrgan-x2plus --scale 2 --grade auto

# EDL render (see upscaler/edl.py for the JSON format)
python -m upscaler.edl edit/edl.json -o edit/final.mp4 --build-subtitles
```

## Hugging Face Space

`app.py` is a plain Gradio app — it runs as a Space as-is. Create a
Space (Gradio SDK), push this repo, done. Free CPU Spaces will be
slow (AI upscale needs GPU); for the demo use a GPU Space or point
users at the Colab notebook.

## How it works

```
video -> ffmpeg PNG frames -> Real-ESRGAN (2x/4x) -> ffmpeg remux + audio
                                        -> optional RIFE -> optional grade/subs
```

The official Real-ESRGAN video approach. Weights (~64 MB for x2plus)
download once from the official GitHub releases into
`~/.cache/agnipankh-upscaler/`.

## What it is NOT

- Not Topaz. Real-ESRGAN sharpens and rebuilds detail frame-by-frame;
  it does not have Topaz Starlight's generative rebuild or temporal
  optical-flow consistency. On clean AI-generated footage the gap is
  small; on noisy archival footage Topaz is still better.
- The `passthrough` backend is a lanczos scale for pipeline smoke
  tests only — never present it as AI upscaling.

## Credits

- Real-ESRGAN (BSD-3) — the upscaler. Video2X (AGPL) — pipeline ideas.
- video-use (MIT) — grading chain, EDL render, QC image, self-eval loop.
- ViMax (MIT) — session/resume + consistency-check patterns.
- ButterCut (PolyForm Noncommercial) — **ideas only**: library/cut
  organization, word-level transcripts, XML timeline export.
  No ButterCut code is in this repo.
- Faster-Whisper — free transcription (replaces paid ElevenLabs Scribe).

Full texts: `THIRD-PARTY-LICENSES.md`. Our code: MIT (`LICENSE`).
