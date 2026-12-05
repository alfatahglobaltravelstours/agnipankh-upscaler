# Agnipankh Upscaler — Agnipankh Enhance v0.2

Free, open-source AI video enhancement with a Topaz-style workflow.
Built for **The Last Phoenix / Agnipankh** to take 1248×704 clips to
1080p / 1440p / 4K.

## What it does

| Mode | Model inside | Topaz model with the same *role* | Use it for |
|---|---|---|---|
| `natural` | Real-ESRGAN x2plus | Proteus Natural | Default for clean cinematic shots |
| `fast` | realesr-general-x4v3 | Artemis | Many times faster; good first pass on all 46 clips |
| `detail` | Real-ESRGAN x4plus | Rhea | Fabric, feathers, buildings, landscapes |
| `denoise` | general-x4v3 at full denoise | Nyx | Noisy / heavily compressed shots |
| `animation` | realesr-animevideov3 | Gaia | Stylized or CG shots |
| `generative` | SeedVR2 3B (optional install) | Starlight | Selected hero shots only — experimental |

The same role does **not** mean the same quality as Topaz. These are free models.

Controls on every mode, the same ideas as Topaz's sliders:

- **Recover original detail** (0–1): blends the AI frame with a clean resize of the source. Higher values look more like the original and less "AI plastic".
- **Denoise strength** (0–1, `fast`/`denoise` only): 0 keeps grain, 1 cleans fully. This blends the two official general-x4v3 weight sets.
- **Temporal stabilization** (0–0.9): Real-ESRGAN works one frame at a time, so fine texture shimmers. This uses optical flow on the source frames to carry the previous enhanced frame forward and blend it in. It only blends where the motion estimate is reliable, which avoids ghosting, and it resets on scene cuts. In our test on a static shot with heavy grain, shimmer dropped by about 24% at 0.5 and 36% at 0.8.
- **Exact output**: 2×, 4×, 1080p, 1440p, 4K UHD or WxH, with `pad` (letterbox), `fit` or `crop`. The aspect ratio is always kept. 1248×704 at 2× gives 2496×1408, which is not exactly 1440p; use `--target 1440p` if you need that.
- **Film grain**, added after enhancement.
- **Preview range** (`start` / `duration`): judge 3 seconds before you render a full shot.
- **Comparison tools**: a side-by-side moving A/B video, a 100% crop sheet (plain resize | enhanced | candidate B) and a flicker score.
- **Job report**: `<output>.mp4.json` records the model, weights checksum, backend, device, GPU memory, timings, frame counts, audio handling and warnings.

Kept from v0.1: grading presets (including the film's looks), Whisper subtitles, EDL render, QC images, continuity checks, NLE XML export, batch with resume.

## Quick start (Colab, free T4)

Open `colab/Agnipankh_Upscaler.ipynb` and run it from top to bottom. The preview cell renders the same 3 seconds in `natural`, `fast` and `detail` and shows 100% crops. Pick a mode from that, then run the batch cell.

## Command line

```bash
pip install -r requirements.txt

# one clip, 3-second preview at 1080p
python -m upscaler.engine clip.mp4 -o prev.mp4 --mode natural --target 1080p --start 1 --duration 3

# full clip, 4K, more natural look, light grain
python -m upscaler.engine clip.mp4 -o out_4k.mp4 --mode detail --target 4k --recover-detail 0.3 --grain 0.1

# whole folder, resumable
python -m batch.upscale_folder --input ./clips --output ./enhanced --mode natural --target 1080p

# web UI
python app.py
```

## How it works

```
source ─ffmpeg pipe→ RGB frames ─model (batched fp16, auto-tiling on OOM)→
  exact resize → recover-detail blend → temporal stabilizer → pad/crop
  ─ffmpeg pipe→ H.264/H.265 + original audio (stream copy) + grain
```

- The torch path never writes PNG files, so there is no stale-frame folder and less disk I/O.
- The networks are defined in `upscaler/archs.py`. Weights load with strict key checking, so a wrong weights/network pair now fails loudly. **BasicSR and the `realesrgan` pip package are no longer needed**, which removes the Colab Python 3.13 and torchvision workarounds.
- Frame counts are checked at the end, and the output is only renamed into place once they match.
- Colour: YUV↔RGB conversion uses the source's matrix (untagged HD is treated as BT.709), and outputs are tagged BT.709.
- RIFE (`--rife`) is optional. Keep 24fps unless you need slow motion. The report says whether real RIFE ran or the ffmpeg fallback did.

## Honest limits

- Real-ESRGAN modes sharpen and rebuild texture. They cannot recover detail that was never in the source. 4K output from a 704p source is not native 4K.
- Generative (SeedVR2) detail is invented. Faces, scars and jewellery can change. Check every generative shot by eye. It has not yet been benchmarked on a free T4; expect to need an L4 or A100 runtime.
- The continuity check catches colour and framing drift. It does not check identity.
- We do not train our own model. Fine-tuning would need licensed high-resolution targets and a held-out test set. It's a later project, if the pretrained models fall short.

## Tests

```bash
python -m pytest tests/ -v                       # makes its own test clips
AGNIPANKH_SKIP_MODEL_TESTS=1 python -m pytest tests/   # no weight downloads
```

## Credits

Real-ESRGAN (BSD-3) weights and network designs · BasicSR (Apache-2.0) layer layout · SeedVR2 and the numz runner (Apache-2.0, optional) · Video2X, video-use, ViMax, ButterCut (ideas). Full texts are in `THIRD-PARTY-LICENSES.md`. Our code is MIT.
