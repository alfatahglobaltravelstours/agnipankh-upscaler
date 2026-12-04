"""Real-ESRGAN runner.

Downloads the official weights from the Real-ESRGAN GitHub releases
(BSD-3-Clause, see THIRD-PARTY-LICENSES.md) and upscales a folder of
frames, then remuxes with the original audio.

Two backends, in order of preference:
  1. `realesrgan-ncnn-vulkan` binary on PATH (no torch needed, works on
     Colab T4 / Kaggle GPUs via Vulkan).
  2. Torch path via the `realesrgan` PyPI package
     (inference_realesrgan.py-style, frame by frame).

A `passthrough` mode (plain ffmpeg lanczos) exists only so the frame
pipeline can be smoke-tested on machines without a GPU. It is not AI
upscaling and must never be presented as such.

Original code for this project.
"""

from __future__ import annotations

import shutil
import subprocess
import urllib.request
from pathlib import Path

from .frames import extract_frames, frames_to_video, run_ffmpeg, upscale_passthrough
from .probe import probe_video

# Official Real-ESRGAN release weights (v0.2.1 / v0.3.0-era files).
WEIGHTS_BASE = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1"
MODELS = {
    # name -> (weights file, native scale, notes)
    "realesrgan-x2plus": ("RealESRGAN_x2plus.pth", 2,
                          "General 2x, best for 720p -> 1440p/1080p targets"),
    "realesrgan-x4plus": ("RealESRGAN_x4plus.pth", 4,
                          "General 4x, best for photos / 1080p -> 4K"),
    "realesr-animevideov3": ("RealESRGAN_x4plus_anime_6B.pth", 4,
                             "Anime / animation frames"),
}

# ncnn-vulkan model names shipped in the portable binary's models/ folder.
NCNN_MODELS = {
    "realesrgan-x2plus": "realesrgan-x2plus",
    "realesrgan-x4plus": "realesrgan-x4plus",
    "realesr-animevideov3": "realesr-animevideov3",
}


def weights_dir(base: str | Path | None = None) -> Path:
    root = Path(base) if base else Path.home() / ".cache" / "agnipankh-upscaler"
    root.mkdir(parents=True, exist_ok=True)
    return root


def download_weights(model: str, dest_dir: str | Path | None = None) -> Path:
    """Download the .pth weights for a model (64 MB for x2plus)."""
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choose from {sorted(MODELS)}")
    filename, _scale, _notes = MODELS[model]
    out = weights_dir(dest_dir) / filename
    if out.exists() and out.stat().st_size > 1_000_000:
        return out
    url = f"{WEIGHTS_BASE}/{filename}"
    print(f"downloading {filename} ...")
    urllib.request.urlretrieve(url, out)
    return out


def _ncnn_binary() -> str | None:
    return shutil.which("realesrgan-ncnn-vulkan")


def upscale_frames_ncnn(frames_in: str | Path, frames_out: str | Path,
                        model: str, scale: int) -> list[Path]:
    """Upscale a folder of PNGs with the ncnn-vulkan binary."""
    binary = _ncnn_binary()
    if binary is None:
        raise RuntimeError("realesrgan-ncnn-vulkan not found on PATH")
    frames_in, frames_out = Path(frames_in), Path(frames_out)
    frames_out.mkdir(parents=True, exist_ok=True)
    ncnn_model = NCNN_MODELS[model]
    cmd = [
        binary,
        "-i", str(frames_in),
        "-o", str(frames_out),
        "-n", ncnn_model,
        "-s", str(scale),
        "-f", "png",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"realesrgan-ncnn-vulkan failed:\n{proc.stderr[-2000:]}")
    frames = sorted(frames_out.glob("*.png"))
    if not frames:
        raise RuntimeError("ncnn produced no frames")
    return frames


def upscale_frames_torch(frames_in: str | Path, frames_out: str | Path,
                         model: str, scale: int,
                         weights: str | Path | None = None,
                         tile: int = 0) -> list[Path]:
    """Upscale a folder of PNGs with the torch Real-ESRGAN package.

    Runs the package's inference script once per frame is wasteful, so we
    drive the RRDBNet model directly in-process, mirroring the official
    inference_realesrgan.py flow (load model, tile, upscale, save).
    """
    try:
        import torch
        from realesrgan import RealESRGANer
        from basicsr.archs.rrdbnet_arch import RRDBNet
    except ImportError as exc:
        raise RuntimeError(
            "torch backend needs: pip install realesrgan basicsr facexlib gfpgan"
        ) from exc

    weights_path = Path(weights) if weights else download_weights(model)
    filename, native_scale, _ = MODELS[model]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    arch = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                   num_block=23, num_grow_ch=32, scale=native_scale)
    upsampler = RealESRGANer(
        scale=native_scale,
        model_path=str(weights_path),
        model=arch,
        tile=tile,
        tile_pad=10,
        pre_pad=0,
        half=(device == "cuda"),
        device=device,
    )
    frames_in, frames_out = Path(frames_in), Path(frames_out)
    frames_out.mkdir(parents=True, exist_ok=True)

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("torch backend needs opencv-python-headless") from exc

    done: list[Path] = []
    for src in sorted(frames_in.glob("*.png")):
        img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        out_img, _ = upsampler.enhance(img, outscale=scale)
        dst = frames_out / src.name
        cv2.imwrite(str(dst), out_img)
        done.append(dst)
    if not done:
        raise RuntimeError("torch backend produced no frames")
    return done


def upscale_video(video: str | Path, out_path: str | Path,
                  model: str = "realesrgan-x2plus", scale: int = 2,
                  backend: str = "auto", work_dir: str | Path | None = None,
                  crf: int = 18) -> Path:
    """Upscale one video file end to end (frames -> AI -> remux + audio).

    backend: "ncnn" | "torch" | "passthrough" (lanczos smoke-test only)
             | "auto" (ncnn if present, else torch).
    """
    video = Path(video)
    out_path = Path(out_path)
    info = probe_video(video)
    work = Path(work_dir) if work_dir else out_path.parent / f".upscale-{video.stem}"
    frames_in = work / "frames_in"
    frames_up = work / "frames_up"

    print(f"upscaling {video.name} ({info.width}x{info.height} -> "
          f"{info.width * scale}x{info.height * scale}, {model})")
    extract_frames(video, frames_in)

    if backend == "passthrough":
        upscale_passthrough(frames_in, frames_up, scale=scale)
    elif backend == "ncnn":
        upscale_frames_ncnn(frames_in, frames_up, model, scale)
    elif backend == "torch":
        upscale_frames_torch(frames_in, frames_up, model, scale)
    elif backend == "auto":
        if _ncnn_binary():
            upscale_frames_ncnn(frames_in, frames_up, model, scale)
        else:
            upscale_frames_torch(frames_in, frames_up, model, scale)
    else:
        raise ValueError(f"unknown backend {backend!r}")

    frames_to_video(frames_up, info.fps, out_path,
                    audio_from=video if info.has_audio else None, crf=crf)
    return out_path


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Upscale one video with Real-ESRGAN")
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--model", default="realesrgan-x2plus", choices=sorted(MODELS))
    ap.add_argument("--scale", type=int, default=2, choices=[2, 4])
    ap.add_argument("--backend", default="auto",
                    choices=["auto", "ncnn", "torch", "passthrough"])
    ap.add_argument("--crf", type=int, default=18)
    args = ap.parse_args()
    upscale_video(args.input, args.output, model=args.model, scale=args.scale,
                  backend=args.backend, crf=args.crf)
    print(f"done: {args.output}")


if __name__ == "__main__":
    main()
