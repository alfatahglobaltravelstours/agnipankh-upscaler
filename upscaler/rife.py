"""Frame-rate interpolation (optional, after upscaling).

Backends, in order of preference:
  1. `rife-ncnn-vulkan` binary on PATH (RIFE model, fast on GPU).
  2. ffmpeg `minterpolate` (pure CPU fallback — slower, softer, but
     always available).

Original code for this project. The RIFE-via-ncnn approach is the same
one the Video2X project (AGPL) documents; our wrapper code here is our own.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from .frames import run_ffmpeg


def _rife_binary() -> str | None:
    return shutil.which("rife-ncnn-vulkan")


def interpolate_ncnn(video: str | Path, out_path: str | Path,
                     factor: int = 2) -> Path:
    """Interpolate with the rife-ncnn-vulkan binary (GPU)."""
    binary = _rife_binary()
    if binary is None:
        raise RuntimeError("rife-ncnn-vulkan not found on PATH")
    video, out_path = Path(video), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.parent / f".rife-{video.stem}"
    tmp.mkdir(parents=True, exist_ok=True)
    # rife-ncnn-vulkan works on a frame folder: extract, interpolate, remux.
    run_ffmpeg(["ffmpeg", "-y", "-hide_banner", "-nostats", "-loglevel", "error",
                "-i", str(video), str(tmp / "in_%06d.png")])
    proc = subprocess.run(
        [binary, "-i", str(tmp), "-o", str(tmp / "out"), "-m", "rife-v4.6",
         "-g", "1", "-f", "png"],
        capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"rife-ncnn-vulkan failed:\n{proc.stderr[-2000:]}")
    # rife-ncnn-vulkan emits 2x frames for factor 2; encode at doubled rate.
    from .probe import probe_video
    info = probe_video(video)
    run_ffmpeg([
        "ffmpeg", "-y", "-hide_banner", "-nostats", "-loglevel", "error",
        "-framerate", f"{info.fps * factor}",
        "-i", str(tmp / "out" / "%06d.png"),
        "-i", str(video),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-c:a", "copy",
        "-shortest", "-movflags", "+faststart", str(out_path),
    ])
    return out_path


def interpolate_minterpolate(video: str | Path, out_path: str | Path,
                             factor: int = 2) -> Path:
    """Interpolate with ffmpeg minterpolate (CPU fallback)."""
    video, out_path = Path(video), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    from .probe import probe_video
    info = probe_video(video)
    target_fps = info.fps * factor
    run_ffmpeg([
        "ffmpeg", "-y", "-hide_banner", "-nostats",
        "-i", str(video),
        "-vf", f"minterpolate=fps={target_fps}:mi_mode=mci:mc_mode=aobmc:vsbmc=1",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-c:a", "copy",
        "-movflags", "+faststart", str(out_path),
    ])
    return out_path


def interpolate(video: str | Path, out_path: str | Path,
                factor: int = 2) -> Path:
    """Interpolate a video to factor x its frame rate (ncnn if present)."""
    if _rife_binary():
        return interpolate_ncnn(video, out_path, factor=factor)
    print("rife-ncnn-vulkan not found — falling back to ffmpeg minterpolate")
    return interpolate_minterpolate(video, out_path, factor=factor)
