"""Frame-rate interpolation (optional, after upscaling).

Fixes over the old version:
  * frames are written as %08d.png and RIFE is told the same pattern
    (the old call passed `-f png`, which RIFE reads as a filename pattern,
    so every output frame got the same name);
  * no hard-coded `-g 1` — RIFE picks the default GPU (works on 1-GPU Colab);
  * the model folder is checked before running;
  * a fresh temp folder per job, removed afterwards;
  * the engine actually used is returned, so the UI never says "RIFE"
    when ffmpeg minterpolate did the work.

Default advice for this film: keep 24fps. Use interpolation only for a
specific slow-motion or motion-smoothing need.

Original code for this project.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from .frames import run_ffmpeg
from .probe import probe_video


def _rife_binary() -> str | None:
    return shutil.which("rife-ncnn-vulkan")


def _rife_model_dir(binary: str, model: str) -> Path | None:
    cands = [Path(os.environ.get("RIFE_MODEL_DIR", "")) / model,
             Path(binary).resolve().parent / model, Path.cwd() / model]
    return next((p for p in cands if p.is_dir()), None)


def _audio_args(video: Path, info) -> list[str]:
    if not info.has_audio:
        return []
    codec = ["-c:a", "copy"] if info.audio_codec in {"aac", "mp3", "ac3", "eac3",
                                                     "alac", "opus", "flac"} \
        else ["-c:a", "aac", "-b:a", "256k"]
    return ["-map", "1:a:0?", *codec]


def interpolate_ncnn(video: str | Path, out_path: str | Path, factor: int = 2,
                     model: str = "rife-v4.6") -> Path:
    binary = _rife_binary()
    if binary is None:
        raise RuntimeError("rife-ncnn-vulkan not found on PATH")
    model_dir = _rife_model_dir(binary, model)
    if model_dir is None:
        raise RuntimeError(f"RIFE model folder {model!r} not found next to the "
                           "binary (or set RIFE_MODEL_DIR)")
    video, out_path = Path(video), Path(out_path)
    info = probe_video(video)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rife-") as tmp:
        tmp = Path(tmp)
        (tmp / "in").mkdir()
        (tmp / "out").mkdir()
        run_ffmpeg(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(video), "-map", "0:v:0", str(tmp / "in" / "%08d.png")])
        n_in = len(list((tmp / "in").glob("*.png")))
        proc = subprocess.run(
            [binary, "-i", str(tmp / "in"), "-o", str(tmp / "out"),
             "-m", str(model_dir), "-n", str(n_in * factor), "-f", "%08d.png"],
            capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"rife-ncnn-vulkan failed:\n{proc.stderr[-2000:]}")
        n_out = len(list((tmp / "out").glob("*.png")))
        if n_out != n_in * factor:
            raise RuntimeError(f"RIFE wrote {n_out} frames, expected {n_in * factor}")
        run_ffmpeg([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-framerate", f"{info.fps * factor}", "-start_number", "1",
            "-i", str(tmp / "out" / "%08d.png"), "-i", str(video),
            "-map", "0:v:0", *_audio_args(video, info),
            "-c:v", "libx264", "-preset", "medium", "-crf", "16",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)])
    return out_path


def interpolate_minterpolate(video: str | Path, out_path: str | Path,
                             factor: int = 2) -> Path:
    """ffmpeg motion interpolation (CPU). Softer than RIFE; can warp edges."""
    video, out_path = Path(video), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    info = probe_video(video)
    run_ffmpeg([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(video), "-i", str(video),
        "-map", "0:v:0", *_audio_args(video, info),
        "-vf", f"minterpolate=fps={info.fps * factor}:mi_mode=mci:mc_mode=aobmc:vsbmc=1",
        "-c:v", "libx264", "-preset", "medium", "-crf", "16",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)])
    return out_path


def interpolate_with_engine(video: str | Path, out_path: str | Path,
                            factor: int = 2, allow_fallback: bool = True
                            ) -> tuple[Path, str]:
    """Interpolate and say which engine really ran: 'rife' or 'ffmpeg-minterpolate'."""
    if _rife_binary():
        return interpolate_ncnn(video, out_path, factor=factor), "rife"
    if not allow_fallback:
        raise RuntimeError("RIFE not installed and fallback disabled")
    print("RIFE not installed — using ffmpeg minterpolate (lower quality)")
    return interpolate_minterpolate(video, out_path, factor=factor), "ffmpeg-minterpolate"


def interpolate(video: str | Path, out_path: str | Path, factor: int = 2) -> Path:
    return interpolate_with_engine(video, out_path, factor)[0]
