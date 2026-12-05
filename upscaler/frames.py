"""Frame extraction and remuxing with ffmpeg.

Pipeline (the official Real-ESRGAN video approach):
    video -> PNG frames -> upscaled frames -> video + original audio

Original code for this project.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from .probe import VideoInfo, probe_video


def run_ffmpeg(cmd: list[str]) -> None:
    """Run ffmpeg, raising with the tail of stderr on failure."""
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-15:])
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}):\n{tail}")


def extract_frames(video: str | Path, out_dir: str | Path,
                   start: float = 0.0, duration: float | None = None,
                   fps: float | None = None) -> list[Path]:
    """Extract frames as PNGs into out_dir. Returns the sorted frame paths."""
    video = Path(video)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Never mix frames from an earlier run into this one.
    stale = list(out_dir.glob("*.png"))
    for f in stale:
        f.unlink()
    cmd = ["ffmpeg", "-y", "-hide_banner", "-nostats"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(video)]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    if fps is not None:
        cmd += ["-vf", f"fps={fps}"]
    cmd += [str(out_dir / "%06d.png")]
    run_ffmpeg(cmd)
    frames = sorted(out_dir.glob("*.png"))
    if not frames:
        raise RuntimeError(f"no frames extracted from {video}")
    return frames


def frames_to_video(frames_dir: str | Path, fps: float, out_path: str | Path,
                    audio_from: str | Path | None = None,
                    crf: int = 18, preset: str = "medium") -> Path:
    """Encode a PNG sequence to mp4, copying the original audio if given."""
    frames_dir = Path(frames_dir)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-nostats",
        "-framerate", f"{fps}",
        "-i", str(frames_dir / "%06d.png"),
    ]
    if audio_from is not None:
        cmd += ["-i", str(audio_from)]
    cmd += [
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
        "-pix_fmt", "yuv420p",
    ]
    if audio_from is not None:
        codec = probe_video(audio_from).audio_codec
        cmd += ["-map", "0:v:0", "-map", "1:a:0?"]
        if codec in {"aac", "mp3", "ac3", "eac3", "alac", "opus", "flac"}:
            cmd += ["-c:a", "copy"]          # bit-exact original audio
        else:
            cmd += ["-c:a", "aac", "-b:a", "256k"]
        cmd += ["-shortest"]
    cmd += ["-movflags", "+faststart", str(out_path)]
    run_ffmpeg(cmd)
    return out_path


def upscale_passthrough(frames_dir: str | Path, out_dir: str | Path,
                        scale: int = 2) -> list[Path]:
    """Non-AI fallback used for pipeline smoke tests: lanczos scale via ffmpeg.

    This is NOT Real-ESRGAN — it only verifies the frame pipeline mechanics
    (extract -> transform -> remux) on machines without a GPU.
    """
    frames_dir = Path(frames_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = sorted(frames_dir.glob("*.png"))
    for f in out_dir.glob("*.png"):
        f.unlink()
    for src in frames:
        dst = out_dir / src.name
        run_ffmpeg([
            "ffmpeg", "-y", "-hide_banner", "-nostats", "-loglevel", "error",
            "-i", str(src),
            "-vf", f"scale=iw*{scale}:ih*{scale}:flags=lanczos",
            str(dst),
        ])
    return sorted(out_dir.glob("*.png"))


def clip_info(video: str | Path) -> VideoInfo:
    return probe_video(video)
