"""Generative mode: SeedVR2 adapter (experimental).

SeedVR2 (ByteDance-Seed, Apache-2.0) is a one-step diffusion video
restoration model: it can synthesise plausible fine detail (skin pores,
fabric weave, hair) that Real-ESRGAN cannot. It is the closest open
equivalent to Topaz Starlight. It is also much heavier, and generated
detail is *plausible*, not *recovered*: faces, scars and jewellery can
change. Review every generative shot by eye before it goes in the cut.

We do not vendor SeedVR2. We drive the standalone CLI of the
ComfyUI-SeedVR2_VideoUpscaler project (numz, Apache-2.0):

    git clone https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler /content/seedvr2
    pip install -r <its requirements, minus torch>
    export AGNIPANKH_SEEDVR2_CLI=/content/seedvr2/inference_cli.py

Flow: our job's PNG frames -> near-lossless mp4 -> SeedVR2 CLI -> PNG
frames -> back into our engine (exact resize, stabilizer off, grain,
audio, frame-count check, report).

Status: NOT benchmarked on a free Colab T4 yet. The CLI's own guidance
for 12-16 GB GPUs is FP8/GGUF models + BlockSwap + VAE tiling, which is
what the defaults below do. Expect it to be far slower than Real-ESRGAN;
use it on short previews and selected shots, not all 46 clips.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

DEFAULTS = {
    "dit_model": "seedvr2_ema_3b-Q8_0.gguf",   # 3B, 8-bit GGUF: fits 16 GB best
    "batch_size": 5,                 # must be 4n+1
    "blocks_to_swap": 16,            # offload DiT blocks to CPU RAM
    "color_correction": "lab",
    "vae_tiled": True,
    "seed": 42,
    "extra_args": "",
}


def cli_path() -> Path:
    p = os.environ.get("AGNIPANKH_SEEDVR2_CLI", "/content/seedvr2/inference_cli.py")
    return Path(p)


def available() -> bool:
    return cli_path().exists()


def run_seedvr2(frames_in: Path, frames_out: Path, fps: str, short_side: int,
                opts: dict | None = None) -> dict:
    cli = cli_path()
    if not cli.exists():
        raise RuntimeError(
            "SeedVR2 is not installed. Run the 'Generative mode (optional)' cell "
            "in the Colab notebook, or set AGNIPANKH_SEEDVR2_CLI to inference_cli.py.")
    o = {**DEFAULTS, **(opts or {})}
    bs = int(o["batch_size"])
    if (bs - 1) % 4:
        raise ValueError("SeedVR2 batch_size must be 4n+1 (1, 5, 9, 13 ...)")

    # SeedVR2 reads videos; give it a near-lossless intermediate of our frames.
    staged = frames_in.parent / "seedvr2_input.mp4"
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-framerate", fps, "-i", str(frames_in / "%08d.png"),
                    "-c:v", "libx264", "-crf", "8", "-preset", "medium",
                    "-pix_fmt", "yuv420p", str(staged)], check=True)
    frames_out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(cli), str(staged),
           "--output", str(frames_out), "--output_format", "png",
           "--dit_model", str(o["dit_model"]),
           "--resolution", str(int(short_side)),
           "--batch_size", str(bs),
           "--seed", str(o["seed"]),
           "--color_correction", str(o["color_correction"])]
    if int(o["blocks_to_swap"]) > 0:
        cmd += ["--dit_offload_device", "cpu",
                "--blocks_to_swap", str(int(o["blocks_to_swap"]))]
    if o["vae_tiled"]:
        cmd += ["--vae_encode_tiled", "--vae_decode_tiled"]
    if o["extra_args"]:
        cmd += shlex.split(o["extra_args"])
    print("SeedVR2:", " ".join(shlex.quote(c) for c in cmd))
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(cli.parent), capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stdout[-1500:] + "\n" + proc.stderr[-2500:]).strip()
        raise RuntimeError(f"SeedVR2 failed ({proc.returncode}):\n{tail}")
    return {"model": f"SeedVR2 {o['dit_model']}", "engine": "SeedVR2 CLI (numz)",
            "seedvr2_args": " ".join(cmd[2:]),
            "seedvr2_seconds": round(time.time() - t0, 1)}
