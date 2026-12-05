"""Real-ESRGAN entry points (kept for backwards compatibility).

`upscale_video()` keeps its old signature but now runs the new streaming
engine (upscaler/engine.py): correct per-model networks, no stale frame
folders, audio stream-copied, frame counts checked, JSON report written.

`run_ncnn()` drives the optional realesrgan-ncnn-vulkan binary. Note the
portable ncnn release ships only these models: realesrgan-x4plus,
realesrgan-x4plus-anime and realesr-animevideov3 (no x2plus).

Original code for this project.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from .models import MODELS, download_weights, resolve  # noqa: F401  (re-export)

NCNN_MODELS = {
    # our name -> (ncnn model name, scale)
    "realesrgan-x4plus": ("realesrgan-x4plus", 4),
    "realesrgan-x4plus-anime": ("realesrgan-x4plus-anime", 4),
    "realesr-animevideov3": ("realesr-animevideov3", 4),
}


def _ncnn_binary() -> str | None:
    return shutil.which("realesrgan-ncnn-vulkan")


def run_ncnn(frames_in: Path, frames_out: Path, model: str) -> None:
    binary = _ncnn_binary()
    if binary is None:
        raise RuntimeError("realesrgan-ncnn-vulkan not found on PATH")
    name = resolve(model).name
    if name not in NCNN_MODELS:
        raise RuntimeError(f"{name} has no ncnn build; use backend 'torch' "
                           f"or one of {sorted(NCNN_MODELS)}")
    ncnn_name, scale = NCNN_MODELS[name]
    frames_out.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run([binary, "-i", str(frames_in), "-o", str(frames_out),
                           "-n", ncnn_name, "-s", str(scale), "-f", "png"],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"realesrgan-ncnn-vulkan failed:\n{proc.stderr[-2000:]}")


def upscale_video(video: str | Path, out_path: str | Path,
                  model: str = "realesrgan-x2plus", scale: int = 2,
                  backend: str = "auto", work_dir: str | Path | None = None,
                  crf: int = 16, **kwargs) -> Path:
    """Old API: plain Real-ESRGAN upscale, no stabilizer / detail blend.

    For the Topaz-style controls use upscaler.engine.enhance_video.
    """
    from .engine import EnhanceSettings, enhance_video
    s = EnhanceSettings(mode="natural", model=model, backend=backend, scale=scale,
                        recover_detail=kwargs.get("recover_detail", 0.0),
                        stabilize=kwargs.get("stabilize", 0.0), crf=crf)
    enhance_video(video, out_path, s)
    return Path(out_path)


def main() -> None:
    from .engine import main as engine_main
    engine_main()


if __name__ == "__main__":
    main()
