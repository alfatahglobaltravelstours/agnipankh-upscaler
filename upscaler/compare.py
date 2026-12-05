"""Review tools: compare the original with the enhanced clip, honestly.

* side_by_side()  - moving A/B video (original resized | enhanced), both
                    at the same size, so you judge motion and flicker,
                    not a still.
* crop_compare()  - same crop, same scale, three panels: plain bicubic
                    resize | enhanced | (optional) second candidate.
                    This is how to judge "real detail" vs "invented detail".
* flicker_score() - mean frame-to-frame change. Compare two versions of the
                    SAME clip: lower = steadier. Not meaningful across clips.

Original code for this project.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .probe import probe_video


def side_by_side(original: str | Path, enhanced: str | Path, out: str | Path,
                 start: float = 0.0, duration: float | None = None,
                 height: int = 1080) -> Path:
    out = Path(out)
    info = probe_video(enhanced)
    h = min(height, info.height)
    h -= h % 2
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for src in (original, enhanced):
        if start:
            cmd += ["-ss", f"{start:.3f}"]
        if duration:
            cmd += ["-t", f"{duration:.3f}"]
        cmd += ["-i", str(src)]
    cmd += ["-filter_complex",
            f"[0:v]scale=-2:{h}:flags=bicubic,setsar=1[a];"
            f"[1:v]scale=-2:{h}:flags=lanczos,setsar=1[b];[a][b]hstack=inputs=2[v]",
            "-map", "[v]", "-map", "1:a:0?", "-c:a", "copy", "-c:v", "libx264",
            "-crf", "16", "-pix_fmt", "yuv420p", "-shortest", str(out)]
    subprocess.run(cmd, check=True)
    return out


def _frame_at(video: str | Path, t: float, size: tuple[int, int] | None = None,
              flags: str = "bicubic") -> Image.Image:
    vf = f"scale={size[0]}:{size[1]}:flags={flags}" if size else "null"
    raw = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", str(video),
         "-frames:v", "1", "-vf", vf + ",format=rgb24", "-f", "image2pipe",
         "-vcodec", "png", "-"], capture_output=True, check=True).stdout
    from io import BytesIO
    return Image.open(BytesIO(raw)).convert("RGB")


def crop_compare(original: str | Path, enhanced: str | Path, out_png: str | Path,
                 t: float = 1.0, crop: int = 400, center: tuple[float, float] = (0.5, 0.45),
                 other: str | Path | None = None, labels: tuple[str, ...] | None = None,
                 geometry: dict | None = None) -> Path:
    """Same region, same pixels-per-inch, side by side, 100% (no zoom blur).

    geometry: the engine report's "geometry" dict, so a padded/cropped
    output is compared against an identically placed original.
    """
    enh = _frame_at(enhanced, t)
    w, h = enh.size
    if geometry and (geometry.get("pad") or geometry.get("crop")):
        rw, rh = geometry["resize"]
        base = _frame_at(original, t, (rw, rh), "bicubic")
        canvas = Image.new("RGB", (w, h))
        if geometry.get("pad"):
            canvas.paste(base, tuple(geometry["pad"]))
        else:
            cx, cy = geometry["crop"]
            canvas = base.crop((cx, cy, cx + w, cy + h))
        orig = canvas
    else:
        orig = _frame_at(original, t, (w, h), "bicubic")
    panels = [orig, enh]
    if other:
        panels.append(_frame_at(other, t, (w, h), "lanczos"))
    labels = labels or ("plain resize", "enhanced", "candidate B")[:len(panels)]
    cx, cy = int(center[0] * w), int(center[1] * h)
    box = (max(0, cx - crop // 2), max(0, cy - crop // 2))
    box = (min(box[0], w - crop), min(box[1], h - crop), 0, 0)
    box = (box[0], box[1], box[0] + crop, box[1] + crop)
    gap = 8
    sheet = Image.new("RGB", (len(panels) * crop + gap * (len(panels) - 1), crop + 28),
                      (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    for i, (p, lab) in enumerate(zip(panels, labels)):
        x = i * (crop + gap)
        sheet.paste(p.crop(box), (x, 28))
        draw.text((x + 6, 8), lab, fill=(235, 235, 235))
    out_png = Path(out_png)
    sheet.save(out_png)
    return out_png


def flicker_score(video: str | Path, start: float = 0.0, duration: float = 2.0,
                  width: int = 640) -> float:
    info = probe_video(video)
    h = int(round(info.height * width / info.width / 2) * 2)
    raw = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
         "-i", str(video), "-vf", f"scale={width}:{h}:flags=area,format=gray",
         "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, h, width).astype(np.float32)
    if len(frames) < 2:
        return 0.0
    return float(np.abs(np.diff(frames, axis=0)).mean())
