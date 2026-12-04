"""QC image: filmstrip + waveform composite PNG for a video time range.

The visual drill-down for decision points — ambiguous pauses, cut-point
sanity checks, checking a rendered output at a cut boundary. On-demand
only, not a scan loop over every utterance.

Original code for this project. The filmstrip + waveform + word-label
layout and the silence-shading idea are documented patterns from the
video-use project (MIT) — reimplemented here in our own code.
See THIRD-PARTY-LICENSES.md.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG = (18, 18, 22)
FG = (235, 235, 235)
DIM = (110, 110, 120)
SILENCE_FILL = (50, 80, 120, 120)
WAVE = (140, 180, 255)

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
]


def _load_font(size: int) -> ImageFont.ImageFont:
    for fp in FONT_CANDIDATES:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                continue
    return ImageFont.load_default()


def extract_frames(video: Path, start: float, end: float, n: int,
                   dest_dir: Path) -> list[Path]:
    """Extract n evenly spaced frames across [start, end]."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    n = max(1, n)
    times = [(start + end) / 2.0] if n == 1 else [
        start + i * (end - start) / (n - 1) for i in range(n)]
    paths: list[Path] = []
    for i, t in enumerate(times):
        out = dest_dir / f"f_{i:03d}.jpg"
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-nostats", "-loglevel", "error",
             "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
             "-q:v", "4", "-vf", "scale=320:-2", str(out)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        paths.append(out)
    return paths


def compute_envelope(video: Path, start: float, end: float,
                     samples: int = 2000) -> np.ndarray:
    """RMS audio envelope from a mono 16kHz PCM dump (ffmpeg, no librosa)."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
        wav = Path(handle.name)
    try:
        proc = subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-nostats", "-loglevel", "error",
             "-ss", f"{start:.3f}", "-i", str(video),
             "-t", f"{(end - start):.3f}",
             "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if proc.returncode != 0 or not wav.exists() or wav.stat().st_size == 0:
            return np.zeros(samples)
        with wave.open(str(wav), "rb") as w:
            frames = w.readframes(w.getnframes())
        pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if pcm.size == 0:
            return np.zeros(samples)
        window = max(1, pcm.size // samples)
        usable = (pcm.size // window) * window
        env = np.sqrt(np.mean(
            pcm[:usable].reshape(-1, window) ** 2, axis=1))
        if env.size < samples:
            env = np.pad(env, (0, samples - env.size))
        elif env.size > samples:
            env = env[:samples]
        if env.max() > 0:
            env = env / env.max()
        return env
    finally:
        wav.unlink(missing_ok=True)


def words_in_range(transcript_path: Path | None, start: float,
                   end: float) -> list[dict]:
    if transcript_path is None or not transcript_path.exists():
        return []
    data = json.loads(transcript_path.read_text())
    out: list[dict] = []
    for w in data.get("words", []):
        ws, we = w.get("start"), w.get("end")
        if ws is None or we is None:
            continue
        if we <= start or ws >= end:
            continue
        out.append(w)
    return out


def find_silences(words: list[dict], start: float, end: float,
                  threshold: float = 0.4) -> list[tuple[float, float]]:
    """Gaps >= threshold between kept tokens inside [start, end]."""
    gaps: list[tuple[float, float]] = []
    prev_end = start
    for w in words:
        if w.get("type") == "spacing":
            continue
        ws = max(start, w.get("start", start))
        if ws - prev_end >= threshold:
            gaps.append((prev_end, ws))
        prev_end = max(prev_end, w.get("end", ws))
    if end - prev_end >= threshold:
        gaps.append((prev_end, end))
    return gaps


def mean_luma(video: Path, t: float) -> float:
    """Mean luma (0..1) of a single frame — used to spot black frames."""
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
        png = Path(handle.name)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-nostats", "-loglevel", "error",
             "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
             "-vf", "scale=64:-2", str(png)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        img = Image.open(png).convert("L")
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return float(arr.mean())
    finally:
        png.unlink(missing_ok=True)


def render_qc_image(video: str | Path, start: float, end: float,
                    out_path: str | Path, n_frames: int = 10,
                    transcript: str | Path | None = None) -> Path:
    """Render the filmstrip + waveform QC PNG for [start, end]."""
    video, out_path = Path(video), Path(out_path)
    transcript_path = Path(transcript) if transcript else None
    with tempfile.TemporaryDirectory() as tmp:
        frame_paths = extract_frames(video, start, end, n_frames, Path(tmp))

        canvas_w, frame_h = 1920, 180
        strip_y, wave_y, wave_h = 50, 250, 220
        label_y = wave_y + wave_h + 10
        canvas_h = label_y + 60

        thumbs: list[Image.Image] = []
        for fp in frame_paths:
            img = Image.open(fp).convert("RGB")
            new_w = int(frame_h * img.width / img.height)
            thumbs.append(img.resize((new_w, frame_h), Image.LANCZOS))
        total_w = sum(i.width for i in thumbs) + (len(thumbs) - 1) * 4
        canvas_w = max(canvas_w, max(1400, total_w) + 100)

        canvas = Image.new("RGB", (canvas_w, canvas_h), BG)
        draw = ImageDraw.Draw(canvas, "RGBA")
        header_font, label_font, small_font = (
            _load_font(22), _load_font(14), _load_font(12))

        draw.text((50, 12),
                  f"{video.name}   {start:.2f}s -> {end:.2f}s   "
                  f"({end - start:.2f}s, {n_frames} frames)",
                  fill=FG, font=header_font)

        x = 50
        strip_w = canvas_w - 100
        if total_w <= strip_w:
            for img in thumbs:
                canvas.paste(img, (x, strip_y))
                x += img.width + 4
            drawn_w = x - 50
        else:
            scale = strip_w / total_w
            new_h = int(frame_h * scale)
            for img in thumbs:
                new_w = int(img.width * scale)
                canvas.paste(img.resize((new_w, new_h), Image.LANCZOS),
                             (x, strip_y + (frame_h - new_h) // 2))
                x += new_w + max(2, int(4 * scale))
            drawn_w = x - 50

        x0, x1 = 50, 50 + drawn_w
        span = x1 - x0

        def time_to_x(t: float) -> int:
            return int(x0 + (t - start) / max(1e-6, end - start) * span)

        draw.rectangle((x0, wave_y, x1, wave_y + wave_h), fill=(28, 28, 34))
        words = words_in_range(transcript_path, start, end)
        silences = find_silences(words, start, end) if words else []
        for a, b in silences:
            draw.rectangle((time_to_x(a), wave_y, time_to_x(b),
                            wave_y + wave_h), fill=SILENCE_FILL)

        env = compute_envelope(video, start, end, samples=max(span, 200))
        mid_y = wave_y + wave_h // 2
        max_amp = wave_h // 2 - 8
        top, bot = [], []
        for i, v in enumerate(env):
            xi = x0 + int(i * span / max(1, len(env) - 1))
            a = int(v * max_amp)
            top.append((xi, mid_y - a))
            bot.append((xi, mid_y + a))
        if top:
            draw.line(top, fill=WAVE, width=1, joint="curve")
            draw.line(bot, fill=WAVE, width=1, joint="curve")
            draw.polygon(top + list(reversed(bot)), fill=(*WAVE, 60))

        last_x = -9999
        for w in words:
            if w.get("type") != "word":
                continue
            ws, we = w.get("start"), w.get("end")
            text = (w.get("text") or "").strip()
            if not text or ws is None or we is None or (we - ws) < 0.05:
                continue
            cx = (time_to_x(ws) + time_to_x(we)) // 2
            if cx - last_x < 28:
                continue
            draw.line((cx, wave_y - 4, cx, wave_y), fill=DIM, width=1)
            draw.text((cx + 2, wave_y - 18), text, fill=FG, font=small_font)
            last_x = cx

        ruler_y = wave_y + wave_h + 2
        for i in range(7):
            frac = i / 6
            t = start + frac * (end - start)
            xi = x0 + int(frac * span)
            draw.line((xi, ruler_y, xi, ruler_y + 6), fill=DIM, width=1)
            draw.text((xi - 20, ruler_y + 8), f"{t:.2f}s", fill=DIM,
                      font=label_font)
        if silences:
            draw.text((x0, label_y + 30),
                      f"shaded bands = silences >= 400ms ({len(silences)} gap(s))",
                      fill=DIM, font=label_font)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_path, "PNG", optimize=True)
        print(f"saved: {out_path} ({out_path.stat().st_size // 1024} KB)")
        return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="QC filmstrip + waveform image")
    ap.add_argument("video", type=Path)
    ap.add_argument("start", type=float)
    ap.add_argument("end", type=float)
    ap.add_argument("-o", "--output", type=Path, default=None)
    ap.add_argument("--n-frames", type=int, default=10)
    ap.add_argument("--transcript", type=Path, default=None)
    args = ap.parse_args()
    if args.end <= args.start:
        sys.exit("end must be > start")
    out = args.output or (args.video.parent / "edit" / "verify" /
                          f"{args.video.stem}_{args.start:.2f}-{args.end:.2f}.png")
    render_qc_image(args.video, args.start, args.end, out,
                    n_frames=args.n_frames, transcript=args.transcript)


if __name__ == "__main__":
    main()
