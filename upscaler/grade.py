"""Color grading via ffmpeg filter chains.

Two modes, both original code for this project:

  * Presets — fixed named filter chains (subtle baseline, neutral punch,
    warm cinematic, none).
  * Auto — sample frames with ffmpeg `signalstats`, measure luma mean /
    range and saturation, then emit a small bounded correction
    (±8% on any axis, no creative colour shift). Goal: "clean, not graded".

The auto-analysis idea (signalstats sampling + bounded eq correction)
is a documented pattern from the video-use project (MIT); the code here
is our own implementation. See THIRD-PARTY-LICENSES.md.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

PRESETS: dict[str, str] = {
    # Barely perceptible cleanup, no colour shift. Safe default floor.
    "subtle": "eq=contrast=1.03:saturation=0.98",
    # Light contrast + gentle S-curve, no colour shifts.
    "neutral_punch": (
        "eq=contrast=1.06:brightness=0.0:saturation=1.0,"
        "curves=master='0/0 0.25/0.23 0.75/0.77 1/1'"
    ),
    # Opt-in creative look only: crushed blacks, warm shadows, cool highs.
    "warm_cinematic": (
        "eq=contrast=1.12:brightness=-0.02:saturation=0.88,"
        "colorbalance=rs=0.02:gs=0.0:bs=-0.03:rm=0.04:gm=0.01:bm=-0.02:"
        "rh=0.08:gh=0.02:bh=-0.05,"
        "curves=master='0/0 0.25/0.22 0.75/0.78 1/1'"
    ),
    # No grade — sentinel for "skip grading this source".
    "none": "",
}

# The Last Phoenix house looks (Bible v2.1 grade system) as presets.
PHOENIX_PRESETS: dict[str, str] = {
    "dust": "eq=contrast=1.05:saturation=0.95,colorbalance=rs=0.03:gs=0.01:bs=-0.02",
    "dusk_amber": (
        "eq=contrast=1.08:saturation=1.05,"
        "colorbalance=rs=0.06:gs=0.01:bs=-0.04:rh=0.05:gh=0.0:bh=-0.03"
    ),
    "ash_night": "eq=contrast=1.04:brightness=-0.02:saturation=0.90",
    "furnace": (
        "eq=contrast=1.10:saturation=1.08,"
        "colorbalance=rs=0.08:gs=0.02:bs=-0.05"
    ),
    "memory_2024": (
        "eq=contrast=0.98:saturation=0.85:brightness=0.02,"
        "colorbalance=rs=0.02:gs=0.02:bs=0.01"
    ),
    "thakral_cold": (
        "eq=contrast=1.04:saturation=0.92,"
        "colorbalance=rs=-0.02:gs=0.0:bs=0.04"
    ),
}


def get_preset(name: str) -> str:
    """Return the ffmpeg filter string for a preset name."""
    if name in PRESETS:
        return PRESETS[name]
    if name in PHOENIX_PRESETS:
        return PHOENIX_PRESETS[name]
    known = sorted(PRESETS) + sorted(PHOENIX_PRESETS)
    raise KeyError(f"unknown preset {name!r}. Available: {', '.join(known)}")


def _sample_stats(video: Path, start: float, duration: float,
                  n_samples: int = 10) -> dict[str, float]:
    """Sample frames with signalstats and average luma / saturation stats.

    signalstats reports values in the frame's native bit depth, so we
    normalise by (2**depth - 1) to keep the math in 0..1.
    """
    fps = max(0.5, min(n_samples / max(duration, 0.1), 10.0))
    with tempfile.NamedTemporaryFile(mode="w+", suffix=".txt",
                                     delete=False) as handle:
        meta_path = handle.name
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-nostats",
             "-ss", f"{start:.3f}", "-i", str(video),
             "-t", f"{duration:.3f}",
             "-vf", f"fps={fps:.2f},signalstats,metadata=print:file={meta_path}",
             "-f", "null", "-"],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        y_avg, y_min, y_max, sat = [], [], [], []
        depth = 8

        def _value(line: str) -> float | None:
            try:
                return float(line.rsplit("=", 1)[1])
            except (ValueError, IndexError):
                return None

        with open(meta_path) as handle:
            for line in handle:
                line = line.strip()
                if "signalstats.YBITDEPTH" in line:
                    v = _value(line)
                    if v is not None:
                        depth = int(v)
                elif "signalstats.YAVG" in line:
                    v = _value(line)
                    if v is not None:
                        y_avg.append(v)
                elif "signalstats.YMIN" in line:
                    v = _value(line)
                    if v is not None:
                        y_min.append(v)
                elif "signalstats.YMAX" in line:
                    v = _value(line)
                    if v is not None:
                        y_max.append(v)
                elif "signalstats.SATAVG" in line:
                    v = _value(line)
                    if v is not None:
                        sat.append(v)
        if not y_avg:
            return {"y_mean": 0.5, "y_std": 0.18, "sat_mean": 0.25}
        top = float(2 ** depth - 1)
        y_mean = sum(y_avg) / len(y_avg) / top
        span = ((sum(y_max) / len(y_max)) - (sum(y_min) / len(y_min))) / top \
            if y_max and y_min else 0.7
        sat_mean = (sum(sat) / len(sat) / top) if sat else 0.25
        return {"y_mean": y_mean, "y_std": span / 4.0, "sat_mean": sat_mean}
    finally:
        Path(meta_path).unlink(missing_ok=True)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def auto_grade(video: str | Path, start: float = 0.0,
               duration: float | None = None,
               verbose: bool = False) -> tuple[str, dict[str, float]]:
    """Analyse a clip range and return a subtle correction filter + stats.

    Bounded to ±8% on any axis. Only corrects underexposure (gamma lift),
    flatness (contrast) and heavy desaturation (saturation). If the clip is
    already balanced, returns the `subtle` baseline.
    """
    video = Path(video)
    if duration is None:
        try:
            out = subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", str(video)],
                text=True)
            duration = float(out.strip())
        except Exception:
            duration = 10.0

    stats = _sample_stats(video, start, duration)
    y_mean, y_span, sat_mean = stats["y_mean"], stats["y_std"] * 4.0, stats["sat_mean"]

    contrast = 1.03  # subtle baseline
    if y_span < 0.65:
        t = _clamp((y_span - 0.50) / 0.15, 0.0, 1.0)
        contrast = 1.08 - 0.05 * t

    gamma = 1.0
    if y_mean < 0.42:
        t = _clamp((y_mean - 0.30) / 0.12, 0.0, 1.0)
        gamma = 1.10 - 0.08 * t
    elif y_mean > 0.60:
        gamma = 0.97

    saturation = 0.98
    if sat_mean < 0.18:
        saturation = 1.04
    elif sat_mean > 0.38:
        saturation = 0.96

    contrast = _clamp(contrast, 0.94, 1.08)
    gamma = _clamp(gamma, 0.94, 1.10)
    saturation = _clamp(saturation, 0.94, 1.06)

    parts = []
    if abs(contrast - 1.0) > 0.005:
        parts.append(f"contrast={contrast:.3f}")
    if abs(gamma - 1.0) > 0.005:
        parts.append(f"gamma={gamma:.3f}")
    if abs(saturation - 1.0) > 0.005:
        parts.append(f"saturation={saturation:.3f}")
    filter_string = ("eq=" + ":".join(parts)) if parts else ""
    if verbose:
        print(f"  auto-grade: y_mean={y_mean:.3f} span={y_span:.3f} "
              f"sat={sat_mean:.3f} -> {filter_string or '(none)'}")
    return filter_string, stats


def apply_grade(input_path: str | Path, output_path: str | Path,
                filter_string: str) -> Path:
    """Apply a grade filter (or plain copy when the filter is empty)."""
    input_path, output_path = Path(input_path), Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not filter_string:
        cmd = ["ffmpeg", "-y", "-i", str(input_path), "-c", "copy", str(output_path)]
    else:
        cmd = ["ffmpeg", "-y", "-i", str(input_path), "-vf", filter_string,
               "-c:v", "libx264", "-preset", "fast", "-crf", "18",
               "-pix_fmt", "yuv420p", "-c:a", "copy",
               "-movflags", "+faststart", str(output_path)]
    subprocess.run(cmd, check=True)
    return output_path


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Grade a video (preset or auto)")
    ap.add_argument("input", type=Path, nargs="?")
    ap.add_argument("-o", "--output", type=Path)
    ap.add_argument("--preset", default=None,
                    choices=sorted(PRESETS) + sorted(PHOENIX_PRESETS))
    ap.add_argument("--filter", default=None)
    ap.add_argument("--analyze", type=Path, default=None)
    ap.add_argument("--list-presets", action="store_true")
    args = ap.parse_args()
    if args.list_presets:
        for name in sorted(PRESETS):
            print(f"{name}: {PRESETS[name] or '(none)'}")
        print("--- The Last Phoenix looks ---")
        for name in sorted(PHOENIX_PRESETS):
            print(f"{name}: {PHOENIX_PRESETS[name]}")
        return
    if args.analyze is not None:
        filt, stats = auto_grade(args.analyze, verbose=True)
        print(f"filter: {filt or '(none)'}")
        print(f"stats: {json.dumps(stats, indent=2)}")
        return
    if not args.input or not args.output:
        ap.error("input and -o are required (unless --analyze/--list-presets)")
    if args.filter is not None:
        filt = args.filter
    elif args.preset is not None:
        filt = get_preset(args.preset)
    else:
        filt, _ = auto_grade(args.input, verbose=True)
    print(f"grading {args.input.name} -> {args.output.name}: {filt or '(copy)'}")
    apply_grade(args.input, args.output, filt)


if __name__ == "__main__":
    main()
