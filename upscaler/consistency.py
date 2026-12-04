"""Reference-frame consistency checks (ViMax-inspired, no LLM).

ViMax keeps characters / scenes consistent by selecting reference images
from prior frames (character, environment and style consistency) and by
anchoring each new shot to its first frame. We adopt that *pattern* for
upscaling: before and after an upscale, compare frames against a
reference still (e.g. the locked character sheet) and against the
previous clip's last frame, and flag drift.

This module is pure image statistics (histogram correlation + mean
luma/saturation) — no LLM, no model downloads. It is our own code;
the consistency-check *idea* is credited to ViMax (MIT).
See THIRD-PARTY-LICENSES.md.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def frame_stats(image_path: str | Path) -> dict[str, float]:
    """Mean luma, saturation proxy and per-channel means of an image."""
    img = Image.open(image_path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    sat = (arr.max(axis=2) - arr.min(axis=2))
    return {
        "luma_mean": float(luma.mean()),
        "luma_std": float(luma.std()),
        "sat_mean": float(sat.mean()),
        "r_mean": float(r.mean()),
        "g_mean": float(g.mean()),
        "b_mean": float(b.mean()),
    }


def histogram_correlation(a: str | Path, b: str | Path,
                          bins: int = 32) -> float:
    """Correlation of per-channel histograms, 1.0 = identical distribution."""
    def _hist(path: str | Path) -> np.ndarray:
        img = Image.open(path).convert("RGB")
        arr = np.asarray(img, dtype=np.float32)
        parts = []
        for ch in range(3):
            h, _ = np.histogram(arr[..., ch], bins=bins, range=(0, 255))
            parts.append(h.astype(np.float64))
        vec = np.concatenate(parts)
        return vec / max(vec.sum(), 1.0)

    ha, hb = _hist(a), _hist(b)
    denom = float(np.std(ha) * np.std(hb))
    if denom == 0:
        return 1.0 if np.allclose(ha, hb) else 0.0
    return float(np.corrcoef(ha, hb)[0, 1])


def check_continuity(reference: str | Path, candidate: str | Path,
                     warn_below: float = 0.85) -> dict:
    """Compare a candidate frame against a reference still.

    Returns histogram correlation + luma drift, and a pass/warn verdict.
    Use it for: first-frame continuity between consecutive clips, and
    before/after checks on an upscaled clip's first frame.
    """
    ref_stats, cand_stats = frame_stats(reference), frame_stats(candidate)
    corr = histogram_correlation(reference, candidate)
    luma_drift = abs(ref_stats["luma_mean"] - cand_stats["luma_mean"])
    verdict = "pass" if corr >= warn_below and luma_drift < 0.12 else "warn"
    return {
        "reference": str(reference),
        "candidate": str(candidate),
        "hist_corr": round(corr, 3),
        "luma_drift": round(luma_drift, 3),
        "verdict": verdict,
    }
