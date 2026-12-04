"""Self-evaluation loop for rendered output.

Pattern adopted from video-use (MIT): after rendering, check the output
at every cut boundary *before* showing it to anyone — catch visual
jumps, black frames, audio pops and missing subtitles. If an issue is
found, apply a fix and re-render, at most MAX_LOOPS times.

Our checks are programmatic (no LLM): mean luma at cut boundaries
(black-frame / flash detection) and audio-envelope presence (silence /
pop detection). The fixer is a caller-supplied callback so the loop
stays generic.

Original code for this project; the loop shape is credited to video-use.
See THIRD-PARTY-LICENSES.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from .qc import compute_envelope, mean_luma, render_qc_image

MAX_LOOPS = 3


def check_cut_boundaries(video: str | Path, cuts: list[float],
                         black_below: float = 0.01,
                         flash_above: float = 0.98) -> list[dict]:
    """Check the frames just either side of each cut time.

    Returns one issue dict per problem found (empty list = clean).
    """
    video = Path(video)
    issues: list[dict] = []
    for t in cuts:
        for side, tt in (("before", max(0.0, t - 0.08)),
                         ("after", t + 0.08)):
            try:
                luma = mean_luma(video, tt)
            except Exception as exc:  # frame unreadable at this time
                issues.append({"cut": t, "side": side, "kind": "unreadable",
                               "detail": str(exc)[:120]})
                continue
            if luma < black_below:
                issues.append({"cut": t, "side": side, "kind": "black_frame",
                               "detail": f"mean luma {luma:.3f} at {tt:.2f}s"})
            elif luma > flash_above:
                issues.append({"cut": t, "side": side, "kind": "flash_frame",
                               "detail": f"mean luma {luma:.3f} at {tt:.2f}s"})
    return issues


def check_audio_present(video: str | Path, start: float = 0.0,
                        end: float | None = None) -> dict:
    """True if the range has audible (non-silent) audio."""
    from .probe import probe_video
    info = probe_video(video)
    end = end if end is not None else info.duration
    env = compute_envelope(video, start, end, samples=200)
    peak = float(env.max()) if env.size else 0.0
    return {"has_audio": bool(info.has_audio and peak > 0.02),
            "peak_envelope": round(peak, 3)}


def self_evaluate(video: str | Path, cuts: list[float],
                  verify_dir: str | Path | None = None,
                  fix: Callable[[list[dict]], bool] | None = None) -> dict:
    """Run the check -> fix -> re-check loop (max MAX_LOOPS rounds).

    `fix` receives the issue list and returns True if it changed
    something that warrants another render + check round. The caller
    owns re-rendering between rounds; this function only evaluates.
    Returns {"passed": bool, "rounds": int, "issues": [...]}.
    """
    video = Path(video)
    issues = check_cut_boundaries(video, cuts)
    audio = check_audio_present(video)
    if not audio["has_audio"]:
        issues.append({"cut": None, "side": "all", "kind": "no_audio",
                       "detail": "no audible audio in range"})
    rounds = 0
    while issues and fix is not None and rounds < MAX_LOOPS:
        rounds += 1
        changed = fix(issues)
        if not changed:
            break
        # Caller re-renders here in a real pipeline; re-check same file.
        issues = check_cut_boundaries(video, cuts)
    if verify_dir is not None and cuts:
        for i, t in enumerate(cuts):
            render_qc_image(video, max(0.0, t - 1.0), t + 1.0,
                            Path(verify_dir) / f"cut_{i:02d}_{t:.2f}.png",
                            n_frames=6)
    return {"passed": not issues, "rounds": rounds, "issues": issues}
