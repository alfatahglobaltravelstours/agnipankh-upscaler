"""Agnipankh Upscaler — free, open-source AI video upscaler.

Upscales video with Real-ESRGAN (2x/4x) and optional RIFE frame
interpolation, with ffmpeg-based grading, subtitles, EDL rendering,
QC images and NLE timeline export.

The package is original code written for The Last Phoenix / Agnipankh.
Design ideas are credited per-module to the open-source projects that
inspired them (see THIRD-PARTY-LICENSES.md). No third-party code was
copied verbatim into this package.
"""

from .probe import probe_video, VideoInfo

__all__ = ["probe_video", "VideoInfo"]
__version__ = "0.1.0"
