"""ffprobe helpers: duration, frame rate, dimensions, HDR / portrait checks.

Original code. The HDR-tone-map and rotation-aware portrait ideas are
documented patterns from the video-use project (MIT) — reimplemented here
in our own words; see THIRD-PARTY-LICENSES.md.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

HDR_TRANSFERS = {"smpte2084", "arib-std-b67"}  # PQ (HDR10) and HLG


@dataclass
class VideoInfo:
    path: Path
    duration: float
    width: int
    height: int
    fps: float
    fps_rational: str
    has_audio: bool
    color_transfer: str = ""
    rotation: float = 0.0
    color_space: str = ""
    color_range: str = ""
    audio_codec: str = ""
    nb_frames: int = 0

    @property
    def display_size(self) -> tuple[int, int]:
        """(width, height) as decoded by ffmpeg (which auto-rotates)."""
        if int(round(self.rotation)) % 180 == 90:
            return self.height, self.width
        return self.width, self.height

    @property
    def is_portrait(self) -> bool:
        """Display orientation, honouring quarter-turn rotation metadata."""
        w, h = self.width, self.height
        if int(round(self.rotation)) % 360 in (90, 270):
            w, h = h, w
        return h > w

    @property
    def is_hdr(self) -> bool:
        return self.color_transfer in HDR_TRANSFERS


def _probe_json(path: Path) -> dict:
    # NOTE: do NOT pass -select_streams here. Selecting only v:0 used to
    # hide the audio stream, so has_audio was always False and upscaled
    # videos came out silent. Probe all streams; callers pick video/audio.
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries",
        "stream=index,codec_type,codec_name,width,height,avg_frame_rate,"
        "r_frame_rate,color_transfer,color_space,color_range,nb_frames"
        ":stream_side_data=rotation",
        "-show_entries", "format=duration",
        "-of", "json",
        str(path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def _rational_to_float(text: str | None) -> float | None:
    if not text or text == "0/0":
        return None
    try:
        value = Fraction(text)
    except (ValueError, ZeroDivisionError):
        return None
    if value <= 0:
        return None
    return float(value)


def probe_video(path: str | Path) -> VideoInfo:
    """Probe a video file and return its stream facts."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"video not found: {path}")
    data = _probe_json(path)
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), streams[0])
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    has_audio = audio is not None

    fps = _rational_to_float(video.get("avg_frame_rate"))
    fps_text = video.get("avg_frame_rate") or ""
    if fps is None:
        fps = _rational_to_float(video.get("r_frame_rate"))
        fps_text = video.get("r_frame_rate") or "24"
    if fps is None:
        fps, fps_text = 24.0, "24"

    rotation = 0.0
    for side in video.get("side_data_list") or []:
        if side.get("rotation") is not None:
            rotation = float(side["rotation"])
            break

    duration = 0.0
    try:
        duration = float(data.get("format", {}).get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0

    return VideoInfo(
        path=path,
        duration=duration,
        width=int(video["width"]),
        height=int(video["height"]),
        fps=fps,
        fps_rational=fps_text,
        has_audio=has_audio,
        color_transfer=str(video.get("color_transfer") or ""),
        rotation=rotation,
        color_space=str(video.get("color_space") or ""),
        color_range=str(video.get("color_range") or ""),
        audio_codec=str((audio or {}).get("codec_name") or ""),
        nb_frames=int(video.get("nb_frames") or 0)
        if str(video.get("nb_frames") or "").isdigit() else 0,
    )
