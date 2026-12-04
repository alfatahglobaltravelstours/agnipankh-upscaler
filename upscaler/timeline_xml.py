"""NLE timeline export: FCPXML (Final Cut Pro) and FCP7 XML
(Premiere Pro / DaVinci Resolve).

Idea adopted from ButterCut (PolyForm Noncommercial 1.0.0 — IDEAS ONLY,
no ButterCut code copied, see THIRD-PARTY-LICENSES.md): a cut is a
single-track linear sequence of clips, each with a source path, a
`start_at` trim point and a `duration`, with times rounded to frame
boundaries. This exporter is written from scratch against the public
FCPXML / FCP7-XML formats; it shares no code with ButterCut's generator.

Caveat: this writes a *basic* single-track timeline (video + its own
audio, no effects, no multi-track B-roll). Always re-import and check
in your NLE before treating it as final.
"""

from __future__ import annotations

import html
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, tostring


def _frames(seconds: float, fps: float) -> int:
    """Round a time to the nearest frame boundary."""
    return max(0, int(round(seconds * fps)))


def _rational(frames: int, fps: float) -> str:
    """FCPXML time value as '<frames>/<fps-as-int>' (e.g. '240/25')."""
    return f"{frames}/{int(round(fps))}s"


def export_fcpxml(clips: list[dict], out_path: str | Path,
                  fps: float = 25.0, project_name: str = "Agnipankh Cut") -> Path:
    """Write a Final Cut Pro .fcpxml timeline (single video track).

    Each clip: {"path": str, "start_at": float, "duration": float,
                "name": str (optional)}.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    root = Element("fcpxml", {"version": "1.12"})
    resources = SubElement(root, "resources")
    fmt = SubElement(resources, "format", {
        "id": "r1", "name": "FFVideoFormat1080p25",
        "frameDuration": f"1/{int(round(fps))}s",
        "width": "1920", "height": "1080", "colorSpace": "1-1-1 (Rec. 709)"})
    asset_ids: dict[str, str] = {}
    for i, clip in enumerate(clips):
        asset_id = f"r{i + 2}"
        asset_ids[clip["path"]] = asset_id
        SubElement(resources, "asset", {
            "id": asset_id, "name": Path(clip["path"]).name,
            "src": f"file://{Path(clip['path']).resolve()}",
            "start": "0s",
            "duration": _rational(_frames(clip.get("total_duration", clip["duration"]),
                                          fps), fps),
            "hasVideo": "1", "hasAudio": "1",
            "videoSources": "1", "audioSources": "1",
            "audioChannels": "2", "audioRate": "48000"})

    library = SubElement(root, "library")
    event = SubElement(library, "event", {"name": project_name})
    project = SubElement(event, "project", {"name": project_name})
    sequence = SubElement(project, "sequence", {
        "format": "r1", "tcStart": "0s", "tcFormat": "NDF",
        "audioLayout": "stereo", "audioRate": "48k"})
    spine = SubElement(sequence, "spine")
    offset = 0
    for clip in clips:
        dur_frames = _frames(clip["duration"], fps)
        start_frames = _frames(clip.get("start_at", 0.0), fps)
        clip_el = SubElement(spine, "clip", {
            "name": clip.get("name") or Path(clip["path"]).stem,
            "offset": _rational(offset, fps),
            "duration": _rational(dur_frames, fps),
            "start": _rational(start_frames, fps),
            "enabled": "1"})
        SubElement(clip_el, "video", {
            "ref": asset_ids[clip["path"]],
            "offset": _rational(start_frames, fps),
            "duration": _rational(dur_frames, fps)})
        SubElement(clip_el, "audio", {
            "ref": asset_ids[clip["path"]],
            "offset": _rational(start_frames, fps),
            "duration": _rational(dur_frames, fps),
            "role": "dialogue"})
        offset += dur_frames
    out_path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n' +
        tostring(root, encoding="unicode"))
    return out_path


def export_fcp7_xml(clips: list[dict], out_path: str | Path,
                    fps: float = 25.0,
                    project_name: str = "Agnipankh Cut") -> Path:
    """Write a FCP7-style .xml timeline (Premiere Pro / DaVinci Resolve).

    Each clip: {"path": str, "start_at": float, "duration": float,
                "name": str (optional), "total_duration": float (optional)}.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    root = Element("xmeml", {"version": "4"})
    sequence = SubElement(root, "sequence", {"id": "sequence-1"})
    SubElement(sequence, "name").text = project_name
    SubElement(sequence, "duration").text = str(
        sum(_frames(c["duration"], fps) for c in clips))
    rate = SubElement(sequence, "rate")
    SubElement(rate, "timebase").text = str(int(round(fps)))
    SubElement(rate, "ntsc").text = "FALSE"
    media = SubElement(sequence, "media")
    video = SubElement(media, "video")
    SubElement(video, "format").text = "FFVideoFormat1080p25"
    track = SubElement(video, "track")
    offset = 0
    for i, clip in enumerate(clips):
        dur = _frames(clip["duration"], fps)
        start = _frames(clip.get("start_at", 0.0), fps)
        total = _frames(clip.get("total_duration", clip["duration"]), fps)
        item = SubElement(track, "clipitem", {"id": f"clipitem-{i + 1}"})
        SubElement(item, "name").text = clip.get("name") or Path(clip["path"]).stem
        SubElement(item, "duration").text = str(dur)
        SubElement(item, "start").text = str(offset)
        SubElement(item, "end").text = str(offset + dur)
        SubElement(item, "in").text = str(start)
        SubElement(item, "out").text = str(start + dur)
        file_el = SubElement(item, "file", {"id": f"file-{i + 1}"})
        SubElement(file_el, "name").text = Path(clip["path"]).name
        SubElement(file_el, "pathurl").text = \
            f"file://{html.escape(str(Path(clip['path']).resolve()))}"
        SubElement(file_el, "duration").text = str(total)
        rate_el = SubElement(file_el, "rate")
        SubElement(rate_el, "timebase").text = str(int(round(fps)))
        SubElement(rate_el, "ntsc").text = "FALSE"
        media_el = SubElement(file_el, "media")
        v_el = SubElement(media_el, "video")
        SubElement(v_el, "duration").text = str(total)
        offset += dur
    out_path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n' +
        tostring(root, encoding="unicode"))
    return out_path


def export_timeline(clips: list[dict], out_dir: str | Path,
                    fps: float = 25.0,
                    project_name: str = "Agnipankh Cut") -> dict[str, Path]:
    """Write both FCPXML and FCP7 XML for the same cut."""
    out_dir = Path(out_dir)
    return {
        "fcpxml": export_fcpxml(clips, out_dir / "timeline.fcpxml",
                                fps=fps, project_name=project_name),
        "fcp7": export_fcp7_xml(clips, out_dir / "timeline.xml",
                                fps=fps, project_name=project_name),
    }
