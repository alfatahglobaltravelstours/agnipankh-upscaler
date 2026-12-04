"""Library organization: one YAML registry per media library.

Idea adopted from ButterCut (PolyForm Noncommercial 1.0.0 — IDEAS ONLY,
no ButterCut code copied, see THIRD-PARTY-LICENSES.md): work is organized
into *libraries* (one per video series/project), each self-contained with
a `library.yaml` as the source of truth holding media entries, per-clip
summaries, transcript paths and processing status; finished timelines
live under `cuts/`.

Our registry is deliberately simpler than ButterCut's: a library here is
a folder of clips (e.g. one scene of The Last Phoenix) plus their
upscale status. The YAML layout is our own.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import yaml

MEDIA_EXTS_VIDEO = {".mov", ".mp4", ".mts", ".m2ts", ".mxf", ".avi"}
MEDIA_EXTS_IMAGE = {".jpg", ".jpeg", ".png"}

# Container allowlist: the intersection of what Final Cut, Premiere and
# Resolve all import natively, so anything registered here opens in any
# of the three editors (same rationale as ButterCut's allowlist).
SUPPORTED_EXTS = MEDIA_EXTS_VIDEO | MEDIA_EXTS_IMAGE


def probe_media(path: Path) -> dict:
    """Duration / resolution / fps for a media file (ffprobe; images: dims)."""
    if path.suffix.lower() in MEDIA_EXTS_IMAGE:
        from PIL import Image
        with Image.open(path) as img:
            return {"kind": "image", "width": img.width, "height": img.height}
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,avg_frame_rate",
         "-show_entries", "format=duration",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True)
    import json
    data = json.loads(out.stdout)
    stream = (data.get("streams") or [{}])[0]
    return {
        "kind": "video",
        "width": int(stream.get("width", 0)),
        "height": int(stream.get("height", 0)),
        "fps": stream.get("avg_frame_rate", ""),
        "duration": float(data.get("format", {}).get("duration") or 0.0),
    }


class Library:
    """A media library: <root>/libraries/<name>/library.yaml + media."""

    def __init__(self, root: str | Path, name: str):
        self.root = Path(root).resolve()
        self.name = name
        self.dir = self.root / "libraries" / name
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "cuts").mkdir(exist_ok=True)
        self.yaml_path = self.dir / "library.yaml"
        if not self.yaml_path.exists():
            self._data = {"name": name, "media": [], "notes": ""}
            self.save()
        else:
            self._data = yaml.safe_load(self.yaml_path.read_text()) or {}
            self._data.setdefault("media", [])

    def save(self) -> None:
        self.yaml_path.write_text(yaml.safe_dump(
            self._data, sort_keys=False, allow_unicode=True))

    def add_media(self, path: str | Path, summary: str = "") -> dict:
        """Register a file. Unsupported containers are rejected with a
        message naming the supported sets (reads stay lenient)."""
        path = Path(path)
        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXTS:
            raise ValueError(
                f"unsupported extension {ext!r}; videos: {sorted(MEDIA_EXTS_VIDEO)}, "
                f"images: {sorted(MEDIA_EXTS_IMAGE)}")
        entry = {"file": str(path), "summary": summary,
                 "status": "pending", **probe_media(path)}
        self._data["media"].append(entry)
        self.save()
        return entry

    def mark(self, filename: str, status: str, **fields) -> None:
        """Update one entry's status (pending/ready/done/failed) + fields."""
        for entry in self._data["media"]:
            if Path(entry["file"]).name == filename:
                entry["status"] = status
                entry.update(fields)
        self.save()

    def entries(self, status: str | None = None) -> list[dict]:
        if status is None:
            return list(self._data["media"])
        return [e for e in self._data["media"] if e.get("status") == status]

    def summary(self) -> dict:
        counts: dict[str, int] = {}
        for e in self._data["media"]:
            counts[e.get("status", "?")] = counts.get(e.get("status", "?"), 0) + 1
        return {"library": self.name, "total": len(self._data["media"]),
                "by_status": counts}
