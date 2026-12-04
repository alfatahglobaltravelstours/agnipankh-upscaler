"""Word-level transcription (free Whisper) and caption SRT building.

video-use uses paid ElevenLabs Scribe for word timestamps. We deliberately
do NOT include that: the free substitute here is faster-whisper
(open-source Whisper, MIT-licensed models). The transcript JSON shape
(words with start/end/type) matches what the EDL renderer expects.

Caption chunking follows the documented video-use pattern (reimplemented
here in our own code): ~2-word cues, closing on punctuation or a pause,
never flashing shorter than 0.35s, UPPERCASE text for the burn-in style.

Original code for this project.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

PUNCT_BREAK = set(".,!?;:")
CHUNK_WORDS = 2
CHUNK_MAX_WORDS = 3
CHUNK_MIN_S = 0.35
CHUNK_PAUSE_S = 0.3


def transcribe_whisper(video: str | Path, out_json: str | Path,
                       model: str = "small", language: str | None = None,
                       device: str = "auto") -> Path:
    """Transcribe with faster-whisper, word timestamps on.

    Returns the JSON path. Requires: pip install faster-whisper.
    On Colab T4 use device="cuda"; on CPU use device="cpu"
    (and a smaller model, e.g. "tiny"/"base").
    """
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError("pip install faster-whisper") from exc
    if device == "auto":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    compute = "float16" if device == "cuda" else "int8"
    whisper = WhisperModel(model, device=device, compute_type=compute)
    segments, _info = whisper.transcribe(
        str(video), language=language, word_timestamps=True)
    words: list[dict] = []
    for seg in segments:
        for w in (seg.words or []):
            words.append({"type": "word", "text": w.word,
                          "start": float(w.start), "end": float(w.end)})
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"words": words}, indent=1))
    print(f"transcript -> {out_json.name} ({len(words)} words)")
    return out_json


def _srt_timestamp(seconds: float) -> str:
    total_ms = int(round(seconds * 1000))
    h, rem = divmod(total_ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _words_in_range(transcript: dict, t_start: float, t_end: float) -> list[dict]:
    out: list[dict] = []
    for w in transcript.get("words", []):
        if w.get("type") != "word":
            continue
        ws, we = w.get("start"), w.get("end")
        if ws is None or we is None:
            continue
        if we <= t_start or ws >= t_end:
            continue
        out.append(w)
    return out


def chunk_words(words: list[dict]) -> list[list[dict]]:
    """Group words into caption cues.

    A cue closes on trailing punctuation, on a pause before the next word,
    at CHUNK_MAX_WORDS, or at CHUNK_WORDS once it lasts >= CHUNK_MIN_S.
    """
    words = [w for w in words if (w.get("text") or "").strip()]
    chunks: list[list[dict]] = []
    current: list[dict] = []
    for i, w in enumerate(words):
        current.append(w)
        text = w["text"].strip()
        nxt = words[i + 1] if i + 1 < len(words) else None
        gap = (nxt["start"] - w["end"]) if nxt else 0.0
        dur = w["end"] - current[0]["start"]
        if (nxt is None
                or text[-1] in PUNCT_BREAK
                or gap >= CHUNK_PAUSE_S
                or len(current) >= CHUNK_MAX_WORDS
                or (len(current) >= CHUNK_WORDS and dur >= CHUNK_MIN_S)):
            chunks.append(current)
            current = []
    if current:
        chunks.append(current)
    return chunks


def build_master_srt(edl: dict, edit_dir: Path, out_path: Path) -> None:
    """Build an output-timeline SRT from per-source transcripts + EDL offsets.

    Times are rebased as word.start - segment_start + segment_offset.
    Text is UPPERCASE, trailing commas/colons stripped.
    """
    transcripts_dir = Path(edit_dir) / "transcripts"
    sources = edl["sources"]
    entries: list[tuple[float, float, str]] = []
    seg_offset = 0.0
    for r in edl["ranges"]:
        src_name = r["source"]
        seg_start, seg_end = float(r["start"]), float(r["end"])
        seg_duration = seg_end - seg_start
        tr_path = transcripts_dir / f"{src_name}.json"
        if not tr_path.exists():
            print(f"  no transcript for {src_name}, skipping captions there")
            seg_offset += seg_duration
            continue
        transcript = json.loads(tr_path.read_text())
        for chunk in chunk_words(_words_in_range(transcript, seg_start, seg_end)):
            local_start = max(seg_start, chunk[0].get("start", seg_start))
            local_end = min(seg_end, chunk[-1].get("end", seg_end))
            out_start = max(0.0, local_start - seg_start) + seg_offset
            out_end = max(0.0, local_end - seg_start) + seg_offset
            if out_end <= out_start:
                out_end = out_start + 0.4
            text = re.sub(r"\s+", " ",
                          " ".join((w.get("text") or "").strip() for w in chunk))
            text = text.strip().rstrip(",;:").upper()
            entries.append((out_start, out_end, text))
        seg_offset += seg_duration
    entries.sort(key=lambda e: e[0])
    lines: list[str] = []
    for i, (a, b, t) in enumerate(entries, start=1):
        lines += [str(i), f"{_srt_timestamp(a)} --> {_srt_timestamp(b)}", t, ""]
    out_path.write_text("\n".join(lines))
    print(f"master SRT -> {out_path.name} ({len(entries)} cues)")
