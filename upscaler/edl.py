"""EDL-driven render.

An EDL (edit decision list) is a small JSON file:

    {
      "sources": {"clip_a": "path/to/a.mp4"},
      "ranges": [{"source": "clip_a", "start": 2.0, "end": 12.0,
                  "note": "Kabir wakes"}],
      "grade": "subtle" | "auto" | "<ffmpeg filter>" | null,
      "subtitles": "master.srt" | null,
      "overlays": [{"file": "title.png", "start_in_output": 0.0,
                    "duration": 3.0}]
    }

Render order (the video-use pipeline, reimplemented here in our own code):
  1. Per-segment extract with grade + 30ms audio fades baked in.
  2. Lossless `-c copy` concat into base.mp4 (needs one shared frame rate).
  3. Single filter graph: overlays (PTS-shifted) then `subtitles` LAST.
  4. Two-pass loudnorm to -14 LUFS / -1 dBTP (social-ready audio).

Original code for this project. The pipeline order, the 30ms-fade rule,
the "subtitles last" rule and the loudnorm targets are documented
patterns from the video-use project (MIT) — see THIRD-PARTY-LICENSES.md.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

from .frames import run_ffmpeg
from .grade import auto_grade, get_preset
from .probe import probe_video

# Subtitle style: 2-word UPPERCASE chunks, Helvetica 18 Bold.
# MarginV=90 keeps captions clear of the bottom UI on vertical platforms
# (libass auto-scales the canvas relative to PlayResY=288).
SUB_FORCE_STYLE = (
    "FontName=Helvetica,FontSize=18,Bold=1,"
    "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BackColour=&H00000000,"
    "BorderStyle=1,Outline=2,Shadow=0,"
    "Alignment=2,MarginV=90"
)

FADE_S = 0.03  # 30ms audio fades at every cut — prevents pops
LOUDNORM_I, LOUDNORM_TP, LOUDNORM_LRA = -14.0, -1.0, 11.0

TONEMAP_CHAIN = (
    "zscale=t=linear:npl=100,"
    "format=gbrpf32le,"
    "zscale=p=bt709,"
    "tonemap=tonemap=hable:desat=0,"
    "zscale=t=bt709:m=bt709:r=tv,"
    "format=yuv420p"
)


def resolve_grade(grade_field: str | None) -> str:
    """Resolve an EDL grade field: preset name, raw filter, 'auto', or ''."""
    if not grade_field:
        return ""
    if grade_field == "auto":
        return "__AUTO__"
    if re.fullmatch(r"[a-zA-Z0-9_\-]+", grade_field):
        try:
            return get_preset(grade_field)
        except KeyError:
            print(f"warning: unknown preset {grade_field!r}, using as raw filter")
            return grade_field
    return grade_field


def resolve_path(maybe_path: str, base: Path) -> Path:
    p = Path(maybe_path)
    return p if p.is_absolute() else (base / p).resolve()


def _parse_fps(value: str) -> str:
    text = value.strip()
    if len(text) > 32 or not re.fullmatch(r"(?:[0-9]+(?:\.[0-9]+)?|[0-9]+/[0-9]+)", text):
        raise ValueError(f"bad fps value: {value!r}")
    rate = Fraction(text)
    if rate <= 0 or rate.numerator > 2_147_483_647 or rate.denominator > 2_147_483_647:
        raise ValueError(f"bad fps value: {value!r}")
    return f"{rate.numerator}/{rate.denominator}"


def extract_segment(source: Path, seg_start: float, duration: float,
                    grade_filter: str, out_path: Path,
                    quality: str = "final", rate: str | None = None) -> None:
    """Extract one cut range with grade + 30ms audio fades baked in."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    info = probe_video(source)

    vf_parts: list[str] = []
    if info.is_hdr:
        vf_parts.append(TONEMAP_CHAIN)
    if info.is_portrait:
        vf_parts.append("scale=-2:1920" if quality != "draft" else "scale=-2:1280")
    else:
        vf_parts.append("scale=1920:-2" if quality != "draft" else "scale=1280:-2")
    if grade_filter:
        vf_parts.append(grade_filter)
    vf = ",".join(vf_parts)

    fade_out = max(0.0, duration - FADE_S)
    af = f"afade=t=in:st=0:d={FADE_S},afade=t=out:st={fade_out:.3f}:d={FADE_S}"

    presets = {"final": ("fast", "20"), "preview": ("medium", "22"),
               "draft": ("ultrafast", "28")}
    preset, crf = presets[quality]
    out_rate = rate or info.fps_rational

    run_ffmpeg([
        "ffmpeg", "-y", "-hide_banner", "-nostats",
        "-ss", f"{seg_start:.3f}",
        "-i", str(source),
        "-t", f"{duration:.3f}",
        "-vf", vf, "-af", af,
        "-c:v", "libx264", "-preset", preset, "-crf", crf,
        "-pix_fmt", "yuv420p", "-r", out_rate,
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-movflags", "+faststart", str(out_path),
    ])


def extract_all_segments(edl: dict, edit_dir: Path,
                         quality: str = "final",
                         fps: str | None = None) -> list[Path]:
    """Extract every EDL range. Returns ordered segment paths."""
    resolved = resolve_grade(edl.get("grade"))
    is_auto = resolved == "__AUTO__"
    subdir = {"final": "clips_graded", "preview": "clips_preview",
              "draft": "clips_draft"}[quality]
    clips_dir = edit_dir / subdir
    clips_dir.mkdir(parents=True, exist_ok=True)

    ranges = edl["ranges"]
    sources = edl["sources"]
    if fps is not None:
        out_rate = _parse_fps(str(fps))
    elif ranges:
        first = resolve_path(sources[ranges[0]["source"]], edit_dir)
        out_rate = probe_video(first).fps_rational
    else:
        out_rate = "24"

    paths: list[Path] = []
    print(f"extracting {len(ranges)} segment(s) -> {subdir}/ @ {out_rate} fps")
    for i, r in enumerate(ranges):
        src = resolve_path(sources[r["source"]], edit_dir)
        start, end = float(r["start"]), float(r["end"])
        duration = end - start
        out_path = clips_dir / f"seg_{i:02d}_{r['source']}.mp4"
        if is_auto:
            seg_filter, _ = auto_grade(src, start=start, duration=duration)
        else:
            seg_filter = resolved
        note = r.get("note") or r.get("beat") or ""
        print(f"  [{i:02d}] {r['source']} {start:7.2f}-{end:7.2f} "
              f"({duration:5.2f}s) {note}")
        extract_segment(src, start, duration, seg_filter, out_path,
                        quality=quality, rate=out_rate)
        paths.append(out_path)
    return paths


def concat_segments(segment_paths: list[Path], out_path: Path,
                    edit_dir: Path) -> None:
    """Lossless concat via the concat demuxer (no re-encode)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    concat_list = edit_dir / "_concat.txt"
    concat_list.write_text(
        "".join(f"file '{p.resolve()}'\n" for p in segment_paths))
    try:
        run_ffmpeg(["ffmpeg", "-y", "-hide_banner", "-nostats",
                    "-f", "concat", "-safe", "0", "-i", str(concat_list),
                    "-c", "copy", "-movflags", "+faststart", str(out_path)])
    finally:
        concat_list.unlink(missing_ok=True)


def composite(base_path: Path, overlays: list[dict],
              subtitles_path: Path | None, out_path: Path,
              edit_dir: Path) -> None:
    """Final pass: overlays (PTS-shifted) then subtitles LAST."""
    has_overlays = bool(overlays)
    has_subs = subtitles_path is not None and subtitles_path.exists()
    if not has_overlays and not has_subs:
        run_ffmpeg(["ffmpeg", "-y", "-hide_banner", "-nostats",
                    "-i", str(base_path), "-c", "copy", str(out_path)])
        return

    inputs: list[str] = ["-i", str(base_path)]
    for ov in overlays:
        inputs += ["-i", str(resolve_path(ov["file"], edit_dir))]

    parts: list[str] = []
    for idx, ov in enumerate(overlays, start=1):
        t = float(ov["start_in_output"])
        parts.append(f"[{idx}:v]setpts=PTS-STARTPTS+{t}/TB[a{idx}]")
    current = "[0:v]"
    for idx, ov in enumerate(overlays, start=1):
        t = float(ov["start_in_output"])
        end = t + float(ov["duration"])
        nxt = f"[v{idx}]"
        parts.append(
            f"{current}[a{idx}]overlay=enable='between(t,{t:.3f},{end:.3f})'{nxt}")
        current = nxt
    if has_subs:
        assert subtitles_path is not None
        subs = str(subtitles_path.resolve()).replace(":", r"\:").replace("'", r"\'")
        parts.append(
            f"{current}subtitles='{subs}':force_style='{SUB_FORCE_STYLE}'[outv]")
        out_label = "[outv]"
    elif has_overlays:
        parts.append(f"{current}null[outv]")
        out_label = "[outv]"
    else:
        out_label = "[0:v]"

    run_ffmpeg([
        "ffmpeg", "-y", "-hide_banner", "-nostats",
        *inputs,
        "-filter_complex", ";".join(parts),
        "-map", out_label, "-map", "0:a?",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-c:a", "copy",
        "-movflags", "+faststart", str(out_path),
    ])


def _measure_loudness(video_path: Path) -> dict | None:
    filt = (f"loudnorm=I={LOUDNORM_I}:TP={LOUDNORM_TP}:LRA={LOUDNORM_LRA}"
            ":print_format=json")
    proc = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-nostats", "-i", str(video_path),
         "-af", filt, "-vn", "-f", "null", "-"],
        capture_output=True, text=True)
    err = proc.stderr
    start, end = err.rfind("{"), err.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        data = json.loads(err[start:end + 1])
    except json.JSONDecodeError:
        return None
    need = {"input_i", "input_tp", "input_lra", "input_thresh", "target_offset"}
    return data if need.issubset(data.keys()) else None


def loudnorm(input_path: Path, output_path: Path, two_pass: bool = True) -> bool:
    """Normalize audio to -14 LUFS / -1 dBTP. Returns False if it fell back."""
    if not two_pass:
        filt = f"loudnorm=I={LOUDNORM_I}:TP={LOUDNORM_TP}:LRA={LOUDNORM_LRA}"
        run_ffmpeg(["ffmpeg", "-y", "-hide_banner", "-nostats",
                    "-i", str(input_path), "-c:v", "copy", "-af", filt,
                    "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                    "-movflags", "+faststart", str(output_path)])
        return True
    m = _measure_loudness(input_path)
    if m is None:
        print("  loudnorm measurement failed — falling back to 1-pass")
        return loudnorm(input_path, output_path, two_pass=False)
    filt = (
        f"loudnorm=I={LOUDNORM_I}:TP={LOUDNORM_TP}:LRA={LOUDNORM_LRA}"
        f":measured_I={m['input_i']}:measured_TP={m['input_tp']}"
        f":measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}"
        f":offset={m['target_offset']}:linear=true"
    )
    run_ffmpeg(["ffmpeg", "-y", "-hide_banner", "-nostats",
                "-i", str(input_path), "-c:v", "copy", "-af", filt,
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                "-movflags", "+faststart", str(output_path)])
    return True


def render_edl(edl_path: str | Path, output: str | Path,
               quality: str = "final", fps: str | None = None,
               build_subtitles: bool = False, no_subtitles: bool = False,
               no_loudnorm: bool = False) -> Path:
    """Render an EDL file to a finished video."""
    edl_path = Path(edl_path).resolve()
    if not edl_path.exists():
        sys.exit(f"edl not found: {edl_path}")
    edl = json.loads(edl_path.read_text())
    edit_dir = edl_path.parent
    out_path = Path(output).resolve()

    segments = extract_all_segments(edl, edit_dir, quality=quality, fps=fps)
    base_name = {"final": "base.mp4", "preview": "base_preview.mp4",
                 "draft": "base_draft.mp4"}[quality]
    base_path = edit_dir / base_name
    print(f"concat -> {base_name}")
    concat_segments(segments, base_path, edit_dir)

    subs_path: Path | None = None
    if not no_subtitles:
        if build_subtitles:
            from .subtitles import build_master_srt
            subs_path = edit_dir / "master.srt"
            build_master_srt(edl, edit_dir, subs_path)
        elif edl.get("subtitles"):
            cand = resolve_path(edl["subtitles"], edit_dir)
            if not cand.exists():
                sys.exit(f"subtitles file in EDL not found: {cand}")
            subs_path = cand

    overlays = edl.get("overlays") or []
    if no_loudnorm:
        composite(base_path, overlays, subs_path, out_path, edit_dir)
    else:
        tmp = out_path.with_suffix(".prenorm.mp4")
        composite(base_path, overlays, subs_path, tmp, edit_dir)
        print("loudness normalization -> -14 LUFS / -1 dBTP")
        loudnorm(tmp, out_path, two_pass=(quality == "final"))
        tmp.unlink(missing_ok=True)

    print(f"done: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    return out_path


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Render a video from an EDL")
    ap.add_argument("edl", type=Path)
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--build-subtitles", action="store_true")
    ap.add_argument("--no-subtitles", action="store_true")
    ap.add_argument("--no-loudnorm", action="store_true")
    ap.add_argument("--fps", default=None)
    args = ap.parse_args()
    quality = "draft" if args.draft else ("preview" if args.preview else "final")
    render_edl(args.edl, args.output, quality=quality, fps=args.fps,
               build_subtitles=args.build_subtitles,
               no_subtitles=args.no_subtitles, no_loudnorm=args.no_loudnorm)


if __name__ == "__main__":
    main()
