"""Batch upscale a folder of clips, with checkpoints + resume.

Usage:
    python -m batch.upscale_folder \
        --input ~/workspace/imagine_media \
        --output ~/workspace/last-phoenix-production/upscaled-2x \
        --project last-phoenix --model realesrgan-x2plus --scale 2 \
        [--backend auto|ncnn|torch|passthrough] [--grade auto] [--rife]

Each clip is checkpointed (done/failed) in the project session store,
so an interrupted run resumes with --resume <session-id> instead of
starting over (ViMax-style named-project + session pattern).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from upscaler.grade import apply_grade, auto_grade
from upscaler.realesrgan import upscale_video
from upscaler.rife import interpolate
from upscaler.session import SessionStore

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".m2ts"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch-upscale a folder of clips")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--project", default="last-phoenix")
    ap.add_argument("--model", default="realesrgan-x2plus")
    ap.add_argument("--scale", type=int, default=2, choices=[2, 4])
    ap.add_argument("--backend", default="auto",
                    choices=["auto", "ncnn", "torch", "passthrough"])
    ap.add_argument("--grade", default="none",
                    help="none | auto | preset name (see upscaler.grade)")
    ap.add_argument("--rife", action="store_true")
    ap.add_argument("--resume", default=None,
                    help="Session id to resume (from a previous run)")
    ap.add_argument("--root", type=Path, default=Path.cwd(),
                    help="Project root holding .agnipankh/ sessions")
    args = ap.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    store = SessionStore(args.root, args.project)
    if args.resume:
        session_id = args.resume
        print(f"resuming session {session_id}")
    else:
        session_id = store.start_session("batch-upscale", params={
            "model": args.model, "scale": args.scale,
            "backend": args.backend, "grade": args.grade,
            "rife": args.rife,
            "input": str(args.input), "output": str(args.output)})
        print(f"session: {session_id}")

    clips = sorted(p for p in args.input.iterdir()
                   if p.suffix.lower() in VIDEO_EXTS)
    todo = store.pending_keys(session_id, [c.name for c in clips])
    print(f"{len(clips)} clips, {len(todo)} remaining")
    for clip in clips:
        if clip.name not in todo:
            continue
        out = args.output / f"{clip.stem}_up{args.scale}x.mp4"
        try:
            upscale_video(clip, out, model=args.model, scale=args.scale,
                          backend=args.backend)
            current = out
            if args.rife:
                rife_out = args.output / f"{clip.stem}_up{args.scale}x_rife.mp4"
                interpolate(current, rife_out, factor=2)
                current = rife_out
            if args.grade != "none":
                from upscaler.grade import get_preset
                filt = auto_grade(current)[0] if args.grade == "auto" \
                    else get_preset(args.grade)
                graded = args.output / f"{clip.stem}_up{args.scale}x_graded.mp4"
                apply_grade(current, graded, filt)
                current = graded
            store.checkpoint(session_id, clip.name, "done",
                             {"output": str(current)})
            print(f"  done: {clip.name} -> {current.name}")
        except Exception as exc:  # keep going; resume will retry failures
            store.checkpoint(session_id, clip.name, "failed",
                             {"error": str(exc)[:300]})
            print(f"  FAILED: {clip.name}: {exc}")
    store.finish_session(session_id)
    print(store.summary(session_id))


if __name__ == "__main__":
    main()
