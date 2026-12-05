"""Batch-enhance a folder of clips, with checkpoints + resume.

Usage:
    python -m batch.upscale_folder --input /content/clips --output /content/out \
        --mode natural --target 1080p [--stabilize 0.4] [--grain 0.1] \
        [--preview-seconds 3]  [--grade auto] [--rife] [--resume <id>]

Each clip is checkpointed (done/failed) in the project session store, so an
interrupted run resumes instead of starting over. Outputs are written to a
temp file and renamed only when the frame count checks out, so a crash
never leaves a half-written clip that looks finished. Resuming with
different settings is refused (prevents mixing two looks in one batch).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from upscaler.engine import MODES, EnhanceSettings, enhance_video  # noqa: E402
from upscaler.session import SessionStore  # noqa: E402

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".m2ts", ".webm"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch-enhance a folder of clips")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--project", default="last-phoenix")
    ap.add_argument("--mode", default="natural", choices=sorted(MODES))
    ap.add_argument("--model", default=None, help="override the mode's model")
    ap.add_argument("--backend", default="auto",
                    choices=["auto", "torch", "ncnn", "seedvr2", "passthrough"])
    ap.add_argument("--scale", type=int, default=2, choices=[2, 4])
    ap.add_argument("--target", default=None, help="1080p | 1440p | 4k | WxH")
    ap.add_argument("--fit", default="pad", choices=["fit", "pad", "crop"])
    ap.add_argument("--recover-detail", type=float, default=None)
    ap.add_argument("--denoise", type=float, default=None)
    ap.add_argument("--stabilize", type=float, default=None)
    ap.add_argument("--grain", type=float, default=0.0)
    ap.add_argument("--preview-seconds", type=float, default=None,
                    help="only render the first N seconds of each clip")
    ap.add_argument("--codec", default="h264", choices=["h264", "h265"])
    ap.add_argument("--crf", type=int, default=16)
    ap.add_argument("--grade", default="none",
                    help="none | auto | preset name (see upscaler.grade)")
    ap.add_argument("--rife", action="store_true",
                    help="double the frame rate afterwards (keep 24fps unless needed)")
    ap.add_argument("--resume", default=None, help="session id to resume")
    ap.add_argument("--root", type=Path, default=Path.cwd(),
                    help="project root holding .agnipankh/ sessions")
    args = ap.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    params = {k: v for k, v in vars(args).items()
              if k not in ("resume", "root", "input", "output")}
    params = {k: (str(v) if isinstance(v, Path) else v) for k, v in params.items()}
    store = SessionStore(args.root, args.project)
    if args.resume:
        session_id = args.resume
        old = store._load()["sessions"].get(session_id, {}).get("params", {})
        old = {k: v for k, v in old.items() if k in params}
        if old and old != params:
            diff = {k: (old.get(k), params[k]) for k in params if old.get(k) != params[k]}
            sys.exit(f"refusing to resume {session_id}: settings changed {diff}")
        print(f"resuming session {session_id}")
    else:
        session_id = store.start_session("batch-enhance", params=params)
        print(f"session: {session_id}   (resume with --resume {session_id})")

    clips = sorted(p for p in args.input.iterdir() if p.suffix.lower() in VIDEO_EXTS)
    todo = set(store.pending_keys(session_id, [c.name for c in clips]))
    print(f"{len(clips)} clips, {len(todo)} remaining  [mode={args.mode}]")
    t_batch = time.time()
    for n, clip in enumerate(clips, 1):
        if clip.name not in todo:
            continue
        size = args.target or f"{args.scale}x"
        out = args.output / f"{clip.stem}_{args.mode}_{size}.mp4"
        s = EnhanceSettings(mode=args.mode, model=args.model, backend=args.backend,
                            scale=args.scale, target=args.target, fit=args.fit,
                            recover_detail=args.recover_detail, denoise=args.denoise,
                            stabilize=args.stabilize, grain=args.grain,
                            duration=args.preview_seconds, codec=args.codec,
                            crf=args.crf)
        try:
            report = enhance_video(clip, out, s)
            current = out
            if args.grade != "none":
                from upscaler.grade import apply_grade, auto_grade, get_preset
                filt = auto_grade(current)[0] if args.grade == "auto" \
                    else get_preset(args.grade)
                graded = out.with_name(out.stem + "_graded.mp4")
                apply_grade(current, graded, filt)
                current = graded
            engine = None
            if args.rife:
                from upscaler.rife import interpolate_with_engine
                rife_out = current.with_name(current.stem + "_2xfps.mp4")
                _, engine = interpolate_with_engine(current, rife_out)
                current = rife_out
            store.checkpoint(session_id, clip.name, "done",
                             {"output": str(current), "seconds": report["seconds_total"],
                              "interpolation": engine, "warnings": report["warnings"]})
            print(f"  [{n}/{len(clips)}] done: {clip.name} -> {current.name} "
                  f"({report['seconds_total']}s)")
        except Exception as exc:  # keep going; resume retries failures
            store.checkpoint(session_id, clip.name, "failed", {"error": str(exc)[:500]})
            print(f"  [{n}/{len(clips)}] FAILED: {clip.name}: {exc}")
    store.finish_session(session_id)
    summary = store.summary(session_id)
    summary["minutes"] = round((time.time() - t_batch) / 60, 1)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
