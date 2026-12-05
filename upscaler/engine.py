"""Agnipankh Enhance engine: streaming, Topaz-style video enhancement.

    source --ffmpeg decode--> RGB frames --AI model (batched, fp16, tiled)-->
      resize to exact target --> recover original detail --> temporal
      stabilize --> crop/pad --> ffmpeg encode (+ grain, + original audio)

What is different from the old PNG pipeline:

  * No PNG round-trip for the torch backend: frames stream through pipes,
    so there is no disk I/O per frame and no stale-frame folder to go wrong.
  * Each job gets its own fresh work directory (only used by the ncnn and
    SeedVR2 backends) and every frame count is checked.
  * The actual backend, model, weights checksum, device and timings are
    written to a JSON report next to the output. Nothing is silently
    swapped (e.g. RIFE -> ffmpeg fallback is recorded, not hidden).
  * Out-of-memory on the GPU halves the batch, then switches to tiling,
    and retries the same frames.

Original code for this project.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .probe import VideoInfo, probe_video

TARGETS = {"720p": (1280, 720), "1080p": (1920, 1080), "1440p": (2560, 1440),
           "4k": (3840, 2160), "2160p": (3840, 2160)}
MP4_COPY_AUDIO = {"aac", "mp3", "ac3", "eac3", "alac", "opus", "flac"}


# --------------------------------------------------------------------------
# Settings + Topaz-style modes
# --------------------------------------------------------------------------

@dataclass
class EnhanceSettings:
    mode: str = "natural"           # see MODES
    model: str | None = None        # override the mode's model
    backend: str = "auto"           # auto | torch | ncnn | seedvr2 | passthrough
    scale: int = 2                  # used when target is None
    target: str | None = None       # None | 1080p | 1440p | 4k | "WxH"
    fit: str = "pad"                # fit | pad | crop  (only with target)
    recover_detail: float | None = None   # 0..1 blend toward clean resize
    denoise: float | None = None    # 0..1 (general-x4v3 models only)
    stabilize: float | None = None  # 0..0.95 temporal stabilization
    grain: float = 0.0              # 0..1 film grain added at encode
    start: float = 0.0              # preview: start second
    duration: float | None = None   # preview: seconds (None = to end)
    codec: str = "h264"             # h264 | h265
    crf: int = 16
    preset: str = "medium"
    batch_size: int = 0             # 0 = auto
    tile: int = 0                   # 0 = auto (no tile unless OOM)
    device: str | None = None       # None = cuda if available
    keep_work: bool = False
    seedvr2: dict = field(default_factory=dict)  # extra SeedVR2 options


# Each mode: which model and sensible defaults. The Topaz names are the
# closest *role* match, not a claim of equal quality.
MODES: dict[str, dict] = {
    "natural": dict(model="realesrgan-x2plus", recover_detail=0.25, stabilize=0.4,
                    label="Natural — restrained, film-friendly (role of Proteus Natural)"),
    "detail": dict(model="realesrgan-x4plus", recover_detail=0.15, stabilize=0.45,
                   label="Detail — strongest texture rebuild (role of Rhea)"),
    "fast": dict(model="realesr-general-x4v3", recover_detail=0.2, stabilize=0.4,
                 denoise=0.5,
                 label="Fast — compact model, many times quicker (role of Artemis)"),
    "denoise": dict(model="realesr-general-x4v3", recover_detail=0.1, stabilize=0.5,
                    denoise=1.0,
                    label="Denoise — noisy / compressed shots (role of Nyx)"),
    "animation": dict(model="realesr-animevideov3", recover_detail=0.0, stabilize=0.3,
                      label="Animation — stylized / CG (role of Gaia)"),
    "generative": dict(model="seedvr2", backend="seedvr2", recover_detail=0.0,
                       stabilize=0.0,
                       label="Generative — SeedVR2 diffusion, experimental "
                             "(role of Starlight)"),
}


def resolve_settings(s: EnhanceSettings) -> EnhanceSettings:
    """Fill unset fields from the chosen mode."""
    if s.mode not in MODES:
        raise ValueError(f"unknown mode {s.mode!r}; choose from {sorted(MODES)}")
    m = MODES[s.mode]
    out = EnhanceSettings(**asdict(s))
    out.model = out.model or m["model"]
    if out.backend == "auto" and m.get("backend"):
        out.backend = m["backend"]
    for key in ("recover_detail", "stabilize", "denoise"):
        if getattr(out, key) is None:
            setattr(out, key, m.get(key, 0.0 if key != "denoise" else None))
    if out.model == "seedvr2":
        out.backend = "seedvr2"
    return out


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------

def _even(x: float) -> int:
    return max(2, int(round(x / 2.0)) * 2)


def plan_geometry(src_w: int, src_h: int, scale: int, target: str | None,
                  fit: str) -> dict:
    """Work out the resize size and the final frame size.

    Returns {resize: (w,h), final: (w,h), crop: (x,y) or None, pad: (x,y) or None}.
    """
    if not target:
        w, h = _even(src_w * scale), _even(src_h * scale)
        return {"resize": (w, h), "final": (w, h), "crop": None, "pad": None}
    t = target.lower()
    if t in TARGETS:
        bw, bh = TARGETS[t]
    elif "x" in t:
        bw, bh = (int(v) for v in t.split("x"))
    else:
        raise ValueError(f"bad target {target!r}")
    if src_h > src_w and t in TARGETS:      # portrait clip -> portrait box
        bw, bh = bh, bw
    if fit == "crop":
        k = max(bw / src_w, bh / src_h)
        rw, rh = _even(src_w * k), _even(src_h * k)
        rw, rh = max(rw, bw), max(rh, bh)
        return {"resize": (rw, rh), "final": (bw, bh),
                "crop": ((rw - bw) // 2, (rh - bh) // 2), "pad": None}
    k = min(bw / src_w, bh / src_h)
    rw, rh = min(_even(src_w * k), bw), min(_even(src_h * k), bh)
    if fit == "fit":
        return {"resize": (rw, rh), "final": (rw, rh), "crop": None, "pad": None}
    return {"resize": (rw, rh), "final": (bw, bh), "crop": None,
            "pad": ((bw - rw) // 2, (bh - rh) // 2)}


# --------------------------------------------------------------------------
# ffmpeg I/O
# --------------------------------------------------------------------------

def _matrix(info: VideoInfo) -> tuple[str, str]:
    """Colour matrix + range to use when converting YUV <-> RGB.

    Untagged HD video is treated as BT.709 (what players assume); getting
    this wrong shifts skin tones slightly between source and output.
    """
    cs = info.color_space
    if cs in ("bt709",):
        m = "bt709"
    elif cs in ("smpte170m", "bt470bg"):
        m = "bt601"
    elif cs.startswith("bt2020"):
        m = "bt2020"
    else:
        m = "bt709" if info.height >= 600 else "bt601"
    rng = "pc" if info.color_range in ("pc", "jpeg") else "tv"
    return m, rng


class FrameReader:
    """Decode a video to RGB24 frames through a pipe, in a background thread."""

    def __init__(self, video: Path, width: int, height: int, start: float = 0.0,
                 duration: float | None = None, vf_in: str | None = None,
                 is_image_seq: bool = False, fps: str | None = None):
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]
        if is_image_seq:
            cmd += ["-framerate", fps or "24", "-start_number", "1",
                    "-i", str(video)]
        else:
            if start:
                cmd += ["-ss", f"{start:.3f}"]
            cmd += ["-i", str(video)]
            if duration is not None:
                cmd += ["-t", f"{duration:.3f}"]
        vf = [vf_in] if vf_in else []
        vf.append("format=rgb24")
        cmd += ["-map", "0:v:0", "-vf", ",".join(vf), "-f", "rawvideo",
                "-pix_fmt", "rgb24", "-"]
        self.w, self.h = width, height
        self.frame_bytes = width * height * 3
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE)
        self.q: queue.Queue = queue.Queue(maxsize=16)
        self.count = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            while True:
                buf = self.proc.stdout.read(self.frame_bytes)
                if len(buf) < self.frame_bytes:
                    break
                self.q.put(np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3))
                self.count += 1
        finally:
            self.q.put(None)

    def read(self, n: int) -> list[np.ndarray]:
        out = []
        while len(out) < n:
            item = self.q.get()
            if item is None:
                self.q.put(None)
                break
            out.append(item)
        return out

    def close(self) -> str:
        """Stop decoding (even mid-stream, e.g. after an error) and reap ffmpeg."""
        if self.proc.poll() is None and self.thread.is_alive():
            self.proc.kill()
        while self.thread.is_alive():          # unblock a full queue
            try:
                self.q.get(timeout=0.1)
            except queue.Empty:
                pass
        self.proc.wait()
        return self.proc.stderr.read().decode(errors="replace")


class FrameWriter:
    """Encode RGB24 frames to mp4 through a pipe; maps the original audio."""

    def __init__(self, out_path: Path, width: int, height: int, fps: str,
                 info: VideoInfo, s: EnhanceSettings, audio_src: Path | None):
        matrix, _ = _matrix(info)
        enc_matrix = "bt709" if matrix != "bt2020" else "bt2020"
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostdin",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
               "-framerate", fps, "-i", "-"]
        self.audio_mode = "none"
        if audio_src is not None and info.has_audio:
            if s.start:
                cmd += ["-ss", f"{s.start:.3f}"]
            cmd += ["-i", str(audio_src)]
            if s.duration is not None:
                cmd += ["-t", f"{s.duration:.3f}"]
        vf = [f"scale=out_color_matrix={enc_matrix}:out_range=tv,format=yuv420p"]
        if s.grain > 0:   # luma-only, temporal grain, after conversion to YUV
            strength = max(1, int(round(s.grain * 14)))
            vf.append(f"noise=c0s={strength}:c0f=t+u:c1s=0:c2s=0")
        cmd += ["-map", "0:v:0", "-vf", ",".join(vf)]
        if s.codec == "h265":
            cmd += ["-c:v", "libx265", "-tag:v", "hvc1", "-x265-params", "log-level=error"]
        else:
            cmd += ["-c:v", "libx264"]
        cmd += ["-preset", s.preset, "-crf", str(s.crf),
                "-color_primaries", enc_matrix if enc_matrix != "bt2020" else "bt2020",
                "-color_trc", "bt709" if enc_matrix == "bt709" else "bt2020-10",
                "-colorspace", enc_matrix if enc_matrix != "bt2020" else "bt2020nc",
                "-color_range", "tv"]
        if audio_src is not None and info.has_audio:
            cmd += ["-map", "1:a:0?"]
            if info.audio_codec in MP4_COPY_AUDIO:
                cmd += ["-c:a", "copy"]
                self.audio_mode = f"copy ({info.audio_codec})"
            else:
                cmd += ["-c:a", "aac", "-b:a", "256k"]
                self.audio_mode = f"aac re-encode (source {info.audio_codec or '?'})"
        cmd += ["-movflags", "+faststart", str(out_path)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                     stderr=subprocess.PIPE)
        self.q: queue.Queue = queue.Queue(maxsize=8)
        self.count = 0
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            while True:
                item = self.q.get()
                if item is None:
                    break
                self.proc.stdin.write(item)
                self.count += 1
        except BaseException as exc:  # broken pipe etc.
            self.error = exc

    def write(self, frame: np.ndarray) -> None:
        if self.error:
            raise RuntimeError(f"encoder failed: {self.error}")
        self.q.put(np.ascontiguousarray(frame).tobytes())

    def abort(self) -> None:
        self.proc.kill()
        self.error = self.error or RuntimeError("aborted")
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass
        self.q.put(None)
        self.thread.join()
        self.proc.wait()

    def close(self) -> None:
        self.q.put(None)
        self.thread.join()
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass
        rc = self.proc.wait()
        err = self.proc.stderr.read().decode(errors="replace")
        if rc != 0 or self.error:
            raise RuntimeError(f"ffmpeg encode failed ({rc}): {err[-1500:]}")


def count_frames(path: Path) -> int:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True)
    try:
        return int(out.stdout.strip().split(",")[0])
    except ValueError:
        return -1


# --------------------------------------------------------------------------
# AI backends
# --------------------------------------------------------------------------

class TorchUpscaler:
    """Batched fp16 inference with automatic OOM recovery (batch -> tiles)."""

    def __init__(self, model_name: str, device: str, denoise: float | None,
                 batch_size: int, tile: int):
        import torch
        from .models import load_model
        self.torch = torch
        self.device = device
        self.half = device.startswith("cuda")
        self.net, self.spec = load_model(model_name, device=device, half=self.half,
                                         denoise=denoise)
        if batch_size <= 0:
            batch_size = (4 if self.spec.arch == "srvgg" else 1) if self.half else 1
        self.batch_size = batch_size
        self.tile = tile
        self.oom_events = 0

    @property
    def scale(self) -> int:
        return self.spec.native_scale

    def _forward(self, x):
        if not self.tile:
            return self.net(x)
        return self._tiled(x, self.tile)

    def _tiled(self, x, tile: int, pad: int = 32):
        b, c, h, w = x.shape
        s = self.scale
        out = x.new_zeros((b, c, h * s, w * s))
        for y0 in range(0, h, tile):
            for x0 in range(0, w, tile):
                y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
                py0, px0 = max(y0 - pad, 0), max(x0 - pad, 0)
                py1, px1 = min(y1 + pad, h), min(x1 + pad, w)
                part = self.net(x[:, :, py0:py1, px0:px1])
                oy, ox = (y0 - py0) * s, (x0 - px0) * s
                out[:, :, y0 * s:y1 * s, x0 * s:x1 * s] = \
                    part[:, :, oy:oy + (y1 - y0) * s, ox:ox + (x1 - x0) * s]
        return out

    def __call__(self, batch: list[np.ndarray]):
        """List of HxWx3 uint8 -> torch Bx3xHsxWs float in [0,1] on device."""
        torch = self.torch
        arr = np.stack(batch)
        x = torch.from_numpy(arr).to(self.device).permute(0, 3, 1, 2)
        x = x.half() if self.half else x.float()
        x = x / 255.0
        # RRDBNet x2 needs dimensions divisible by 2 (pixel_unshuffle)
        h, w = x.shape[-2:]
        ph, pw = h % 2, w % 2
        if ph or pw:
            x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="replicate")
        results = []
        i = 0
        while i < x.shape[0]:
            chunk = x[i:i + self.batch_size]
            try:
                with torch.inference_mode():
                    y = self._forward(chunk).clamp_(0, 1)
                results.append(y)
                i += chunk.shape[0]
            except torch.cuda.OutOfMemoryError:
                self.oom_events += 1
                del chunk
                torch.cuda.empty_cache()
                if self.batch_size > 1:
                    self.batch_size //= 2
                    print(f"  GPU memory full -> batch size {self.batch_size}")
                elif self.tile == 0 or self.tile > 128:
                    self.tile = 512 if self.tile == 0 else self.tile // 2
                    print(f"  GPU memory full -> tiling at {self.tile}px")
                else:
                    raise
        y = torch.cat(results)
        if ph or pw:
            y = y[..., :h * self.scale, :w * self.scale]
        return y


class PassthroughUpscaler:
    """Bicubic resize only. For pipeline tests — never call this AI."""

    def __init__(self, scale: int, device: str):
        import torch
        self.torch, self.scale, self.device = torch, scale, device
        self.batch_size = 4
        self.oom_events = 0

    def __call__(self, batch):
        torch = self.torch
        x = torch.from_numpy(np.stack(batch)).to(self.device).permute(0, 3, 1, 2)
        x = x.float() / 255.0
        return torch.nn.functional.interpolate(
            x, scale_factor=self.scale, mode="bicubic", align_corners=False).clamp_(0, 1)


# --------------------------------------------------------------------------
# Main entry
# --------------------------------------------------------------------------

def _pick_device(pref: str | None) -> str:
    import torch
    if pref:
        return pref
    return "cuda" if torch.cuda.is_available() else "cpu"


def _job_dir(out_path: Path, keep: bool) -> Path:
    root = Path(os.environ.get("AGNIPANKH_WORK") or out_path.parent / ".agnipankh-work")
    job = root / f"{out_path.stem}-{uuid.uuid4().hex[:8]}"
    if job.exists():
        shutil.rmtree(job)
    job.mkdir(parents=True)
    return job


def _write_png_frames(video: Path, info: VideoInfo, s: EnhanceSettings,
                      dest: Path, vf_in: str) -> int:
    """Decode the (preview-trimmed) source into a fresh PNG folder."""
    import cv2
    dest.mkdir(parents=True, exist_ok=False)
    w, h = info.display_size
    reader = FrameReader(video, w, h, s.start, s.duration, vf_in)
    n = 0
    while True:
        frames = reader.read(8)
        if not frames:
            break
        for f in frames:
            n += 1
            cv2.imwrite(str(dest / f"{n:08d}.png"), f[..., ::-1])
    reader.close()
    return n


def enhance_video(video: str | Path, out_path: str | Path,
                  settings: EnhanceSettings | None = None,
                  progress=None) -> dict:
    """Enhance one clip. Returns the report dict (also saved as <out>.json)."""
    import torch
    import torch.nn.functional as F

    t0 = time.time()
    video, out_path = Path(video), Path(out_path)
    s = resolve_settings(settings or EnhanceSettings())
    info = probe_video(video)
    src_w, src_h = info.display_size
    matrix, rng = _matrix(info)
    vf_in = f"scale=in_color_matrix={matrix}:in_range={rng}"
    warnings: list[str] = []

    if s.start >= info.duration > 0:
        raise ValueError(f"start {s.start}s is past the end ({info.duration:.2f}s)")
    if info.is_hdr:
        warnings.append("HDR source: output is SDR BT.709; check highlights.")

    device = _pick_device(s.device)
    backend = s.backend
    if backend == "auto":
        backend = "torch"   # ncnn is opt-in now; torch path has all features
    geo = plan_geometry(src_w, src_h, s.scale, s.target, s.fit)
    rw, rh = geo["resize"]
    fw, fh = geo["final"]

    job = _job_dir(out_path, s.keep_work)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = job / ("partial" + out_path.suffix)

    # ----- AI frame source -------------------------------------------------
    ai_reader = None
    model_info: dict = {"backend": backend}
    if backend == "torch":
        up = TorchUpscaler(s.model, device, s.denoise, s.batch_size, s.tile)
        model_info.update(model=up.spec.name, weights_sha256=up.spec.sha256,
                          native_scale=up.scale, arch=up.spec.arch,
                          fp16=up.half, denoise=s.denoise
                          if up.spec.denoise_partner else None)
        native = up.scale
    elif backend == "passthrough":
        native = 4 if max(rw / src_w, rh / src_h) > 2 else 2
        up = PassthroughUpscaler(native, device)
        model_info.update(model="bicubic (passthrough — NOT AI)", native_scale=native)
        warnings.append("passthrough backend: bicubic resize only, not AI.")
    elif backend in ("ncnn", "seedvr2"):
        frames_in = job / "frames_in"
        n_in = _write_png_frames(video, info, s, frames_in, vf_in)
        frames_ai = job / "frames_ai"
        if backend == "ncnn":
            from .realesrgan import run_ncnn
            run_ncnn(frames_in, frames_ai, s.model)
            model_info.update(model=s.model, engine="realesrgan-ncnn-vulkan")
        else:
            from .seedvr2 import run_seedvr2
            model_info.update(run_seedvr2(frames_in, frames_ai, info.fps_rational,
                                          short_side=min(rw, rh), opts=s.seedvr2))
        ai_files = sorted(frames_ai.rglob("*.png"))
        if len(ai_files) != n_in:
            raise RuntimeError(f"{backend} produced {len(ai_files)} frames for "
                               f"{n_in} input frames — refusing to encode a "
                               "mismatched video")
        # normalise names so ffmpeg can read the sequence
        seq = job / "frames_seq"
        seq.mkdir()
        for i, f in enumerate(ai_files, 1):
            try:
                os.link(f, seq / f"{i:08d}.png")
            except OSError:
                shutil.copy(f, seq / f"{i:08d}.png")
        import cv2
        probe_img = cv2.imread(str(seq / "00000001.png"))
        ah, aw = probe_img.shape[:2]
        ai_reader = FrameReader(seq / "%08d.png", aw, ah, is_image_seq=True,
                                fps=info.fps_rational)
        native = aw / src_w
        up = None
        model_info["ai_frame_size"] = f"{aw}x{ah}"
    else:
        raise ValueError(f"unknown backend {backend!r}")

    if max(rw / src_w, rh / src_h) > native + 1e-6:
        warnings.append(f"target needs {max(rw / src_w, rh / src_h):.2f}x but the "
                        f"model gives {native}x — the rest is plain resizing.")

    from .temporal import TemporalStabilizer
    stab = TemporalStabilizer(strength=s.stabilize or 0.0)
    recover = float(s.recover_detail or 0.0)

    reader = FrameReader(video, src_w, src_h, s.start, s.duration, vf_in)
    writer = FrameWriter(tmp_out, fw, fh, info.fps_rational, info, s,
                         audio_src=video)

    expected = None
    if info.duration > 0:
        span = (min(s.duration, info.duration - s.start) if s.duration
                else info.duration - s.start)
        expected = int(round(span * info.fps))
    processed = 0
    t_ai = 0.0
    batch_n = getattr(up, "batch_size", 4) if up else 4
    inference = torch.inference_mode()
    inference.__enter__()
    try:
        while True:
            src_batch = reader.read(max(1, batch_n))
            if not src_batch:
                break
            ta = time.time()
            if up is not None:
                ai = up(src_batch)
                batch_n = up.batch_size
            else:
                ai_frames = ai_reader.read(len(src_batch))
                if len(ai_frames) != len(src_batch):
                    raise RuntimeError("AI frame sequence ended early")
                ai = torch.from_numpy(np.stack(ai_frames)).to(device)
                ai = ai.permute(0, 3, 1, 2).float() / 255.0
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t_ai += time.time() - ta

            if ai.shape[-1] != rw or ai.shape[-2] != rh:
                down = ai.shape[-1] > rw
                ai = F.interpolate(ai.float(), size=(rh, rw), mode="bicubic",
                                   align_corners=False, antialias=down).clamp_(0, 1)
            if recover > 0:
                src_t = torch.from_numpy(np.stack(src_batch)).to(device)
                src_t = src_t.permute(0, 3, 1, 2).float() / 255.0
                base = F.interpolate(src_t, size=(rh, rw), mode="bicubic",
                                     align_corners=False,
                                     antialias=rw < src_w).clamp_(0, 1)
                ai = torch.lerp(ai.float(), base, recover)

            for j in range(ai.shape[0]):
                frame = ai[j:j + 1]
                frame = stab(src_batch[j], frame)
                if geo["crop"]:
                    cx, cy = geo["crop"]
                    frame = frame[..., cy:cy + fh, cx:cx + fw]
                if geo["pad"]:
                    px, py = geo["pad"]
                    frame = F.pad(frame.float(), (px, fw - rw - px, py, fh - rh - py),
                                  value=0.0)
                u8 = (frame[0].float().clamp(0, 1) * 255 + 0.5).byte()
                writer.write(u8.permute(1, 2, 0).cpu().numpy())
                processed += 1
            if progress:
                progress(processed, expected)
    except BaseException:
        inference.__exit__(None, None, None)
        reader.close()
        if ai_reader:
            ai_reader.close()
        writer.abort()
        raise
    inference.__exit__(None, None, None)
    reader_err = reader.close()
    if ai_reader:
        ai_reader.close()
    writer.close()

    if processed == 0:
        raise RuntimeError(f"no frames decoded from {video}: {reader_err[-500:]}")
    written = count_frames(tmp_out)
    if written != processed:
        raise RuntimeError(f"frame count mismatch: processed {processed}, "
                           f"encoded {written}")
    if expected and abs(expected - processed) > max(2, 0.02 * expected):
        warnings.append(f"expected ~{expected} frames, got {processed} "
                        "(variable frame rate source?)")
    tmp_out.replace(out_path)
    out_info = probe_video(out_path)

    report = {
        "input": str(video), "output": str(out_path),
        "source": f"{src_w}x{src_h} @ {info.fps:.3f}fps, {info.duration:.2f}s",
        "result": f"{out_info.width}x{out_info.height}, {out_info.duration:.2f}s, "
                  f"audio={'yes' if out_info.has_audio else 'no'}",
        "frames": processed, "expected_frames": expected,
        "settings": asdict(s), "geometry": geo, **model_info,
        "device": device + (f" ({torch.cuda.get_device_name(0)})"
                            if device.startswith("cuda") else ""),
        "audio": writer.audio_mode,
        "stabilizer_scene_cuts": stab.cuts if stab.enabled else None,
        "gpu_oom_recoveries": getattr(up, "oom_events", 0) if up else 0,
        "seconds_total": round(time.time() - t0, 1),
        "seconds_ai": round(t_ai, 1),
        "fps_processing": round(processed / max(time.time() - t0, 1e-6), 2),
        "warnings": warnings,
    }
    if device.startswith("cuda"):
        report["gpu_peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    Path(str(out_path) + ".json").write_text(json.dumps(report, indent=2))
    if not s.keep_work:
        shutil.rmtree(job, ignore_errors=True)
        try:
            job.parent.rmdir()
        except OSError:
            pass
    return report


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Agnipankh Enhance — one clip")
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--mode", default="natural", choices=sorted(MODES))
    ap.add_argument("--model", default=None)
    ap.add_argument("--backend", default="auto",
                    choices=["auto", "torch", "ncnn", "seedvr2", "passthrough"])
    ap.add_argument("--scale", type=int, default=2, choices=[2, 4])
    ap.add_argument("--target", default=None, help="1080p | 1440p | 4k | WxH")
    ap.add_argument("--fit", default="pad", choices=["fit", "pad", "crop"])
    ap.add_argument("--recover-detail", type=float, default=None)
    ap.add_argument("--denoise", type=float, default=None)
    ap.add_argument("--stabilize", type=float, default=None)
    ap.add_argument("--grain", type=float, default=0.0)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--codec", default="h264", choices=["h264", "h265"])
    ap.add_argument("--crf", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--tile", type=int, default=0)
    ap.add_argument("--keep-work", action="store_true")
    a = ap.parse_args()
    s = EnhanceSettings(mode=a.mode, model=a.model, backend=a.backend, scale=a.scale,
                        target=a.target, fit=a.fit, recover_detail=a.recover_detail,
                        denoise=a.denoise, stabilize=a.stabilize, grain=a.grain,
                        start=a.start, duration=a.duration, codec=a.codec, crf=a.crf,
                        batch_size=a.batch_size, tile=a.tile, keep_work=a.keep_work)

    def prog(done, total):
        if done % 24 == 0:
            print(f"  {done}/{total or '?'} frames")
    rep = enhance_video(a.input, a.output, s, progress=prog)
    print(json.dumps({k: rep[k] for k in ("result", "model", "backend",
                                          "seconds_total", "warnings")}, indent=2))


if __name__ == "__main__":
    main()
