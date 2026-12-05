"""Model registry: one entry per model, with its own URL, checksum and network.

The old registry pointed `realesr-animevideov3` at the anime_6B weights and
built a 23-block RRDBNet for every model. Here each model carries:

  * the exact official release URL,
  * the SHA-256 of that file (verified after download),
  * the network that matches it (checked with strict state-dict loading).

All weights are the official Real-ESRGAN releases (BSD-3-Clause).
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

RELEASES = "https://github.com/xinntao/Real-ESRGAN/releases/download"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    url: str
    sha256: str
    arch: str               # "rrdb" | "srvgg"
    native_scale: int
    arch_kwargs: tuple      # (key, value) pairs, frozen
    notes: str
    speed: str              # rough relative cost: "fast" | "medium" | "slow"
    denoise_partner: str | None = None   # for the denoise-strength blend

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[-1]


MODELS: dict[str, ModelSpec] = {
    "realesrgan-x2plus": ModelSpec(
        "realesrgan-x2plus", f"{RELEASES}/v0.2.1/RealESRGAN_x2plus.pth",
        "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb",
        "rrdb", 2, (("num_block", 23),),
        "General 2x, natural detail. Your current baseline.", "slow"),
    "realesrgan-x4plus": ModelSpec(
        "realesrgan-x4plus", f"{RELEASES}/v0.1.0/RealESRGAN_x4plus.pth",
        "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
        "rrdb", 4, (("num_block", 23),),
        "General 4x, strongest texture rebuild. Can look over-sharp.", "slow"),
    "realesr-general-x4v3": ModelSpec(
        "realesr-general-x4v3", f"{RELEASES}/v0.2.5.0/realesr-general-x4v3.pth",
        "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",
        "srvgg", 4, (("num_conv", 32),),
        "Compact general model, many times faster. Has a denoise-strength control.",
        "fast", denoise_partner="realesr-general-wdn-x4v3"),
    "realesr-general-wdn-x4v3": ModelSpec(
        "realesr-general-wdn-x4v3", f"{RELEASES}/v0.2.5.0/realesr-general-wdn-x4v3.pth",
        "1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca",
        "srvgg", 4, (("num_conv", 32),),
        "Denoising twin of general-x4v3 (used internally for the denoise slider).",
        "fast"),
    "realesr-animevideov3": ModelSpec(
        "realesr-animevideov3", f"{RELEASES}/v0.2.5.0/realesr-animevideov3.pth",
        "b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d",
        "srvgg", 4, (("num_conv", 16),),
        "Animation / stylized video. Very fast.", "fast"),
    "realesrgan-x4plus-anime": ModelSpec(
        "realesrgan-x4plus-anime", f"{RELEASES}/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        "f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da",
        "rrdb", 4, (("num_block", 6),),
        "Anime illustration model (6-block RRDB). Flat colours, clean lines.",
        "medium"),
}

# Old CLI/UI names still accepted.
ALIASES = {"animevideov3": "realesr-animevideov3"}


def resolve(name: str) -> ModelSpec:
    name = ALIASES.get(name, name)
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    return MODELS[name]


def weights_dir(base: str | Path | None = None) -> Path:
    root = Path(base or os.environ.get("AGNIPANKH_WEIGHTS")
                or Path.home() / ".cache" / "agnipankh-upscaler")
    root.mkdir(parents=True, exist_ok=True)
    return root


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_weights(name: str, dest_dir: str | Path | None = None) -> Path:
    """Download (once) and checksum-verify a model's weights."""
    spec = resolve(name)
    out = weights_dir(dest_dir) / spec.filename
    if out.exists():
        if _sha256(out) == spec.sha256:
            return out
        print(f"{out.name}: checksum mismatch, re-downloading")
        out.unlink()
    tmp = out.with_suffix(out.suffix + ".part")
    print(f"downloading {spec.filename} ...")
    urllib.request.urlretrieve(spec.url, tmp)
    got = _sha256(tmp)
    if got != spec.sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{spec.filename}: checksum mismatch "
                           f"(expected {spec.sha256[:12]}…, got {got[:12]}…)")
    tmp.replace(out)
    return out


def _build(spec: ModelSpec):
    from .archs import RRDBNet, SRVGGNetCompact
    kw = dict(spec.arch_kwargs)
    if spec.arch == "rrdb":
        return RRDBNet(scale=spec.native_scale, **kw)
    if spec.arch == "srvgg":
        return SRVGGNetCompact(upscale=spec.native_scale, act_type="prelu", **kw)
    raise ValueError(spec.arch)


def _state_dict(path: Path) -> dict:
    import torch
    data = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("params_ema", "params"):
        if key in data:
            return data[key]
    return data


def load_model(name: str, device: str = "cpu", half: bool = False,
               denoise: float | None = None, weights_root: str | Path | None = None):
    """Build the right network, load verified weights (strict), eval mode.

    denoise: only for realesr-general-x4v3. 0 = keep all noise/grain,
    1 = full denoise. Blends the two official weight sets (the same
    "DNI" trick the official inference script uses).
    """
    spec = resolve(name)
    net = _build(spec)
    sd = _state_dict(download_weights(spec.name, weights_root))
    if denoise is not None and spec.denoise_partner and denoise < 1.0:
        partner = _state_dict(download_weights(spec.denoise_partner, weights_root))
        d = max(0.0, min(1.0, float(denoise)))
        # official convention: weight d on the normal model, 1-d on the wdn twin
        sd = {k: d * v + (1.0 - d) * partner[k] for k, v in sd.items()}
    net.load_state_dict(sd, strict=True)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    net = net.to(device)
    if half:
        net = net.half()
    return net, spec
