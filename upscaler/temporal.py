"""Temporal stabilization: stop frame-by-frame AI detail from flickering.

Real-ESRGAN upscales every frame on its own, so fine texture (skin, cloth,
foliage, grain) is re-invented slightly differently on each frame. On
playback that reads as shimmer. Topaz's video models avoid it by looking
at neighbouring frames; this module gets most of that benefit cheaply:

  1. Optical flow (OpenCV DIS) is measured on the small SOURCE frames,
     not the AI output, so it reflects real motion, not AI noise.
  2. The previous ENHANCED frame is warped along that motion onto the
     current frame (on the GPU, with grid_sample).
  3. Where the warp is trustworthy (the source frames agree after
     warping), the current enhanced frame is blended toward the warped
     previous one. Where they disagree (new objects, occlusions, fire,
     fast motion) nothing is blended, so there is no ghosting.
  4. A scene cut (the whole frame disagrees) resets the history.

strength 0 = off; 0.3-0.5 = typical; above 0.7 can soften moving texture.

Original code for this project.
"""

from __future__ import annotations

import numpy as np


class TemporalStabilizer:
    def __init__(self, strength: float = 0.4, max_flow_width: int = 960,
                 err_threshold: float = 0.05, cut_threshold: float = 0.15):
        self.strength = float(max(0.0, min(0.95, strength)))
        self.max_flow_width = max_flow_width
        self.err_threshold = err_threshold
        self.cut_threshold = cut_threshold
        self.prev_src = None      # float32 HxWx3 in [0,1], flow resolution
        self.prev_out = None      # torch 1x3xHxW
        self.cuts = 0
        self.frames = 0
        self._dis = None

    @property
    def enabled(self) -> bool:
        return self.strength > 0.0

    def _flow_engine(self):
        if self._dis is None:
            import cv2
            self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        return self._dis

    def _small(self, src_rgb: np.ndarray) -> np.ndarray:
        import cv2
        h, w = src_rgb.shape[:2]
        if w > self.max_flow_width:
            nh = int(round(h * self.max_flow_width / w))
            src_rgb = cv2.resize(src_rgb, (self.max_flow_width, nh),
                                 interpolation=cv2.INTER_AREA)
        return src_rgb.astype(np.float32) / 255.0

    def reset(self) -> None:
        self.prev_src = None
        self.prev_out = None

    def __call__(self, src_rgb: np.ndarray, out):
        """src_rgb: HxWx3 uint8 source frame. out: torch 1x3xHoxWo in [0,1].

        Returns the stabilized output tensor (same shape/dtype/device).
        """
        if not self.enabled:
            return out
        import cv2
        import torch
        import torch.nn.functional as F

        self.frames += 1
        cur = self._small(src_rgb)
        if self.prev_src is None or self.prev_out is None \
                or self.prev_out.shape != out.shape:
            self.prev_src, self.prev_out = cur, out
            return out

        cur_g = cv2.cvtColor((cur * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        prv_g = cv2.cvtColor((self.prev_src * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        # flow such that cur(x) ~= prev(x + flow(x))
        flow = self._flow_engine().calc(cur_g, prv_g, None)
        h, w = cur_g.shape
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32),
                             np.arange(h, dtype=np.float32))
        warped_src = cv2.remap(self.prev_src, gx + flow[..., 0], gy + flow[..., 1],
                               interpolation=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
        err = np.abs(cur - warped_src).mean(axis=2)
        err = cv2.GaussianBlur(err, (0, 0), 2.5)
        median = float(np.median(err))

        if median > self.cut_threshold:   # scene cut / flash
            self.cuts += 1
            self.prev_src, self.prev_out = cur, out
            return out

        # Grain/noise makes every pixel differ a little; only treat
        # differences well above this frame's noise floor as real change.
        thr = max(self.err_threshold, 3.0 * median)
        conf = np.clip(1.0 - err / thr, 0.0, 1.0) ** 2
        # pixels whose flow points outside the frame have no history
        sx, sy = gx + flow[..., 0], gy + flow[..., 1]
        conf[(sx < 0) | (sx > w - 1) | (sy < 0) | (sy > h - 1)] = 0.0

        dev, dt = out.device, out.dtype
        ho, wo = out.shape[-2:]
        flow_t = torch.from_numpy(flow).permute(2, 0, 1)[None].to(dev, torch.float32)
        flow_t = F.interpolate(flow_t, size=(ho, wo), mode="bilinear",
                               align_corners=False)
        flow_t[:, 0] *= wo / w
        flow_t[:, 1] *= ho / h
        ys = torch.arange(ho, device=dev, dtype=torch.float32)
        xs = torch.arange(wo, device=dev, dtype=torch.float32)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        grid_x = (xx + flow_t[0, 0] + 0.5) / wo * 2 - 1
        grid_y = (yy + flow_t[0, 1] + 0.5) / ho * 2 - 1
        grid = torch.stack((grid_x, grid_y), dim=-1)[None]
        warped = F.grid_sample(self.prev_out.float(), grid, mode="bilinear",
                               padding_mode="border", align_corners=False)
        conf_t = torch.from_numpy(conf)[None, None].to(dev, torch.float32)
        conf_t = F.interpolate(conf_t, size=(ho, wo), mode="bilinear",
                               align_corners=False)
        alpha = conf_t * self.strength
        result = (out.float() * (1 - alpha) + warped * alpha).to(dt)

        self.prev_src, self.prev_out = cur, result
        return result
