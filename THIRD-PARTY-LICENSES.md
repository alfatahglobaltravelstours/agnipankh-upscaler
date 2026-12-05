# Third-Party Licenses & Attribution

This repo is original code (MIT, see `LICENSE`). It builds on ideas,
patterns and models from the projects below. **No third-party source
code was copied verbatim into this repo (v0.1.0, v0.2.0)**: the upstream
repositories were cloned read-only for inspection, and every adopted
function was reimplemented here in our own code, with a comment crediting
the idea. The full license texts of the upstream projects are reproduced
below so attribution travels with the code.

## Real-ESRGAN — BSD 3-Clause

- Source: https://github.com/xinntao/Real-ESRGAN
- What we use: the pretrained weights (`RealESRGAN_x2plus.pth`,
  `RealESRGAN_x4plus.pth`, `RealESRGAN_x4plus_anime_6B.pth`,
  `realesr-animevideov3.pth`, `realesr-general-x4v3.pth`,
  `realesr-general-wdn-x4v3.pth`) downloaded at runtime from the official
  GitHub releases and SHA-256 verified; the published network designs
  (RRDBNet, SRVGGNetCompact), re-implemented in `upscaler/archs.py` with
  the same layer names so the official weights load unchanged; and the
  denoise-strength weight blend documented by the official inference script.
- License: BSD 3-Clause (allows commercial use with attribution).

```
BSD 3-Clause License

Copyright (c) 2021, Xintao Wang
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## BasicSR — Apache License 2.0

- Source: https://github.com/XPixelGroup/BasicSR
- What we use: nothing imported since v0.2.0. `upscaler/archs.py` follows
  the RRDBNet / SRVGGNetCompact layer layout that BasicSR and Real-ESRGAN
  publish, so the official checkpoints load. Credited here for that
  structure. License: Apache-2.0 (https://www.apache.org/licenses/LICENSE-2.0).

## SeedVR2 — Apache License 2.0 (optional, not bundled)

- Model: https://huggingface.co/ByteDance-Seed/SeedVR2-3B (ByteDance-Seed)
- Runner: https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler (Apache-2.0)
- What we use: `upscaler/seedvr2.py` calls that project's standalone CLI
  as a subprocess when the user installs it. No SeedVR2 code or weights
  are in this repo.

## Video2X — GNU AGPL v3.0

- Source: https://github.com/k4yt3x/video2x
- What we use: nothing vendored. The *approach* (Real-ESRGAN +
  RIFE frame interpolation in one ffmpeg pipeline, ncnn-vulkan
  binaries as the portable backend) informed `upscaler/rife.py` and
  the ncnn backend in `upscaler/realesrgan.py`.
- License: GNU Affero General Public License v3.0.

## video-use — MIT License

- Source: https://github.com/browser-use/video-use
- Copyright (c) 2026 Browser Use
- What we adopted (patterns, reimplemented — not copied):
  - `upscaler/grade.py` — preset chains + auto-grade by sampling
    frames with ffmpeg `signalstats` and emitting a bounded (±8%)
    `eq` correction.
  - `upscaler/edl.py` — EDL-driven render order: per-segment extract
    with grade + 30ms audio fades, lossless `-c copy` concat, overlays
    (PTS-shifted) then `subtitles` LAST, two-pass loudnorm
    (-14 LUFS / -1 dBTP / LRA 11), master SRT from per-source
    transcripts with ~2-word UPPERCASE chunks.
  - `upscaler/qc.py` — filmstrip + waveform QC image, RMS envelope
    from mono 16kHz PCM, word labels, silence shading.
  - `upscaler/selfeval.py` — self-eval loop: check the rendered
    output at cut boundaries, fix and re-render, max 3 loops.
- What we deliberately did NOT take: the ElevenLabs Scribe
  transcription (paid). `upscaler/subtitles.py` uses free
  faster-whisper instead.
- Full MIT text:

```
MIT License

Copyright (c) 2026 Browser Use

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## ViMax — MIT License

- Source: https://github.com/HKUDS/ViMax
- Copyright (c) 2025
- What we adopted (patterns, reimplemented — not copied):
  - `upscaler/session.py` — named projects + file-locked
    `sessions.json`, per-item checkpoints, resume-after-interrupt.
  - `upscaler/consistency.py` — reference-frame consistency
    checking (character / environment / style continuity against
    reference stills and prior frames).
  - Batch design in `batch/upscale_folder.py` — parallelizable,
    checkpointed multi-shot processing; render checkpoints.
- Full MIT text:

```
MIT License

Copyright (c) 2025

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## ButterCut — PolyForm Noncommercial 1.0.0 (IDEAS ONLY, NO CODE)

- Source: https://github.com/barefootford/buttercut
- Copyright 2025 TubeSalt LLC
- **No ButterCut code is included in this repo.** The PolyForm
  Noncommercial license forbids repackaging/hosting a fork without a
  commercial license, so we only implemented our own code *inspired by*
  its documented ideas:
  - `upscaler/library.py` — libraries/cuts organization (a `library.yaml`
    registry per media library, per-clip summaries + status).
  - `upscaler/subtitles.py` — word-level transcription as the basis
    for caption chunking (we use Whisper; ButterCut uses WhisperX).
  - `upscaler/timeline_xml.py` — XML timeline export to DaVinci
    Resolve / Premiere / Final Cut, written from scratch against the
    public FCPXML / FCP7-XML formats (single-track, frame-rounded).
- ButterCut's Commercial Output exception means videos made *with*
  ButterCut are yours; that exception does not cover redistributing
  the tool itself, which is why its code stays out of this repo.
