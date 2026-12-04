# Push to GitHub (run these — do NOT run them inside this agent)

The repo is ready locally at `~/workspace/agnipankh-upscaler/` but has
**not** been pushed (no GitHub credentials were available to the agent).
Run the commands below from your own machine / account.

## 1. Create the repo on GitHub

- Go to https://github.com/new
- Name: `agnipankh-upscaler`
- Description: `Free open-source AI video upscaler (Real-ESRGAN + RIFE) — built for The Last Phoenix / Agnipankh`
- Public, **do not** tick "Add a README" (we already have one)
- Create repository

## 2. Push from the local folder

```bash
cd ~/workspace/agnipankh-upscaler
git init
git add -A
git commit -m "v0.1.0: Real-ESRGAN + RIFE upscaler with grading, EDL render, QC, NLE export"
git branch -M main
git remote add origin https://github.com/<your-username>/agnipankh-upscaler.git
git push -u origin main
```

(If `git init` was already run by the agent, skip it and start at `git add -A`.)

## 3. After pushing

- In `colab/Agnipankh_Upscaler.ipynb`, set `REPO_URL` to the repo URL.
- Optional: create a Hugging Face Space (Gradio SDK) and push `app.py`
  + the `upscaler/` package there.
- Optional: add repo topics: `video-upscaling`, `real-esrgan`,
  `rife`, `gradio`, `ffmpeg`, `open-source`, `film`.

## Notes

- Never commit model weights (`*.pth`), videos, or API keys — all are
  in `.gitignore` already. Weights download at runtime from the
  official Real-ESRGAN releases.
- `~/workspace/scratch-repos/` (the inspected upstream clones) is NOT
  part of this repo and must never be pushed.
