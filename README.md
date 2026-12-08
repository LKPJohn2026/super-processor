# Super Processor

[![CI](https://github.com/LKPJohn2026/super-processor/actions/workflows/ci.yml/badge.svg)](https://github.com/LKPJohn2026/super-processor/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ancient-processor)](https://pypi.org/project/ancient-processor/)

**Restore old video on your own graphics card, and approve every scene first.**

| Original, 1969 | Restored |
|:---:|:---:|
| ![The lunar module over the Moon, as in the 1969 film: purple and grainy](https://raw.githubusercontent.com/LKPJohn2026/super-processor/main/docs/images/before.jpg) | ![The same frame after restoring: neutral grey, without the grain](https://raw.githubusercontent.com/LKPJohn2026/super-processor/main/docs/images/after.jpg) |

<sub>Footage: NASA, "The Eagle Has Landed: The Flight of Apollo 11" (1969).
NASA does not endorse this project.</sub>

You give it an old film. It splits the film into scenes and shows you a short
before and after of each one. If something looks wrong, you say so in your own
words ("the moon behind is too grainy") and it tries again. The full video is rendered
only after you have approved every scene.

![The scene preview: a line to drag between the original and the restored picture, and a box to say what looks wrong](https://raw.githubusercontent.com/LKPJohn2026/super-processor/main/docs/images/scene-preview.jpg)

## How it works

1. **Choose a video.** Google's Gemini watches a small, silent copy, finds the
   scenes and suggests settings for each.
2. **Check each scene.** Drag the line between original and restored. Approve
   it, or write a note and get a new preview.
3. **Render.** Your graphics card does the work, and the original sound is
   kept.
4. **Compare the result** with the original before you keep it.

It is a web page that runs on your own computer. It is free and open source.

## What you need

- An **NVIDIA graphics card**. Without one you can look at the scenes, but not
  preview or render them.
- A **[Gemini API key](https://aistudio.google.com/apikey)** from Google. Use is
  usually within its [free tier](https://ai.google.dev/gemini-api/docs/pricing).
- **Python 3.10 or newer**.
- **[FFmpeg](https://ffmpeg.org/download.html) 6 or newer** with `ffprobe`, both
  on your PATH (Windows: `winget install Gyan.FFmpeg`; Ubuntu 24.04 or newer:
  `sudo apt install ffmpeg`).

## What leaves your computer

| Stays on your computer | Goes to Google Gemini |
|---|---|
| The full-quality video | A small silent copy (up to 960 px) |
| The sound | Still pictures from each scene, before and after restoring |
| The restored video | The notes you write |

The small copy is deleted when the render starts, or by Google after about 48
hours. Don't use footage you wouldn't want to share with Google.
[More on what is sent](https://github.com/LKPJohn2026/super-processor/blob/main/docs/details.md#what-is-sent-to-google).

## What it can't do yet

- Videos over 1080p or 30 minutes, or with a variable frame rate, are refused.
- It does not deinterlace, so captures with comb lines on movement (most VHS
  and camcorder tapes) keep them.
- It makes a picture cleaner and up to twice the size. It can't bring back
  detail that was never recorded, and the upscaler does add some fine texture
  of its own. That is why you check each scene.

## Install

**1. Make a folder for it**, with its own Python environment. Always start the
program from this folder, and activate the environment again in each new
terminal.

Linux (on Debian and Ubuntu, `sudo apt install python3-venv` first):

```bash
mkdir super-processor && cd super-processor
python3 -m venv .venv
source .venv/bin/activate
```

Windows:

```bat
mkdir super-processor
cd super-processor
py -m venv .venv
.venv\Scripts\activate
```

**2. Install the program.** It is called `ancient-processor` on PyPI; the
command is `super-processor`. On Windows, first install PyTorch with the CUDA
command from [pytorch.org](https://pytorch.org/get-started/locally/): the
PyTorch that pip picks by itself there can't use the graphics card.

```bash
python -m pip install "ancient-processor[gpu]"
```

**3. Download the upscaler's weights** (about 9 MB) into the same folder.

Linux:

```bash
mkdir -p -m 700 .dogfood .dogfood/models .dogfood/models/SPAN
curl -L -o .dogfood/models/SPAN/2xLiveActionV1_SPAN_490000.pth \
  https://github.com/jcj83429/upscaling/raw/5d8cdd2e17750b64be39ccab3a8763d91128fe15/2xLiveActionV1_SPAN/2xLiveActionV1_SPAN_490000.pth
sha256sum .dogfood/models/SPAN/2xLiveActionV1_SPAN_490000.pth
# 8b166c75831ea7f694d9058ee9c8df8148af8cc1d2b57e69e6581b15cab572f7
```

Windows: run `mkdir .dogfood\models\SPAN`,
[download the weights](https://github.com/jcj83429/upscaling/raw/5d8cdd2e17750b64be39ccab3a8763d91128fe15/2xLiveActionV1_SPAN/2xLiveActionV1_SPAN_490000.pth)
and move the file there without renaming it. The program checks the file
before it uses it.

**4. Check it:**

```bash
super-processor doctor
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

If it prints `CUDA: False`, run `python -m pip uninstall torch torchvision`,
then the CUDA command from
[pytorch.org](https://pytorch.org/get-started/locally/).

**5. Start it:**

```bash
super-processor review
```

Open the `open in your browser` address it prints. The wizard asks for your
Gemini key the first time.

## More

- [Details](https://github.com/LKPJohn2026/super-processor/blob/main/docs/details.md): exact requirements, the GPU render, speed and
  memory, testing on your own footage
- [The wizard, screen by screen](https://github.com/LKPJohn2026/super-processor/blob/main/docs/ui-wizard.md) and the
  [system design](https://github.com/LKPJohn2026/super-processor/blob/main/docs/system-design.md)
- [Contributing](https://github.com/LKPJohn2026/super-processor/blob/main/CONTRIBUTING.md) and the [changelog](https://github.com/LKPJohn2026/super-processor/blob/main/CHANGELOG.md)
- [Third-party notices](https://github.com/LKPJohn2026/super-processor/blob/main/THIRD_PARTY_NOTICES.md): the upscaler is SPAN, with
  weights by jcj83429

Found a bug, or a film it handles badly?
[Open an issue](https://github.com/LKPJohn2026/super-processor/issues).

MIT licensed.
