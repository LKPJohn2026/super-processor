# Super Processor

**Restore old video on your own graphics card. You approve every scene before the full video is made.**

![A line sweeps across film of the lunar module over the Moon. Left of the line is the 1969 original, purple and grainy. Right of it is the restored film, neutral grey and clean.](https://raw.githubusercontent.com/LKPJohn2026/super-processor/main/docs/images/before-after.webp)

<sub>Footage: NASA, "The Eagle Has Landed: The Flight of Apollo 11" (1969).
NASA does not endorse this project.</sub>

**Free and open source, for Windows and Linux.** You need an NVIDIA graphics
card and a Google Gemini key, whose free tier is usually enough. Gemini gets a
small, silent copy, some stills and your notes; the full-quality video
[stays on your computer](#what-leaves-your-computer).

**[Install it](#install)**

[![CI](https://github.com/LKPJohn2026/super-processor/actions/workflows/ci.yml/badge.svg)](https://github.com/LKPJohn2026/super-processor/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ancient-processor)](https://pypi.org/project/ancient-processor/)

## You decide, scene by scene

1. **Drop in a video.** Google's Gemini watches a small, silent copy, splits it
   into scenes and suggests settings for each.
2. **Compare before and after.** Something off? Say it in your own words, like
   "the moon behind is too grainy", and get a new preview. The upscaler can
   add texture of its own, so nothing goes ahead without your yes.
3. **Make the full video.** Your graphics card does the work and the original
   sound is kept. Compare it with the original before you keep it.

![The Scenes screen: the whole film on a timeline, cut into six named scenes, with a box to ask for different cuts](https://raw.githubusercontent.com/LKPJohn2026/super-processor/main/docs/images/scenes.jpg)

## What you need

- An **NVIDIA graphics card**. Without one you can look at the scenes, but not
  preview or render them.
- A **[Gemini API key](https://aistudio.google.com/apikey)** from Google. Use is
  usually within its [free tier](https://ai.google.dev/gemini-api/docs/pricing).
- **Python 3.10 or newer**.
- **[FFmpeg](https://ffmpeg.org/download.html) 6 or newer** with `ffprobe`, both
  on your PATH (Windows: `winget install Gyan.FFmpeg`; Ubuntu 24.04 or newer:
  `sudo apt install ffmpeg`).

## Install

**1. Make a folder for it**, with its own Python environment. Start the
program from this folder, after activating the environment in each new
terminal, or use the shortcut from step 5.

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

**3. Check it:**

```bash
super-processor doctor
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

If it prints `CUDA: False`, run `python -m pip uninstall torch torchvision`,
then the CUDA command from
[pytorch.org](https://pytorch.org/get-started/locally/).

**4. Start it:**

```bash
super-processor review
```

It opens in its own window (in Chrome, Edge, Brave or Vivaldi, whichever you
have), or in your browser. The wizard asks for your Gemini key the first
time, and the first scene you preview downloads the upscaler (about 9 MB,
checked before use). Close the terminal to stop it.

**5. Add a shortcut** (optional), from the same folder:

```bash
super-processor shortcut
```

On Windows, Super Processor is then in the Start Menu and on the desktop; on
Linux, in the applications menu. It starts the program from this folder, with
no activating needed. A small terminal opens with it: close it to stop
Super Processor. `super-processor shortcut --remove` takes it away.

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
