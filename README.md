# Super Processor

**Clean up old video on your own graphics card. The full video only gets made once you've said yes to every scene.**

![A line sweeps across film of the lunar module over the Moon. Left of the line is the 1969 original, purple and grainy. Right of it is the restored film, neutral grey and clean.](https://raw.githubusercontent.com/LKPJohn2026/super-processor/main/docs/images/before-after.webp)

<sub>Footage: NASA, "The Eagle Has Landed: The Flight of Apollo 11" (1969).
NASA does not endorse this project.</sub>

It's free, open source, and runs on Windows and Linux. You'll need an NVIDIA
graphics card and a Google Gemini key (the free tier is usually plenty). Gemini
gets a small, silent copy, some stills and your notes. The full-quality video
[never leaves your computer](#what-leaves-your-computer).

**[Install it](#install)**

[![CI](https://github.com/LKPJohn2026/super-processor/actions/workflows/ci.yml/badge.svg)](https://github.com/LKPJohn2026/super-processor/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ancient-processor)](https://pypi.org/project/ancient-processor/)

## You get the final say

1. **Drop in a video.** Google's Gemini watches a small, silent copy, splits it
   into scenes and suggests settings for each one.
2. **Look at the before and after.** Something off? Just tell it, like "the
   moon behind is too grainy", and it tries again. The upscaler sometimes adds
   texture of its own, so it's worth a proper look.
3. **Make the full video.** Your graphics card does the heavy lifting, and the
   original sound stays. Check it against the original before you keep it.

![The Scenes screen: the whole film on a timeline, cut into six named scenes, with a box to ask for different cuts](https://raw.githubusercontent.com/LKPJohn2026/super-processor/main/docs/images/scenes.jpg)

## What you need

- An **NVIDIA graphics card**. Without one you can still look at the scenes, but
  you can't preview or render them.
- A **[Gemini API key](https://aistudio.google.com/apikey)** from Google. You'll
  usually stay within the
  [free tier](https://ai.google.dev/gemini-api/docs/pricing).
- **Python 3.10 or newer**.
- **[FFmpeg](https://ffmpeg.org/download.html) 6 or newer**, with `ffprobe`, both
  on your PATH. On Windows that's `winget install Gyan.FFmpeg`; on Ubuntu 24.04
  or newer, `sudo apt install ffmpeg`.

## Install

**1. Make a folder for it**, with its own Python environment. You'll start the
program from here each time, after activating the environment. Or do step 5
once and just click an icon.

On Linux (Debian and Ubuntu need `sudo apt install python3-venv` first):

```bash
mkdir super-processor && cd super-processor
python3 -m venv .venv
source .venv/bin/activate
```

On Windows:

```bat
mkdir super-processor
cd super-processor
py -m venv .venv
.venv\Scripts\activate
```

**2. Install it.** On PyPI it's called `ancient-processor`, but the command is
`super-processor`. If you're on Windows, install PyTorch first, using the CUDA
command from [pytorch.org](https://pytorch.org/get-started/locally/). The one
pip picks by itself there can't use your graphics card.

```bash
python -m pip install "ancient-processor[gpu]"
```

**3. Check that it works:**

```bash
super-processor doctor
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

Got `CUDA: False`? Run `python -m pip uninstall torch torchvision`, then the
CUDA command from [pytorch.org](https://pytorch.org/get-started/locally/).

**4. Start it:**

```bash
super-processor review
```

It opens in its own window if you have Chrome, Edge, Brave or Vivaldi, and in
your normal browser if you don't. It asks for your Gemini key the first time.
Your first preview also downloads the upscaler, which is about 9 MB and gets
checked before it's used. To stop the program, close the terminal.

**5. Want an icon?** Run this once, from the same folder:

```bash
super-processor shortcut
```

On Windows you'll find Super Processor in the Start Menu and on your desktop. On
Linux it's in the applications menu. It still runs from this folder, so don't
delete it. A small terminal opens alongside; close that to stop the program.
Changed your mind? `super-processor shortcut --remove`.

## What leaves your computer

| Stays on your computer | Goes to Google Gemini |
|---|---|
| The full-quality video | A small silent copy (up to 960 px) |
| The sound | Still pictures from each scene, before and after restoring |
| The restored video | The notes you write |

The small copy gets deleted when the render starts, or by Google after about 48
hours. If you wouldn't want Google to see it, don't use it here.
[Here's exactly what gets sent](https://github.com/LKPJohn2026/super-processor/blob/main/docs/details.md#what-is-sent-to-google).

## What it can't do yet

- It won't take videos over 1080p, longer than 30 minutes, or with a variable
  frame rate.
- It doesn't deinterlace. If your video has comb lines when things move, like
  most VHS and camcorder tapes, they'll still be there.
- It can't bring back detail that was never recorded. You get a cleaner picture,
  up to twice the size, and the upscaler does make up some fine texture. That's
  why you check every scene.

## More

- [Details](https://github.com/LKPJohn2026/super-processor/blob/main/docs/details.md): exact requirements, how the
  GPU render works, speed and memory, testing on your own footage
- [The wizard, screen by screen](https://github.com/LKPJohn2026/super-processor/blob/main/docs/ui-wizard.md) and the
  [system design](https://github.com/LKPJohn2026/super-processor/blob/main/docs/system-design.md)
- [Contributing](https://github.com/LKPJohn2026/super-processor/blob/main/CONTRIBUTING.md) and the [changelog](https://github.com/LKPJohn2026/super-processor/blob/main/CHANGELOG.md)
- [Third-party notices](https://github.com/LKPJohn2026/super-processor/blob/main/THIRD_PARTY_NOTICES.md): the upscaler is SPAN, with
  weights by jcj83429

Found a bug, or a film it makes a mess of?
[Tell me about it](https://github.com/LKPJohn2026/super-processor/issues).

MIT licensed.
