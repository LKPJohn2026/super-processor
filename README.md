# Super Processor

**Clean up old video on your own graphics card, one scene at a time, and nothing gets made in full until you've said yes to all of them.**

![A line sweeps across film of the lunar module over the Moon. Left of the line is the 1969 original, purple and grainy. Right of it is the restored film, neutral grey and clean.](https://raw.githubusercontent.com/LKPJohn2026/super-processor/main/docs/images/before-after.webp)

<sub>Footage: NASA, "The Eagle Has Landed: The Flight of Apollo 11" (1969).
NASA does not endorse this project.</sub>

It's free and open source, it runs on Windows and Linux, and the main things
you'll need are an NVIDIA graphics card and a Google Gemini key (the free tier
is usually plenty).
Gemini gets a small, silent copy, some stills and your notes, but the
full-quality video [never leaves your computer](#what-leaves-your-computer).

**[Install it](#install)**

[![CI](https://github.com/LKPJohn2026/super-processor/actions/workflows/ci.yml/badge.svg)](https://github.com/LKPJohn2026/super-processor/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ancient-processor)](https://pypi.org/project/ancient-processor/)

## You get the final say

1. **Drop in a video.** Google's Gemini watches a small, silent copy, splits it
   into scenes and suggests settings for each one.
2. **Look at the before and after.** If something's off, just tell it, like "the
   moon behind is too grainy", and it tries again. It's worth a proper look,
   since the upscaler sometimes adds texture of its own.
3. **Make the full video.** Your graphics card does the heavy lifting, the
   original sound stays, and you can check it against the original before you
   keep it.

![The Scenes screen: the whole film on a timeline, cut into six named scenes, with a box to ask for different cuts](https://raw.githubusercontent.com/LKPJohn2026/super-processor/main/docs/images/scenes.jpg)

## What you need

- An **NVIDIA graphics card**, because without one you can look at the scenes but
  not preview or render them.
- A **[Gemini API key](https://aistudio.google.com/apikey)** from Google, where
  you'll usually stay within the
  [free tier](https://ai.google.dev/gemini-api/docs/pricing).
- **Python 3.10 or newer**.
- **[FFmpeg](https://ffmpeg.org/download.html) 6 or newer**, with `ffprobe`, both
  on your PATH, which is `winget install Gyan.FFmpeg` on Windows or
  `sudo apt install ffmpeg` on Ubuntu 24.04 and newer.

## Install

**1. Make a folder for it**, with its own Python environment. You'll activate
that and start the program from here each time, unless you do step 5 once and
just click an icon after that.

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
`super-processor`. If you're on Windows, install PyTorch first with the CUDA
command from [pytorch.org](https://pytorch.org/get-started/locally/), because
the one pip picks by itself there can't use your graphics card.

```bash
python -m pip install "ancient-processor[gpu]"
```

**3. Check that it works:**

```bash
super-processor doctor
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

If you get `CUDA: False`, run `python -m pip uninstall torch torchvision` and
then the CUDA command from [pytorch.org](https://pytorch.org/get-started/locally/).

**4. Start it:**

```bash
super-processor review
```

It opens in its own window if you have Chrome, Edge, Brave or Vivaldi, and in
your normal browser if you don't. The first time, it asks for your Gemini key,
and your first preview downloads the upscaler (about 9 MB, checked before it's
used). When you're done, just close the terminal to stop it.

**5. If you'd like an icon**, run this once from the same folder:

```bash
super-processor shortcut
```

You'll find Super Processor in the Start Menu and on your desktop on Windows, or
in the applications menu on Linux. It still runs from this folder, so don't
delete it, and it opens a small terminal alongside that you close to stop the
program. If you change your mind, `super-processor shortcut --remove` takes the
icon away.

## What leaves your computer

| Stays on your computer | Goes to Google Gemini |
|---|---|
| The full-quality video | A small silent copy (up to 960 px) |
| The sound | Still pictures from each scene, before and after restoring |
| The restored video | The notes you write |

The small copy gets deleted when the render starts, or by Google after about 48
hours, but if there's footage you wouldn't want Google to see, don't use it
here. [Here's exactly what gets sent](https://github.com/LKPJohn2026/super-processor/blob/main/docs/details.md#what-is-sent-to-google).

## What it can't do yet

- It won't take videos over 1080p, longer than 30 minutes, or with a variable
  frame rate.
- It doesn't deinterlace, so if your video has comb lines when things move, like
  most VHS and camcorder tapes, they'll still be there.
- It can't bring back detail that was never recorded. You get a cleaner picture,
  up to twice the size, but the upscaler does make up some fine texture, which
  is why you check every scene.

## More

- [Details](https://github.com/LKPJohn2026/super-processor/blob/main/docs/details.md): exact requirements, how the
  GPU render works, speed and memory, testing on your own footage
- [The wizard, screen by screen](https://github.com/LKPJohn2026/super-processor/blob/main/docs/ui-wizard.md) and the
  [system design](https://github.com/LKPJohn2026/super-processor/blob/main/docs/system-design.md)
- [Contributing](https://github.com/LKPJohn2026/super-processor/blob/main/CONTRIBUTING.md) and the [changelog](https://github.com/LKPJohn2026/super-processor/blob/main/CHANGELOG.md)
- [Third-party notices](https://github.com/LKPJohn2026/super-processor/blob/main/THIRD_PARTY_NOTICES.md): the upscaler is SPAN, with
  weights by jcj83429

If you find a bug, or a film it makes a mess of,
[tell me about it](https://github.com/LKPJohn2026/super-processor/issues).

MIT licensed.
