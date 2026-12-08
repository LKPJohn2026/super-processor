# Localhost Wizard

This document is the screen inventory and contract for the localhost website
served by `super-processor review`. The screens are the React app in `web/`;
its build ships in the package as `super_processor/web_dist`. The steps and
their JSON view live in `wizard.py` and `gemini.py`, and `review.py` serves
the app, the `/api/*` routes and the job media.

## Entry

```bash
super-processor review
super-processor --jobs-dir .dogfood/jobs review
super-processor review JOB_ID
```

Without a job id the server starts at the introduction screen. With a job id
the printed address opens the app on that job, at the step its wizard state
was saved at. Only jobs the wizard made have that state: for any other job
`review JOB_ID` exits with status 2 and points to
`super-processor segment JOB_ID --accept` or `--note TEXT`, which accept or
redo a split made on the command line. An explicitly reopened wizard stays on
that job even if another review window changes the last active job. Choosing
“Start a new job” still leaves the reopened job intact and starts a fresh flow.

If this copy of super-processor has no built app (a source checkout that never
ran `npm run build:package` in `web/`), `/` answers with a short static page
that says how to build it or how to use the Vite dev server instead; the API
works either way.

## Live dogfood (real Gemini)

```bash
python -m pip install -e ".[dev]"
export GEMINI_API_KEY=…   # or paste on the setup screen
mkdir -p .dogfood/jobs
# Optional: use a short local clip under .dogfood/clips/
super-processor doctor
super-processor --jobs-dir .dogfood/jobs review
```

Use footage you have permission to send to Gemini. Calls consume API quota
and may incur charges. An audio-free copy of the whole video (long edge at
most 960 px, without the file's metadata such as GPS location, title or
author) is uploaded to Google's File API. It is deleted there when the render
starts, when you start a new video and when you replace the key, and Google
removes it after about 48 hours in any case. Selected stills/previews, notes,
and chat context are sent too. Replacing the key on the setup screen takes
effect at once. The
full-quality file and its audio stay local.

Walk introduction → LLM type (Gemini) → setup → pick file → sampling/proposing
→ **Segments**. Inspect the proposed ranges and content labels, send a boundary
note, then approve. For **each segment**, wait for analyzing → before/after
preview; play and seek both clips, inspect protection boxes and checks, send a
recipe note, and approve. On **Ready to render**, inspect the scale and every
segment's upscale/pass-through choice, then render → result. Send a range
note (for example "less artificial detail from 2s to 5s"), wait for the revise,
and inspect it before choosing happy. Confirm `output.mp4`, the plans, chat,
and `render_report.json` in the job directory. Reopen with `review JOB_ID` and
verify explicit resumption; also exercise a restart note that keeps chat.

Use the [acceptance matrix](acceptance.md) for mixed pass-through, repeated
revisions, audio, memory pressure, and both browser interfaces. Real GPU/Gemini/
browser evidence is pending; this walkthrough is a procedure, not a passing run.
Routine tests exclude `gemini_live`. CI has a separate live structured-output
job using `Gemini_API_Test` on main; it is not the real-footage visual acceptance
matrix. For an intentional local API check, configure a test key and run
`python -m pytest -m gemini_live --no-cov` separately.

## Local-only server

Each run makes a random token. `super-processor review` prints the address,
`wizard token: …`, and `open in your browser: http://127.0.0.1:PORT/?token=…`.
**Every** route needs the token: the app (`/` and `/assets/*`), `/api/*`, `/output.mp4`, the stills,
the previews and `/jobs/<id>/…`, for GET, HEAD and POST alike. Without it the
answer is 401 with a short note to open the printed address. Loopback has no
per-user access control, so this is what keeps another local user or program
from reading your jobs, replacing your Gemini key or starting work. A request
proves it holds the token in one of three ways:

- the `X-Wizard-Token` header (scripts, and the React shell);
- the cookie `sp_wizard_<port>`, which `GET <any path>?token=<token>` sets
  (`HttpOnly; SameSite=Strict; Path=/`) before a 303 to the same address
  without the token. A wrong token sets nothing. The cookie counts only on a
  same-origin request (or one without `Sec-Fetch-Site`), because browsers send
  cookies to every port of a host. A launch link clicked on another website
  arrives cross-site, so the Strict cookie is not sent and the answer is 401:
  open the printed address in a new tab instead;
- `?t=<token>` on a GET or HEAD of a video or still only, since `<video>` and
  `<img>` cannot send a header. The React shell adds it to the media URLs it
  builds.

On top of that, every POST and every `?run=1` request must carry the token as
the `X-Wizard-Token` header. Nothing else counts there: not the cookie a
browser sends by itself, and not a `token` form field or query value. A page
on another site cannot add a custom header without a CORS preflight, which
only the allowed origins below pass. `/api/state` returns `token` only to a
request that already proved it has it.

The app served at the wizard's own address gets its header this way: the
launch sets the cookie and redirects to `/`; the page, its script, its
stylesheet and its fonts load with the cookie (same origin); the app's first
`GET /api/state` returns the token; the app keeps it in memory and in the
tab's `sessionStorage` and sends it as the header from then on. This is safe
because the token is only ever handed to a request that already holds it (the
cookie, same-origin only), a page on another origin cannot read the answer
(CORS goes only to the allowlist), the cookie is `HttpOnly`, and the CSP below
lets only the app's own files run at that origin. After the launch request
the token is in no address the app makes: media, new-tab links and downloads
use bare paths that the cookie covers, so it stays out of `Referer`, copied
links and a download's saved source address. One trace is left: the browser
keeps the launch address `/?token=…` itself as a history entry (it is the
start of a redirect) and may suggest it when you type the wizard's address.
The token lasts until the wizard stops, so on a shared browser profile clear
that entry or restart the wizard; each start makes a new token.
Redirecting to `/#token=…` would put it back in the address bar, and writing
it into `index.html` would need an inline script, which the CSP forbids.

The browser checks stay as a second layer. The wizard answers only requests
whose `Host` is `127.0.0.1`, `localhost`, or `[::1]`. A request carrying an
`Origin` must come from the wizard itself or the Vite dev or preview server
(`:5173`, `:4173`); a page there still needs the token, so another project's
dev server gets nothing. The published React shell on GitHub Pages is not
allowed by default; to drive a local wizard from it, start the wizard with
`SUPER_PROCESSOR_ALLOWED_ORIGINS=https://lkpjohn2026.github.io`. Note that
every project page of a GitHub account shares that one `https://<user>.github.io`
origin; prefer the Vite proxy. Add other origins the same way, comma
separated; `*`, `null`, and anything that is not a plain `http(s)` origin are
ignored. A cross-site GET that would start work (for example an image tag
pointing at `/api/render?run=1`) is refused, and so is a cross-site load of a
video or still that is not signed with `?t=`.

Every response sends `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`,
`Referrer-Policy: same-origin`, `Cache-Control: no-store`,
`Cross-Origin-Resource-Policy: same-site` (`cross-origin` for media signed with
`?t=`) and this Content-Security-Policy:

```text
default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self';
img-src 'self' blob:; media-src 'self' blob:; connect-src 'self';
manifest-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self';
frame-ancestors 'none'
```

The package build (`npm run build:package`) fits it: one module script and one
stylesheet from `/assets/`, fonts as files rather than `data:` URLs
(`assetsInlineLimit: 0`), no inline script or style; React's `style` props go
through the DOM, which CSP allows. `blob:` is for the local preview of a file
picked in the browser. `npm run check:package` checks the build for anything
the CSP would block. Because of `connect-src 'self'`, the app served by a
wizard talks only to that wizard: "Change address" to another port does not
work there (use the Vite dev server for that). Asset types come from a fixed
table, not the system's, so a `.js` file is never sent as `text/plain`. Only
plain files directly in `web_dist/assets` are served; anything else is 404. A
connection that
sends or takes no byte for 60 seconds is closed (each read and write, not a
whole download), and at most 512 connections are served at once, so idle
connections cannot pin the server's threads. Bodies over 256 KiB get 413, and
a bad `Content-Length` gets 400.

Upscale runs on a single worker thread. `GET /api/render?run=1` (and
`/api/segment`, `/api/analyze`, `/api/prefetch`) start a pass when none is
running and return at once. The app polls `/api/state` (which reports `busy`)
until the step changes. Posts are refused while a pass runs. Only `/api/*`
takes a POST; any other POST path is 404.

## React shell connection and recovery

`super-processor review` binds an **ephemeral backend port** and prints its URL,
its token, and the launch address, which opens the built app served by the
wizard itself. The rest of this section is for working on the app with the
Vite dev or preview server, or the GitHub Pages shell; in a checkout without
a built app, `review` also prints a ready-made Vite line. Keep that process
running. `45143` is only the React shell's historical fallback, not a
guaranteed backend port.

To try the served app from a checkout, build it into the package and restart
`review`:

```bash
cd web
npm ci
npm run build:package   # writes ../src/super_processor/web_dist (not in git)
npm run check:package   # fails on anything the wizard's CSP would block
```

The shell takes the token from the address it is opened with (`?token=` or
`#token=`; the fragment never reaches a server), keeps it in memory and in
the tab's `sessionStorage` so a reload stays connected, removes it from the
address bar at once, and sends it as `X-Wizard-Token` on every request. Media
URLs it builds carry it as `?t=`. Without a token the shell says so and asks
for the printed address. The shell only ever talks to a wizard on this
computer: an `?api=`, a typed address or `VITE_API_ORIGIN` that is not `http(s)`
on `127.0.0.1`, `localhost` or `[::1]` is refused with a message and never
contacted. The shell also refuses to run inside another page's frame (dev and
preview send `X-Frame-Options: DENY`; the static Pages build checks in the
page).

For same-origin proxy mode, start the backend, then in `web/`:

```bash
npm ci
# Example only: replace 54321 with the port in the printed backend URL.
VITE_PROXY_TARGET=http://127.0.0.1:54321 npm run dev
# Or serve the production build locally:
npm run build
VITE_PROXY_TARGET=http://127.0.0.1:54321 npm run preview
```

Open the Vite URL with the token (`http://localhost:5173/#token=TOKEN` for
dev, `http://localhost:4173/super-processor/#token=TOKEN` for preview) without
an `api` override.
Both servers proxy `/api` (including uploads), `/output.mp4`, `/segment_stills`,
`/shot_stills`, and `/previews` to `VITE_PROXY_TARGET`. Restart Vite with the new
target if restarting the backend changes its port. `VITE_PROXY_TARGET` is read
from the environment when dev/preview starts; it is not a URL baked into the
published static app.

For a **direct connection**, paste the printed `open in your browser` address
(it carries the token) into the shell's connection form, or use
`http://localhost:5173/?api=http://127.0.0.1:54321#token=TOKEN` (preview:
`http://localhost:4173/super-processor/?api=http://127.0.0.1:54321#token=TOKEN`). A build-time
`VITE_API_ORIGIN` also selects a direct backend; omit it for proxy mode. Direct
requests use the backend's CORS allowlist above, including upload preflight
for `Content-Type`, `X-Wizard-Token`, and `X-File-Name`. Keep Vite on the allowed
ports; if it chooses another port, configure that explicit origin. HTTPS Pages
cannot reliably call an HTTP loopback backend because of browser mixed-content
and local-network restrictions; use local dev/preview instead. An origin
allowlist entry alone does not override browser security restrictions.

Long-pass start requests and state polls have a 10-second timeout including
response-body reads. Network failures, timeouts, HTTP 408/429 and 5xx responses
retry at most three times, after 0.5, 1 and 2 seconds. Successful requests reset
the retry budget; authentication, malformed states and other permanent failures
do not retry automatically. State polls never restart work. The backend's
step/worker-lock checks make retrying a start request safe.

After retries are exhausted, progress updates stop and the UI explains that
server work may still be running. **Retry connection** first reloads current
state and its token, then resumes polling if necessary; **Disconnect** lets you
choose a new printed URL. Neither action cancels server work. Shared operations
are keyed by backend origin (including port) and route. Effect cleanup detaches
its progress subscriber without killing work; re-subscription receives the
latest progress. Tokens are also origin-scoped, so a delayed response from one
connection cannot replace another server's token.

`cd web && npm test` runs Node's built-in test runner with the existing
TypeScript/Vite dependencies (Node 22.12+ recommended). It covers actual dev and
preview proxy forwarding, range headers, upload token isolation, effect-style
re-subscriptions, retry exhaustion/recovery, and header/body timeouts without
paid APIs, GPUs or browsers. This is **not browser end-to-end acceptance**:
a real-browser upload/playback/seeking/progress/recovery walkthrough remains a
separate check. `npm run a11y` additionally requires an already-installed
Playwright Chromium and a built app; do not infer browser availability from
Playwright's npm package alone.

## Range revise and re-encoding

The upscaled picture is encoded once into H.264 delivery settings:
`h264_nvenc` preset `p5`, tune `hq`, CQ 17, High profile when a cached
one-frame test encode shows NVENC works on this machine, otherwise libx264
preset `faster`, CRF 16. Both force an IDR frame every second and use no
B-frames, and every part of a job uses the same encoder so parts join by
stream copy. A sidecar `output.mp4.delivery.json` records the encoder
actually used (`codec`), its quality setting, and `version: 4`. A result
note re-upscales its range widened out to the nearest keyframes, and the head
and tail are stream-copied for a single-recipe revision. A note that changes
scale or crosses multiple stored recipe spans re-renders the whole clip from
the source. Each span keeps its look, protected regions, and
upscale/pass-through choice; only the requested strength and scale are
retuned. The upscaled frames are piped straight into the delivery encode,
with no lossless intermediate file. An output whose marker is from an
earlier version or names the other encoder is re-encoded once into the
current settings before a revise splices into it, so one file never mixes
encoders. An output that version 3 or older made from an HD, full-range or RGB
source is rendered again in full instead (see
[Colour labels](system-design.md#colour-labels)).

NVENC replaced x264 on machines that have it because the x264 encode was
about half the CPU of a render, which ran the CPU to 95 C on a 20-minute
film. Against a lossless 2880x2160 reference (200 frames), `h264_nvenc` CQ 17
gave 81.8 MB, 44.29 dB PSNR and SSIM 0.98588 with almost no CPU; x264
`faster` CRF 16 gave 88.7 MB, 44.44 dB and 0.98655 for about 48
CPU-seconds.

## Strength

`strength` (0.0–1.0) is how much of SPAN's fine detail reaches the
output. Shapes, colour, and layout always come from a lanczos upscale of the
(cleaned) source: the blend splits both pictures at a Gaussian blur of 1.5
source pixels and keeps the source's coarse layer, so the result is
`base + strength × (detail(SPAN) − detail(base))`. For upscaled spans the
blend runs on the GPU next to SPAN; a pass-through span is that formula at
strength 0, the lanczos base alone, encoded in one pass from the source. At 0.0 the output is a plain upscale with nothing
invented; at 1.0 it is the source's structure with all of SPAN's fine detail.
SPAN can sharpen what is there but cannot move,
reshape, or recolour it. It has no settings of its own. A note such as "less artificial detail
from 2s to 5s" lowers strength for that range only.

### Protected regions

Before the first segment is planned, every segment whose contents include
faces, hands, or text gets three stills (10%, 50%, 90% through it), and Gemini boxes them
so one box covers the thing's whole path. Boxes are padded by 3% of the
frame. Inside a box, the SPAN detail share is held to 0.3 for faces and hands
and 0.15 for text (or the shot's strength, if lower), and it rises back to
the shot's strength over a 3% feather outside the box, so there is no seam.
The segment preview draws the boxes over both previews. A segment that
contains faces, hands, or text is held to 0.6 as a whole whenever any of those
flagged content kinds lacks a valid matching box. A face box alone does not
remove fallback protection for unboxed text. Boxes are per segment, not tracked
frame by frame.

## Input limits

The pick step probes the file and refuses it before a job is created when
the video is larger than 1080p (long edge over 1920 or short edge over 1080,
so portrait 1080x1920 is allowed) or longer than 30 minutes. A file with no
video stream, or no readable resolution or duration, is refused too.

Restoration currently supports only verified constant frame rate (CFR). After
the basic limits pass, the pick step decodes the complete first video stream
on the CPU and checks its presentation timestamps and final frame duration
against the renderer's constant-rate clock. Equal `avg_frame_rate` and
`r_frame_rate` values, or `is_vfr: false`, do not bypass this check. Timestamp
rounding consistent with a uniform rational clock is allowed; nonuniform,
missing, nonmonotonic, or incompatible timing is refused before creating a job.
The error identifies VFR/unsupported timing and explains that external CFR
conversion may change frames/timing. The wizard does not normalize the source.

Shared restoration and preview entry points enforce the same check for resumed
jobs and direct callers, before GPU work or replacing an output. Successful
checks are cached only in memory, keyed by file identity, size, and modification
metadata; changed files and a restarted process are checked again. Internal
work clips do not repeatedly decode the whole original file for this guard.

## Serving output

`/output.mp4` and files under `previews/` are streamed in 1 MiB chunks with
single-range support (`206 Partial Content`, `416` for an unsatisfiable
range, `HEAD`), so players can seek without the server loading the file into
memory. Responses carry `Cache-Control: no-store` because a revise rewrites
`output.mp4` in place. `no-store` alone is not enough: a browser's media layer
can reuse what it buffered for an unchanged URL, so both shells get the result as
`/output.mp4?v=<modification time>`, and a revise changes the URL. The final mux
uses `-movflags +faststart`.

The Result compares the original with the restored video in the same viewer as
the scene previews. `/jobs/<id>/original.mp4` is the source file itself when
every browser can play it (8-bit 4:2:0 H.264 in MP4 or MOV, starting at 0), and
otherwise `gemini_upload.mp4`, the small copy with the same frames; the page
says when it is the copy. It is the only route that serves a file from outside
the job's folder, and the job's id, not the request, picks that file.

## Frame alignment

The same-frame/timing contract applies to supported CFR inputs; arbitrary VFR
preservation is not implemented. The admission check above prevents the
constant-rate shot and part arithmetic from silently changing a VFR timeline.

Range revises and part joins cut by time, so each upscaled clip must hold
exactly the frames it was given, at the source rate. SPAN works frame by
frame, so nothing is padded and no frames are added, and the streaming
upscale counts what reaches the encoder. A decoder up to 8 frames (or 2%)
short repeats the last frame, extra frames are dropped, and the encode is
stamped at the source rate. A larger shortfall, or no frames at all, stops
the job rather than splice a misaligned picture. A splice that would change the output's total
frame count is refused and the previous `output.mp4` is kept.

## Screen inventory

Every screen is drawn by the web app at `GET /` from `GET /api/state`; the
Route column names the JSON API call that moves the step on. Only `/api/*`
takes a POST, and the old form paths (`/llm`, `/setup`, `/render` and the
rest) return 404.

| Step | Route | Purpose |
|---|---|---|
| Introduction | `POST /api/intro` (state `intro`) | Brand hero |
| LLM type | `POST /api/llm` (state `llm_choice`) | A: no local LLM → Gemini; B: have local LLM → stub |
| Local LLM stub | `POST /api/local-llm` (state `local_llm_stub`) | Deferred placeholder; route back to Gemini setup |
| Gemini setup | `POST /api/setup` | Numbered Google AI Studio steps + paste key. The key is saved to `credentials.json` in the user's config folder (mode 0600) and used on every later run; the screen says where the key in use comes from (`GEMINI_API_KEY`, the file, or an older keyring entry) |
| Pick file | `POST /api/browse`, `POST /api/upload`, `POST /api/pick` | "Choose a file…" opens the desktop's own file dialog on the wizard's machine (zenity through the XDG portal, then kdialog; `osascript` on macOS, PowerShell on Windows) and picks the real path. A file dropped on the page is uploaded: the body is the file, `X-File-Name` its name, `X-Wizard-Token` the token; it is streamed to `<jobs>/uploads/` (video extensions only, at most 32 GiB) and removed again if the pick refuses it. Uploads are saved readable by the user only (0600 in a 0700 `uploads/`). Typing a path is under "Type a path instead". Real video files only (a playlist or concat script, even one named `.mp4`, is refused with "… is a playlist or a list of other files, not a video file"). Verified CFR, up to 1080p and 30 minutes |
| Go back | `POST /api/goto` with `to=setup`, `file`, or `segments` | Setup, File, and Segments in the step rail are links when they can be reached, and each of those screens has a back link. Nothing is deleted: going back to the segments keeps the approved segments and previews, and approving them again carries on at the same segment. `/api/state` returns `navigation` |
| Finding segments | `GET /api/segment?run=1` | States `sampling` then `proposing`: FFmpeg saves the still grid and a silent copy, which is uploaded to Gemini; Gemini watches it and proposes segments and the output scale (from the stills if the video cannot be used) |
| Segments | `POST /api/segments` | `action=approve`, or `action=note` with `note` to propose again |
| Analyzing | `GET /api/analyze?run=1` | The current segment only: Gemini proposes its settings, a short preview renders, Gemini checks it |
| Segment preview | `POST /api/preview` | `action=approve` moves to the next segment; `action=redo` with `note` (and `resample=1` for a new window) redoes this one; `action=upscale` with `on=0` or `on=1` overrides Gemini's upscale choice for this segment, which later proposals keep |
| Ready to render | `POST /api/ready` | Starts at Gemini's scale and shows its reason. Choose the upscale: `scale=2` ("Upscale 2× · SPAN on the GPU") or `scale=1` ("Don't upscale": same size, clean-up and finishing only, no upscaling); both are offered for every source. `action=render` starts the full render from every approved segment |
| Upscaling | `GET /api/render?run=1` | SPAN 2x upscale and strength blend on the GPU; FFmpeg trims, splices, and encodes H.264 (`h264_nvenc`, or `libx264` without it) |
| Result | `POST /api/result` | Play output; happy, a note that retunes a time range, or a note with `restart=1` that starts over from the segments |
| Done | `GET /api/state` (state `done`) | Confirmation |
| New video | `POST /api/new` | From Done or Result: back to pick (or setup without a key); the old job stays on disk |

## State machine

```text
intro → llm_choice ┬─ gemini → setup → pick_file → sampling → proposing → segments ─┐
                   └─ local  → local_llm_stub → setup ─┘          ▲             │      │
                                                                  └── note ─────┘      │ approve
                                                                                       ▼
          ┌──────────────── note (redo this segment) ──────────────┐            analyzing
          ▼                                                         │                │
      analyzing ──→ preview_segment ── approve, more segments ──→ analyzing          │
                         │                                                           │
                         └── approve, last segment → ready_to_render → rendering → result ─┬─ happy → done
                                                                          ▲                 │
                                                                          └──── note ───────┘
```

`segment_index` in `wizard_state.json` is the segment being analyzed or
previewed. A result note sent with `restart=1` ("Start over from the
segments") goes back to `sampling`: the segments, plans, previews, output, and
their work folders are deleted, `gemini_chat.json` is kept, and the note is
added to it, so every later Gemini call sees what the editor did not like. Sampling and proposing run in one worker; a note on the segments
goes back to `proposing` with the stills already saved.

Persisted in the job directory as `wizard_state.json` (step, job id, last
error, segment index, and the running worker's progress) and
`gemini_chat.json`. If sampling or proposing fails (FFmpeg cannot read the
file), the job is marked failed and the wizard returns to `pick_file`. If
Gemini cannot propose segments, the whole video is one segment and the
segments screen says why. If a segment's preview fails (usually no GPU), the
wizard goes back to `segments` with the error; approving again resumes at the
same segment. If Gemini cannot plan or check a segment, its recipe comes from
the measurements, the check is skipped, and the preview says so. If the first
upscale fails, the job is marked failed and the wizard returns to
`pick_file` with the error; a failed revise stays on `result` with the
previous output. "Start a new video" on Done or Result goes back to
`pick_file`.

A state saved on a step of an older flow loads as `pick_file` with a message
asking for the file again: the shot flow (`finding_shots`, `shots`,
`planning`, `looks`) and the split / enhance flow (`overview`,
`choose_split`, `enhance`, and `analyzing` in a state file older than
schema 3).

### Progress

While a worker runs, `/api/state` returns `progress`:

```json
{"phase": "rendering", "pct": 46, "message": "Upscaling on the GPU: 49% of the work",
 "overall": 67, "eta_s": 312.5, "elapsed_s": 288.0, "updated_at": 1762970000.0}
```

- `pct` is the running step's own percentage. While segmenting, saving the
  stills is 2–25%, the copy and upload for Gemini 25–75%, and Gemini's reply
  the rest. While analyzing, it marks milestones (faces boxed, Gemini asked,
  previews rendered, previews checked); if the upload has to be made again,
  its copy and upload take 20–30%. During the full render it runs from
  5% to 90% with "Upscaling on the GPU: N% of the work"; the seam check is
  the last 10%.
- `overall` places that in the whole job: segmenting 0–8%, the previews
  8–38% split evenly per segment, the render 38–100%. A render started from a
  result note counts 0–100% on its own.
- `eta_s` is the seconds left in the running step's measurable task (saving
  stills, the copy, the upload, the render), or `null` while Gemini is
  thinking or too little has been measured (under 0.5% or 3 s). The time
  before the task's first report, such as loading SPAN, is ignored. The
  rate is the average of the task's own average rate and a recent, smoothed
  one (`progress.py`, `StepClock`).
- `elapsed_s` is the time since the worker step began; `updated_at` is when
  the worker last saved. Between saves, `/api/state` counts `eta_s` down and
  `elapsed_s` up by the age of the save.

The render's work is weighted: a frame SPAN upscales counts 1, a plain
resize frame less (`PLAIN_FRAME_COST`). An upscaled part counts the frames
its writer has handed to the delivery encoder, out of the source's frames,
since the upscale and the encode run at once; a plain resize and its encode
get half each. A part that skips the upscale does not make the time left
jump.

Both shells show a bar for the whole job, "N% of the job", and "This step:
pct · message · about X left" (or "X so far" while there is no estimate). The
React shell counts the time down each second between polls. `progress` is
`null` when nothing runs.

## LLM choice (sketch paths)

- **A — I don’t have a local LLM** → Gemini setup (Google AI Studio key).
- **B — I have a local LLM** → deferred stub screen (steps placeholder). The
  only action is “Use Gemini instead”, which continues to Gemini setup.
  No local inference is wired in this release.

## Segments (loop 1)

Gemini watches the video. FFmpeg writes `gemini_upload.mp4` in the job
folder: the first video stream only, no audio, no metadata or chapters, the
long edge shrunk to at most 960 pixels with even dimensions, `libx264`
veryfast CRF 28, at the source's frame rate. It is uploaded to the Gemini
File API with a resumable upload. The wizard deletes it there when the
render starts (going back to the scenes uploads it again), on a new video,
and when the key is replaced; Google deletes uploads after about 48 hours
in any case. `gemini_video.json`
records the upload and the wizard reuses it while it has at least an hour
left, uploading again for a job resumed later. Gemini samples it at 1 frame a second: the segment
request gets the whole video, and each segment's settings request gets that
segment's stretch (`startOffset`/`endOffset`) with one full-size still. A
request with the video waits up to 300 s; a busy model (HTTP 500 or 503) is
skipped at once rather than retried, and a timeout ends the model failover, since every
model would read the same video.

FFmpeg also saves a 480-pixel-wide still about every second into
`segment_stills/t_<ms>.jpg`, always the first frame and one 0.1 s before the
end, and never more than 120: a longer clip keeps the even spacing and gets
fewer stills a second. The Segments screen shows them. If the copy or upload
fails, or the client has no File API, Gemini sees every still with its time
instead, and the Segments screen says "Gemini saw stills instead of the
video: <reason>" (`segments.video_problem` in `/api/state`). A failed upload
is not tried again for that job. A segment request that fails with the video is
asked again with the stills, and the upload is kept for later requests.

Either way, Gemini proposes as few segments as the restoration needs, at most
10, each at least 3 s long, cut where the photographic context changes (place,
light, camera, subject distance, image quality), each with a label and what it
contains from `faces`, `hands`, `text`, `fine_pattern`.

The reply is repaired to cover the clip exactly once: spans are clipped to
the clip and sorted; a gap is split down the middle; on an overlap the later
segment starts where it said; and a span inside another adds no cut. Then,
while there are more than 10 segments or one is shorter than 3 s, the
shortest is merged into its shorter neighbour; the merged segment keeps the
longer one's label and what both contain, so faces and text stay protected.
A clip under 3 s is one segment. A note ("cut where we walk outside")
sends the segments back to Gemini with the note and the earlier exchange.

Approving measures each segment in its own short pass at 2 frames a second,
as the shot flow did, so filters that average over everything they have seen
(`blockdetect`) do not mix segments. Measurements are medians:

| Metric | From | Hint when |
|---|---|---|
| `blockiness` | `blockdetect` | ≥ 18 → `blocky` |
| `blur` | `blurdetect` | ≥ 6 → `soft` |
| `noise` | RMS difference from a spatially denoised copy (`hqdn3d` + `psnr`) | ≥ 2 → `noisy` |
| `brightness` | `signalstats` YAVG / 255 | < 0.25 → `dark`, > 0.75 → `overexposed` |
| `contrast` | `signalstats` (YHIGH − YLOW) / 255 | < 0.35 → `flat` |

The hints go to Gemini with each segment's still when it is planned.

## Segment previews (loop 2)

Segments are planned one at a time, in order. Each gets a recipe: a SPAN
`strength`, a look (the bounded clean-up and finishing settings in
`look.py`), and `use_upscale`. Gemini sets `use_upscale: false` where
the upscaler would only harm (footage already clean and sharp, or fine texture
it would sharpen into noise); that segment is then resized with lanczos and
keeps its look. The whole video shares one scale, which Gemini chooses while
it proposes segments: `scale` 1 ("Don't upscale") or 2, with a
`scale_reason`. Both are offered for every source the wizard accepts (up to
1080p; SPAN takes 1440×1080 to 2880×2160 in about 4–9 GB). Without a valid
choice the plan starts at 2×. Previews render at the plan's scale, and a 1×
plan never runs SPAN for its previews. The Segments screen shows Gemini's
choice and reason, and the Ready screen shows the reason while that choice
stands. The editor can still change the scale there.
Faces, hands, and text are boxed and held down inside the boxes (see Protected
regions); a segment that contains them without boxes is capped at 0.6 as a
whole.

The preview is up to 3 s of the segment, rendered with its recipe, plus the
same seconds of the source. The window starts at a random point inside the
segment, seeded by job, segment, and preview count, and is kept when the
segment is redone, so a note is judged on the same seconds; tick "Preview a
different part" (`resample=1`) to pick a new one. Gemini compares a still from
the before/after pair for `identity_change`, `bad_anatomy`, `garbled_text`,
`waxy_skin`, `oversharpened`, `halos`, `fake_texture`, `color_shift`,
`too_soft`, and `flicker`. A segment that fails comes back with corrected
settings and its preview is redone once (no second check). The preview screen
shows both clips, the settings that differ from neutral, Gemini's reason, the
check result, and the measured shimmer.

### Shimmer

A still cannot show texture that crawls, so each preview is also measured
(`stability.py`). For the restored clip and for the source scaled to the same
size, take the fine-detail layer (a frame minus a Gaussian blur of 1.5 source
pixels) and measure how much detail there is and how much it changes from one
frame to the next. The shimmer index is the restored clip's change-to-detail
ratio over the source's, so camera and subject motion, which move both,
cancel out. About 1 means the texture is as stable as the footage; a static
added texture scores lower. Above 1.6 the preview fails as `flicker`
whatever Gemini said, its strength drops by 0.15, and the preview is redone.
Gemini also sees the number. A clip with almost no fine detail is not judged.

### Seams

After a full render, seam candidates come from the same coalesced,
source-frame-snapped parts as the renderer. Adjacent segments with equal
scale, strength, look, protected regions, and `use_upscale` render as one
part; changing the upscale toggle creates a part boundary too. Each part
streams through SPAN and the encoder in one pass, so a part has no internal
joins however long it is. A range revision checks the renderer's actual,
outward-keyframe-expanded splice edges, not the raw requested edges or
hypothetical joins in the untouched head and tail. Those edges are captured
before the pending revision is cleared. A pending request that instead
triggers a full render, including a revise of an output from 3.7.0 or
earlier, uses the full timeline.

Out-of-memory retries shrink only the GPU batch, so they add no joins.
Synthetic CPU-only tests establish boundary mechanics and visible-jump detection, not
quality calibration on real footage. Shimmer and seam thresholds are unchanged.

After each render, a 1 s window around each candidate more than 0.5 s from
either end is read from the output and the source at 320 pixels wide. The largest
frame-to-frame jump in the output's window, relative to its median, is
compared with the source's at the same frame; a jump at least 2.5× what the
source does there (and at least 2 grey levels) is a seam. The Result screen
lists them with a ready-made note ("smooth 0:15 to 0:17"); that revise
re-renders the range in one pass, and the next render checks its new edges.
The check never fails a render; if it cannot run, the Result screen says so.

A note on a segment ("skin looks waxy") sends that segment back: Gemini
re-plans it with the note and its current settings, and it gets a new preview
and check. The note's own words also set the segment's DPIR level, which
Gemini cannot change: "more denoise", "still noisy", or "too grainy" raise
it by one (up to 3), "less denoise" lowers it, and "no DPIR" turns it off
(see `dpir.note_level`). The preview's "What this scene gets" then shows
"Strong denoise (DPIR)" in place of the look's denoise. A result note does
the same for the segments in its range. Preview files carry a revision number (`shot_002_r3_after.mp4`), so
a browser never shows an older one. When the last segment is approved, the
ready screen lists every segment's settings; rendering writes one upscale span
per segment with its scale, strength, look, and `use_upscale`.

Without Gemini, recipes come from the measurements: deblock for `blocky`,
denoise for `noisy`, a lift for `dark`, contrast for `flat`, and slightly
lower strength where there was damage to clean.

## Gemini schema

The segments:

```json
{"segments": [{"start_s": 0, "end_s": 14.5, "label": "night street, neon sign", "contains": ["text"]}], "scale": 2, "scale_reason": "Small web video; 2x adds detail without inventing much."}
```

A recipe for the current segment (the scale is the one already chosen):

```json
{"scale": 2, "shots": [{"index": 0, "strength": 0.4, "use_upscale": true, "look": {"deblock": 0.3, "denoise": 0.2, "contrast": 1.05, "brightness": 0, "saturation": 1, "gamma": 1, "grain": 0}, "reason": "Blocky street at night; clean before upscaling."}]}
```

A preview check, with corrected settings for a failed shot:

```json
{"shots": [{"index": 0, "ok": false, "problems": ["waxy_skin"], "note": "Cheeks look plastic.", "strength": 0.3, "look": {"...": 0}}]}
```

Out-of-range numbers are clamped and unknown names dropped.

A result note becomes a range and knobs.

```json
{"start_s": 2.0, "end_s": 5.0, "scale": 2, "strength": 0.3}
```

`scale` must be one the Ready screen offers (1 or 2) and `strength`
0–1; the range is clamped to the file. The size changes only when the note
names a multiple as a request ("go back to 2x", or "2x" alone).
Code holds that whatever Gemini replies: any other note keeps the current
scale, even "make it bigger", and if Gemini answered a different scale the
Result screen says so and how to ask. A named size that is not offered (such
as 4x, removed with FlashVSR) is refused before anything runs. A note on a
"Don't upscale" render that names
no size is refused too, since strength does not apply without the upscale. If a
scale change fails to render, the plan goes back to what `output.mp4` holds. A
scale change re-renders the whole clip (see Range revise above).

## Multi-turn chat

Calls use `models.generateContent`, not the Interactions API. The server
does not keep the thread. Each request resends `systemInstruction`,
`generationConfig`, and every stored turn as `contents` (`user` then
`model`). A model switch repeats that same body against the next model
name in the URL.

`gemini_chat.json` stores ordered turns:

```json
{
  "version": 1,
  "turns": [
    {"role": "user", "text": "…"},
    {"role": "model", "text": "…", "structured": { }}
  ]
}
```

## Job files

| File | Meaning |
|---|---|
| `manifest.json` | Job id, source, state |
| `wizard_state.json` | Wizard step, job id, last error, segment index, the running worker's progress |
| `gemini_chat.json` | Every Gemini exchange of the job, replayed on each call |
| `gemini_upload.mp4` | The audio-free copy Gemini watches (long edge at most 960 px) |
| `gemini_video.json` | The File API upload (name, URI, expiry) reused while it lives, or why the video could not be used |
| `segment_stills/` | The still grid, `t_<ms>.jpg` |
| `segments.json` | Proposed segments (schema 2, `kind: "wizard"`), Gemini's `scale` and `scale_reason`, whether they are approved, and the editor's last note |
| `shots.json` | Approved segments as the planner's shots: ranges, measurements, contents, boxes, still names |
| `shot_stills/` | One JPEG per segment, served at `/shot_stills/<name>.jpg` |
| `shot_plan.json` | Per-segment recipe, `use_upscale`, preview window, reason, check result, preview revision, pending editor note |
| `previews/` | `shot_NNN_rN_before/after.mp4` and check stills, served at `/previews/<name>` |
| `upscale_plan.json` | Spans (one per approved segment) with scale, strength, look, and `use_upscale`, plus the pending revise |
| `upscale_plan_before_note.json` | The plan a result note replaced, kept until its render succeeds and restored if it fails |
| `output.mp4` | Current result |
| `render_report.json` | Seam check of the latest render: times checked and seams found |
| `output.mp4.delivery.json` | Encode settings marker for keyframe splices |
| `range_work/` | Work clips for range revises (the upscale itself streams and writes no work files) |

## UI presentation

The React app in `web/` is the wizard's only interface; the server-rendered
HTML pages it replaced are gone. `super-processor review` serves the build
that ships in the package. GitHub Pages serves the same app as a static
preview of the steps. When a local wizard is reachable (its own address, a
Vite proxy, or `?api=http://127.0.0.1:<port>`), the app drives every step,
from introduction through the segments and their previews to the result, and
shows worker progress. Pages itself cannot run the GPU.

## CI coverage

`tests/test_wizard_full_flow.py` drives the actual localhost `WizardServer`
over its JSON API, as the app does: introduction → LLM choice → setup → pick → sampling/proposing →
segments approval → analyzing → segment before/after preview and check →
preview approval → ready to render → render → result note → range revise →
done. It uses synthetic CFR video with audio and real local FFmpeg operations,
but `FakeUpscaleEngine` and a fake Gemini transport for segment proposals,
recipes, preview checks, and the result-note range/scale/strength. It also tests
the local-LLM stub returning to Gemini setup. It does not prove real model
quality, GPU memory behavior, or browser playback.

Routine Python CI excludes live Gemini tests; the separate live API job checks
structured output, not the full visual dogfood flow. Frontend Node regressions
and the production build are separate offline checks (see connection and
recovery above). CI runs these frontend checks in a dedicated job and requires
that job before packaging. Local passing results are recorded in the
[acceptance record](acceptance.md); remote CI outcomes still need verification.
Do not treat local frontend checks as a recorded final CI pass.

## Non-goals

- Real local LLM inference (stub only)
- Vertical social export as default
- Classical CV diagnosis inside the wizard
- Running the GPU upscale from GitHub Pages
