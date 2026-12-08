# Lecture Notes App

Schedule lecture recordings, transcribe speech with local Whisper, and turn the results into organized study notes. Optional AI-assisted workflows support speaker-aware Q&A, corrections, and review materials.

## Quick navigation

- [Start a recording](#starting-notes-from-diagnostics)
- [Install and run the app](#one-time-setup)
- [Recover an interrupted session](#recovering-a-crashedinterrupted-session)
- [Improve transcription accuracy](#improving-accuracy)
- [Save battery during long lectures](#max-power-saving-battery)

## Starting Notes from diagnostics

Open the dashboard's **Diagnostics** page and click **Start Notes**. It opens the
existing recorder startup window. Press Enter there to record the scheduled class with the
same audio source and formatting as last time (see "One key to start" below). Recording
is kept from the moment the window opens, and transcription begins after the normal
preflight checks. Diagnostics shows "Notes window open" during startup, then live session
status once capture starts. Use **Save now** and **Stop recording** there as usual.

The Start button is disabled while a recorder process is open, including a recorder
launched outside the dashboard. Closing that window makes Start available again.
The dashboard reports launch/command errors rather than silently ignoring them.
The dashboard and recorder remain separate processes, so restarting or closing the
dashboard does not stop a recording. Restart the dashboard after installing this update.

While the action menu is open, the recorder prepares its transcription imports in the
background. Choosing Record reuses that preparation, then runs the normal preflight
checks and loads the model weights. All four menu actions remain available. Explicit
commands such as `--list` and `--dashboard` skip this preparation. These changes work with the existing Python 3.13
environment; an interpreter upgrade is not required.

**Recording starts when the window opens.** The recorder begins capturing the microphone and
system audio as soon as its menu appears, and holds that audio in memory (the newest 10
minutes at most). When you choose Record and an audio source, everything held for that
source goes into the lecture's recording and is transcribed with the rest, with no gap; the
other source is dropped. Choosing the study guide, flashcards or the dashboard discards all
of it, and none is written to disk. Because that audio already exists, the audio check uses
its last 3 seconds instead of waiting for 3 more.

Each launch adds a line to `state/startup_timings.jsonl`: how long the model load and audio
check took, which transcription runtime loaded, and how much RAM was free. A normal launch is
ready 3-7 seconds after Record is chosen; when one is slow, that line says which part.

**One key to start.** The menu's first line says what Enter will record with, for example
`1. Record a lecture (default) - microphone, auto formatting (as last time)`. Pressing Enter
uses those settings without asking the audio-source and formatting questions again. Option
6 changes them and returns to the menu. Before anything has been saved, the settings of the
last recording count as "last time". `--source` and `--formatting` still override them, for
that launch only. They are kept in `state/recorder_choices.json`; deleting it just brings
the two questions back once.

The remembered audio source is not reused blindly. Both sources have been listening since the
window opened, so if the one used last time has been silent for the last 3 seconds (or has
sent nothing at all) while the other has sound, the recorder asks which to record instead, and
Enter is not accepted as an answer there. Enter pressed within 2.5 seconds of the window
opening waits until then, so there is audio to judge.

**The model loads during the menu when a class is on.** When the schedule says a class is
in session, starts within 10 minutes, or ended under 10 minutes ago, the transcription model
starts loading as soon as the window opens, and the menu says so. By the time Enter is
pressed it is ready or nearly ready: in a real launch the load took 10.9 s, and the wait after
pressing Enter was 4.8 s. Choosing options 2-4 frees the model again (once a load in progress
finishes); the process keeps about 300 MB of GPU memory for the CUDA context until it exits.
It doesn't load early while another window is recording, and outside class times nothing
changes: the model loads after Record is chosen. The timing line and
`state/startup_timings.jsonl` show `model_load_at_menu` when this happened.

If the model can't load because RAM or GPU memory is short for a moment, the startup check
tries again twice, 5 seconds apart, before giving up. (Before this, that retry never ran.)

For a model startup measurement without opening the microphone, stop any live recording
and run `python tools/recorder_startup_benchmark.py --menu-seconds 3`. It reports time to
the menu and the model load wait after choosing Record, with RAM and timeout limits.

## Correcting a lecture

Open **Corrections** in the dashboard, or **Correct this lecture** in Recordings.

1. Choose a recording. Click a transcript segment to seek the audio, then press Play.
2. Edit the transcript text. Optionally enter a corrected technical term to remember
   in that class's glossary, then select **Save transcript correction**.
3. Choose the precise note section to update. Check the transcript segments that
   support it; use the filter to find relevant passages in a long recording.
4. Select a regeneration method and generate a preview. Local mode is the default;
   Claude mode sends only the selected section and excerpt to the CLI/API. The
   no-model option produces lossless transcript bullets. The preview identifies
   which method actually succeeded.
5. Review the before/after text, edit the proposed content if needed, and select
   **Apply this section only**. Other sections remain unchanged. Keep the original
   section heading when editing the preview.

Corrections are stored in `state/<recording>_corrections.json`; original audio,
raw text, and timed segments remain intact. Search and recovery use reviewed
wording. Notes, glossary changes, and correction replacements preserve revisions.
The existing revision restoration command can restore the prior notes file.

Legacy recordings without precise timing still support text correction and
whole-recording playback. Legacy notes without recording markers require you to
choose their section manually. Finish recording a class before editing its notes.
Concurrent edits are checked when saving and when applying previews; reload after
a conflict. Unsaved transcript edits have a **Discard edit** control.

Restart the dashboard server after updating to load the new API routes. Generation
runs in the background; previews expire after one hour or a dashboard restart.

## Lessons: narrated TL;DR slideshows

Open **Lessons** in the dashboard, pick a class and a range of lecture dates (or a quick
range like "Last lecture" / "Past week"), choose a narrator voice and select **Build
lesson**. A lesson takes a few minutes to build in the background and then replays
instantly from **Your lessons**.

- **What it teaches**: the notes in that date range decide what's covered - everything
  testable in them is taught - but the explanations go well beyond them: plain-language
  re-explanations, analogies, worked examples, context and common mistakes, written by
  the model chosen below. The notes come from speech transcription: a mis-heard word is
  quietly taught as the intended one. What the professor actually said is taught as said,
  everywhere on the slide, since that's what the exam expects, even where it's wrong. A
  clear mistake gets a **Heads up** on its slide saying the professor's version is the one for
  this exam and what the accepted answer is elsewhere; those come before heads-ups about
  common mix-ups (at most 6 a lesson; 4 was too few for a lecture with about 7 mistakes).
  Lessons end with a recap and quick check questions (answers hidden until you reveal them). A reply with fewer than 3 usable slides is treated
  as cut short: the model is asked once more, and the build fails rather than save it
  (changed 2026-12-08, after a model comparison showed GPT models quietly swapping in the
  textbook version, Claude models repeating mistakes unflagged, and Opus once returning one
  slide).
- **Study material** (optional, up to 120,000 characters): paste review questions with their
  answers (Kahoot, Jeopardy), the instructor's study guide or student-made review slides. Every
  concept it tests is taught and the check questions copy its style; an instructor's study
  guide counts as authoritative, while mistakes in quizzes and student slides are corrected
  with a **Heads up**. It's part of the saved-plan key, so a retry with the same material
  reuses the plan, and `lesson.json` records its size as `study_material_chars`.
- **Model, effort and fast mode**: the Lessons page's **Model** menu chooses who writes the
  lesson. Your note saves aren't affected; they always use Claude Sonnet 5.5 at high effort.
  - **Claude**: Sonnet 5.5 (the default), Opus 5.5 or Haiku 5.5, through the Claude CLI on
    your Claude subscription.
  - **GPT**: GPT-6.2 Sol, GPT-6.2 Astra, GPT-6.1 Terra or GPT-6 Luna, through the Codex CLI
    (`npm install -g @openai/codex`, signed in with `codex login`) on your ChatGPT
    subscription. Each Codex call runs in an empty temporary folder with a read-only sandbox,
    no saved session and without your Codex `config.toml` (`src/codex_cli.py`).
  - **Effort** (low, medium or high) works with every model.
  - **Fast mode** is for the GPT models only, and off unless you tick it. It uses Codex's Fast
    tier (about 2x speed on Sol and Astra, 1.5x on Terra and Luna), which uses your limits
    faster. With a Claude model the box is hidden and fast mode is always off: Claude Code's
    fast mode bills as extra usage, so lessons never turn it on.
  - The video-clip search uses the chosen model's web search too.
  - **Out of usage:** if a call fails because the chosen subscription hit its usage limit, the
    rest of that build switches to the other subscription's model of the same tier (Opus ↔ Sol,
    Sonnet ↔ Astra, Haiku ↔ Luna; Terra falls back to Sonnet), at the same effort, fast mode off.
    It switches once and stays switched, so the length fix, picture choice and video search
    don't hit the same limit again. Other failures (sign-in, timeouts, short rate limits) don't
    switch. The Lessons page shows the switch while the build runs; the finished lesson lists it
    first under its warnings, and `lesson.json` records the plan writer as `model` and the
    original choice as `chosen_model`. If both subscriptions are out, the error names both
    limits. When Claude was chosen, `ANTHROPIC_API_KEY` stays the last resort as before
    (`lessons.FALLBACK_MODELS`).
  - A model that can't run here (Codex not installed, for example) is shown greyed out.
  - `lesson.json` records which model, effort and speed wrote each lesson.
- **Visuals**: diagrams (processes, cycles, comparisons, timelines) are drawn with Mermaid,
  bundled in `dashboard/vendor/` so the player works offline. Pictures are searched on
  Wikipedia (article images), Wikimedia Commons and Openverse, and Claude picks the best
  candidate for each slide from their descriptions - or none, if nothing fits. Molecules
  are drawn as sharp vector images with RDKit from PubChem's structure data (every
  hydrogen shown for small molecules like H₂O), falling back to PubChem's own drawing.
  Transparent textbook figures are placed on white so they stay readable on the dark
  theme. Anything that fails validation is left out rather than shown wrong.
- **Narration**: generated offline on the CPU with Kokoro-82M (`src/speech.py`), one clip
  per slide - about half a second of work per second of speech on this laptop, so a
  12-minute lesson narrates in about 6 minutes. The player auto-advances with
  the narration, and has speed control (0.85-1.5x), captions, a clickable slide bar,
  fullscreen, and keys: ←/→ slides, Space play/pause, C captions, A auto-advance, F
  fullscreen.
- **Storage**: `lessons/<id>/` holds `lesson.json`, the pictures and the narration. Builds
  happen in a `.partial` folder that's only renamed into place when complete, so a failed
  build never leaves a broken lesson. One lesson builds at a time.
- **Setup**: `pip install -r requirements.txt` (adds `kokoro-onnx` and `pillow`), then
  download the two voice model files listed at the top of `src/speech.py` into
  `state/kokoro/`. Without them, lessons are built without narration. Restart the
  dashboard after updating to load the Lessons page.

## Recording, recovery, and playback improvements

- Each captured audio block is flushed to the WAV **before** entering the
  transcription queue. Failed inference preserves the source audio; backlog
  entries store disk offsets rather than retaining whole audio arrays.
- New sessions save `_segments.jsonl` beside the recording, with audio-relative
  start/end times. Search results expose **Play this moment**, and Recordings
  provides an audio player with seeking. Older recordings retain whole-recording
  playback; their legacy wall-clock timestamps are not used for inaccurate seeks.
  Recovering an old WAV creates precise segment offsets after transcription succeeds.
- Autosaves, final diarization, and recovery use session IDs inside Markdown
  comments. Repeating recovery replaces that session's contribution. Earlier
  same-day sessions are preserved. Legacy unmarked notes are left intact because
  their ownership cannot be reconstructed reliably; the first recovery may coexist
  with those old notes, while subsequent recoveries replace the marked section.
- Every replaced notes file is saved with an atomic write and a prior-version
  snapshot under `notes/.revisions/<filename>/`. Formatting failures no longer
  truncate the old notes before replacement content is ready.
- Recovery reads WAV data in chunks, and cleanup closes the recording even when
  final processing fails. A disk write failure stops capture and reports the error.

To list revisions and restore one (stop recording before restoring):

```powershell
venv\Scripts\python.exe tools/restore_revision.py --class "BIOL 1440"
venv\Scripts\python.exe tools/restore_revision.py --class "BIOL 1440" --revision <filename-from-list>
```

Restoring preserves the current version too. Revisions are not automatically
deleted. Run offline regressions with `venv\Scripts\python.exe -m pytest tests -q`.
Physical microphone/GPU behavior should still be smoke-tested before a lecture.

Auto-detects which class you're in (from `schedule.json`, based on the day/time),
records + transcribes the lecture fully locally (Cohere Transcribe), and turns the transcript into clean notes
appended to that class's ongoing notes file.

Note formatting is tried in this order, each falling back to the next if unavailable:
1. **Claude Code CLI** (`claude -p`) — uses your logged-in Pro/Max subscription, no per-token billing
2. **Claude API** (`ANTHROPIC_API_KEY`) — only used if the CLI isn't installed/logged in
3. **Local GPU model** (shared lean Bonsai 27B via dashboard-managed llama.cpp) — real LLM formatting, fully offline, used if neither the CLI nor API is available
4. **Heuristic local formatter** — no model at all, last resort if the local model can't run either (see below)

The heuristic formatter can't understand or summarize, but it turns the transcript into
readable notes in under a second:
- filler is dropped ("Right?", "So, this is it.", "um", "you know") and sentences a stray
  period cut in two are joined again; if that would remove most of a save's words, nothing
  is dropped
- related sentences are grouped into short bullets (two or three sentences each), and a
  question the lecturer asks stays with its answer
- sections start where the vocabulary changes (about one per five minutes of lecture) and
  are named after their key terms, e.g. "### Mole fraction · Total moles"
- key terms are bolded once, at their first mention. They come from the terms Claude bolded
  in that class's earlier notes (single words bolded in other classes too are left out),
  the class's glossary in `vocab.json`, and phrases repeated in the lecture
- **Announcements & reminders** (exams, quizzes, due dates, "next week") and **Key terms**
  (sentences that define one, e.g. "Neuroticism is the tendency to...") are listed first
- spoken math is written as math: "P equals nRT" becomes "P = nRT"

Also:
- Notes are written as **direct study content, not a recap of the lecture** —
  e.g. "**Amygdala**: part of the limbic system, handles fear responses," not
  "The professor discussed the amygdala and its role in fear." Where a term is
  mentioned but not fully explained, the CLI/API tier may add a brief
  **background definition** from general subject knowledge to make notes more
  self-contained - always clearly marked `*(background: ...)*` so it's never
  confused with something the instructor actually said.
- Whenever the CLI/API is used, a **proofreading pass** runs first — fixes
  spelling/grammar/mis-heard technical terms without changing what was actually
  said, and flags (never silently "corrects") any statement that looks like a
  transcription artifact producing something factually odd.
- **When you stop recording (Ctrl+C)**, if the CLI is available it re-reviews
  everything saved during that session (across any autosaves) in one pass —
  merging duplicate/repeated sections from multiple autosaves into one clean
  section, fixing formatting bugs, and cleaning up anything that still looks
  like unformatted raw transcript. This pass is CLI/API-only by design (see
  "Local GPU note formatting" below for why the local model isn't used here).
- Output is written as **Markdown** (`notes/<CODE>.md`), appended lecture by lecture, and read on
  the dashboard. (A Word copy used to be rebuilt on every save; nothing read it, so it was removed.)
- If speaker diarization is set up (see below), **Q&A exchanges get their own section**,
  separated from the main lecture content.
- The live console view is color-coded: cyan timestamps, white transcript text,
  green for successful saves, yellow/red for fallback or error states, magenta
  for autosave markers.
- **One transcription pass**: the terminal and dashboard show the accurate output
  used for notes, normally after each two-minute Cohere window plus processing time.
  Lines use blue timestamps and light text without pass headings. Audio keeps
  recording between updates; no extra preview inference runs.

## One-time setup

### Performance and recovery checks

Transcription retries an inference failure once, restoring rolling context before
retrying. Result-writing callbacks are never automatically replayed. Unresolved
windows are recorded beside the audio as `.failed.json`, and shutdown reports the
existing `--resume` command. Resume still recovers the session from its backup;
the ledger identifies gaps rather than introducing another recovery format.

Stage durations (without transcript text) are appended to `state/performance.jsonl`.
They include audio reads, transcription windows, Cohere preprocessing/inference,
proofreading, formatting calls, and Word export.

**Memory.** Each program the app starts (`main`, `dashboard`, `lessons`, `repair`,
`streaming_worker`) sets `OPENBLAS_NUM_THREADS=1` before anything imports numpy. Unset,
numpy's OpenBLAS reserves ~30 MB per CPU thread as it loads: 0.6 GB of reserved memory
per process on the 20-thread MSI laptop, and nothing here does BLAS-heavy math. Measured
2026-12-02 for the recorder's reserved (private) memory, in steps: numpy 0.6 → 0.02 GB;
`import torch` +0.8 GB; CUDA context +0.3 GB (PyTorch's lazy CUDA module loading is
already the default; forcing `EAGER` costs +5.5 GB); the loaded model +4.1 GB, which is
its 3.85 GB of VRAM counted against the process by Windows; the first windows +1.6 GB of
CUDA libraries loading on first use. Turning the decoder's CUDA graphs off did not help
(+1.8 GB and 30% slower), so they stay on.

`tools/quality_benchmark.py` supports `format` comparisons on a saved transcript
and `accuracy` comparisons on a JSON list of audio cases. It refuses to run while
the recorder is open. Pass `--output` with a new report filename. Formatting uses
Claude CLI and writes only the report, never class notes. Accuracy cases provide
`audio`, human-checked `reference`, and optional `start`, `seconds`, and
`quiet_padding` (seconds added on each side). Audio must be mono 16 kHz.

Combined formatting remains opt-in pending quality review. Real-model quiet-audio
testing and the duplicate-splitting optimization are pending measurement; tuned
recognition settings and timestamp splitting have not been changed.

```bash
cd C:/AI/Projects/lecture-notes
python -m venv venv
./venv/Scripts/python.exe -m pip install -r requirements.txt
```

**Transcription model (one-time download, ~4GB):** the default model is
[Cohere Transcribe 03-2026](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026).
Its repo is gated, so accept the terms on that page with the Hugging Face account
behind `HUGGINGFACE_TOKEN`, then run the download command in `requirements.txt`. It
goes into this project's `state/cohere_transcribe/` rather than the shared Hugging Face
cache, so a general cache cleanup can't delete it. It's the only transcription model
(the Whisper fallback was removed): if it's missing or there's no CUDA GPU, preflight
says why and won't start the recording. After that everything runs fully offline.

**Recommended:** the Claude Code CLI is already installed
(`%USERPROFILE%\.local\bin\claude.exe`, on PATH as `claude`). Log in once with
your Pro/Max account so note formatting uses your subscription instead of
paid API credits:

```powershell
claude login
```

That's a one-time interactive step (opens a browser). After that, every
lecture's notes get formatted via the CLI automatically — no API key needed.

**Optional fallback:** if you'd rather use metered API billing instead of (or
in addition to) the CLI, set an API key — it's only used when the CLI isn't
logged in:

```powershell
setx ANTHROPIC_API_KEY "sk-ant-..."
```

(Restart your terminal after `setx` so the variable takes effect. Without
either the CLI login or a key, the app still works — notes just get lightly
cleaned up locally instead of intelligently written/merged.)

**Optional: speaker diarization (for Q&A sections).** Off by default. To
enable real speaker detection so questions/answers get pulled into their own
section:

```powershell
./venv/Scripts/python.exe -m pip install torch pyannote.audio
```

**Also needs the *shared-library* build of FFmpeg** (pyannote.audio 4.x uses
`torchcodec` internally for audio decoding, which loads FFmpeg's DLLs directly -
a static/CLI-only FFmpeg build does NOT work, even though `ffmpeg` still runs
fine from the terminal with one installed):
```powershell
winget install --id Gyan.FFmpeg.Shared -e
```
(If you have the plain `Gyan.FFmpeg` static build installed, uninstall it first
so `ffmpeg`/PATH aren't ambiguous: `winget uninstall --id Gyan.FFmpeg -e`.)

Then:
1. Create a free account at [huggingface.co](https://huggingface.co)
2. Accept the terms on all three gated models the pipeline depends on:
   [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1),
   [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0), and
   [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)
   (the third one isn't obvious from pyannote's own docs - it only surfaces as a
   `GatedRepoError` the first time the pipeline tries to load, since it's an internal
   dependency of the top-level pipeline)
3. Create an access token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens),
   logged into the **same account** that accepted the terms above
4. `setx HUGGINGFACE_TOKEN "hf_..."` (restart your terminal after)

This is a heavy install (~2GB, mostly PyTorch) and diarization adds noticeable
CPU time per save (runs once each time notes are saved, on just the newly
recorded audio since the last save). If it's not installed or the token isn't
set, the app runs exactly as before — no speaker labels, nothing breaks. If it
IS set up but something's wrong (wrong FFmpeg build, terms not accepted, a
pyannote.audio API change), `[diarize]`-prefixed errors print to the console
instead of silently doing nothing - if you see one, that's the actual problem
to fix, not something to ignore.

## Running it

```bash
./venv/Scripts/python.exe src/main.py
```

- Before anything else, it runs **preflight checks**: opens your audio device
  and confirms it's actually picking up sound (not silent/muted), checks disk
  space, and confirms the transcription model loads - so a broken mic or a dead GPU shows up now, not
  silently mid-lecture. A genuinely broken audio device or a transcription model that
  can't load at all stops the app here rather than starting a doomed session;
  other issues are just warnings and don't block starting.
- It checks `schedule.json` against the current day/time and tells you which
  class it thinks you're in (with a 10-minute grace window before/after, so
  starting the app slightly early or late still picks the right class).
- If nothing matches (e.g. off-schedule study session), it lists all classes
  so you can pick one manually.
- It then asks whether to record from your **microphone** (in-person lecture)
  or **system audio** (online lecture, e.g. Zoom/Teams playing through your
  speakers).
- It also asks which **note formatting mode** to use this session:
  1. **Auto** (default) — Claude CLI/API when available, falls back to the
     local GPU model then the heuristic formatter
  2. **Local only** — local GPU model + heuristic only, *no network calls at
     all* (CLI/API are never contacted this session) — useful for privacy,
     exam review, or working fully offline
  3. **Heuristic only** — no LLM anywhere, fastest and fully deterministic
- Talk/listen normally. Live transcript prints to the console as it goes
  (color-coded — see above).
- Press **`s`** anytime (no Enter needed) to **save immediately** instead of
  waiting for the next autosave — useful right before a class ends, or if
  you just want to be sure something important is captured. This also resets
  the 5-minute autosave timer, so it doesn't immediately trigger another save
  right after. Doesn't wait for a full chunk to finish collecting first — it
  sends the audio so far to transcription, then saves once that text is ready.
- Press **Ctrl+C** to stop — you'll see a detailed, timestamped play-by-play
  of the shutdown sequence (stopping capture, transcribing any final buffered
  audio, diarizing if enabled, saving, condensing) rather than a silent pause,
  since some of these steps can take a while on a long/complex final segment.
  Pressing Ctrl+C again during shutdown doesn't cancel it; it prints "Already
  stopping" and keeps saving. Closing the window instead can lose the final notes
  (the audio backup is kept for `--resume`).
  Notes are formatted and appended to `notes/<CLASS_CODE>.md`. Long sessions
  also autosave every 5 minutes so nothing is lost if the app closes
  unexpectedly.

Useful flags (each skips its corresponding prompt):

```bash
python src/main.py --class "BIOL 1440"     # skip auto-detection, force a class
python src/main.py --source mic            # skip the audio-source prompt
python src/main.py --source system         # capture system audio (loopback)
python src/main.py --formatting auto       # skip the formatting-mode prompt
python src/main.py --formatting local      # local only - no CLI/API calls this session
python src/main.py --formatting heuristic  # heuristic only - no LLM anywhere
python src/main.py --chunk 30              # transcribe in 30s chunks for more frequent output (default: 120)
python src/main.py --list                  # show all classes from schedule.json
python src/main.py --list-sessions         # list recoverable session backups (see below)
python src/main.py --resume PATH           # recover a crashed session (see below)
python src/main.py --prune-backups         # clean up old state/ backups (see below)
```

## Recovering a crashed/interrupted session

If the app dies unexpectedly (not a clean Ctrl+C - a crash, a power loss),
the final formatting/condense step never runs, the persisted audio and transcript remain available:
the raw transcript and full audio are written incrementally throughout the
session (`state/*_raw.txt` and `state/*.wav`), not just at the end.

```bash
python src/main.py --list-sessions              # see what's recoverable
python src/main.py --resume "state/PSYC_1300_20260902_091439.wav"
```

Point `--resume` at the recording (`.wav`, or `.ogg` once it has been compressed) or
the `_raw.txt` backup (it finds the matching pair automatically). If the audio backup exists, it's **re-transcribed
from scratch** (not just replayed from the raw log) so diarization can run on
it too - safe to do now since recording has already stopped, unlike during a
live session. It's then formatted, saved, and condensed exactly like a normal
final save, replacing the same session section written by earlier autosaves. Other sessions,
including recordings from the same date, are left untouched. Falls back to the raw transcript log alone (no diarization
possible) if only that backup survived.

## Full-session diarization at Ctrl+C

If diarization is set up, stopping a live recording re-diarizes the **entire**
session's audio (not just whatever's pending since the last autosave) and
replaces this session's whole contribution to the notes file with one clean,
fully speaker-labeled section — so Q&A exchanges get pulled out across the
*whole* lecture, not just the last few minutes before you stopped. This
reuses the transcript already produced live (no re-transcription needed,
unlike `--resume`) and just runs diarization fresh against the full WAV.

**The tradeoff**: this reformats the entire lecture transcript through the
CLI/API at shutdown instead of just the small tail chunk, so on a long
lecture that's a real wait. The detailed, timestamped shutdown messages exist
specifically so this doesn't look hung. Falls back automatically to the
normal tail-only save (fast, no diarization) if diarization isn't set up,
fails, or nothing was ever transcribed that session.

**Optimized**: this path uses `combine_proofread=True` - proofreading and
notes-formatting run as ONE CLI/API call instead of two sequential ones (the
normal per-chunk save still uses two, since that's where vocab-learning's
before/after diff comes from, and the extra round-trip barely matters on a
small chunk anyway). Measured **60% faster** on a real transcript (19.0s →
7.5s, two calls vs. one) with no quality loss.

Diarization itself was also checked for GPU under-utilization by testing
pyannote's `embedding_batch_size`/`segmentation_batch_size` above their
default of 32. First pass: `64` was noise-level faster (23.1s vs. 22.5s) and
`128` measured 17x slower (386.5s) - but the machine then crashed
(`CLOCK_WATCHDOG_TIMEOUT`, a hardware/driver-level BSOD, not an app bug) while
running that same test with the laptop poorly ventilated (in a bag). A
retest with proper airflow, deliberately skipping `128`, found `32` and `64`
statistically indistinguishable (~51-59s both, same audio) - noisier than
the first pass in absolute terms, but no batch-size effect either way. Net
conclusion: **batch size isn't a real lever here** - left at the library
default (32). The `128` result specifically should not be trusted as a clean
measurement given what happened during that run; it wasn't safe to retest.

## Cleanup: fixing notes after the fact

Open a class on the dashboard and choose **Cleanup**. It lists every lecture whose
notes need attention, with a button for each fix:

- **Rough formatting** — the lecture was saved while Claude couldn't be reached, so it
  fell back to the heuristic formatter. *Re-format with Claude* rebuilds it from the
  saved transcript. If Claude still can't be reached, the notes stay as they are.
- **Uncertain spots** — "⚠️ verify" marks on words the transcriber mis-heard. *Resolve
  uncertain spots* has Claude work out what was meant from context and the subject,
  and remove the marks. The result only replaces the lecture if no marks are left, the
  date heading is unchanged and it kept at least 55% of the words.
- **Sounds like another class** — the transcript matches another class's notes far
  better than its own (`src/class_match.py`). *Move* puts the notes block into the other
  class in date order and renames the recording's files to match. The recorder prints
  the same warning during a lecture.

Fixes run as one background job (`src/repair.py`, progress in
`state/repair_job.json`, output in `state/repair_job.log`), so the page can be closed.
The same job starts by itself:

- **after every lecture** recorded in `auto` formatting mode: that lecture's uncertain
  spots are resolved, and any lecture still in rough formatting is re-formatted
- **when the dashboard starts**: it catches up on rough lectures Claude missed

Nothing is repaired while a lecture is recording, a fix that failed is not retried
automatically until those notes change (or a week passes), and the job stops early if
Claude is unreachable. Every replaced version is kept in `notes/.revisions/`.

A Claude call that times out is tried once more before falling back to a local
formatter (the same prompt that hung for three minutes has finished in 87 seconds on
the next try), and its time limit grows with the transcript's length. A rewrite of a
lecture Claude already formatted never runs the local model at all: its result could
not replace Claude's notes, and producing it once took 13 minutes.


**Why a lecture got basic formatting.** When neither Claude nor the local model could format a
save, the line under the lecture's heading says why, for example *(auto-formatted locally —
Claude's usage limit was reached (resets 11:50am); the local model was skipped: only 1.8 GB of
RAM was free and the local model needs 3.3 GB)*. The recorder window prints the same reason
next to each save, and the Diagnostics events list shows it.

**Waiting for Claude's usage limit.** When a cleanup stops because Claude's usage limit was
reached, it reads the reset time from Claude's message ("resets 11:50am"), waits until two
minutes after it, and does the rest then (not while a lecture is recording). The Cleanup
page shows it as "Cleanup waiting for Claude", with a "Don't retry" button. It waits at
most three times per cleanup. A newer cleanup (for example the one after the next lecture)
replaces a waiting one and takes over what it still had to do.

## Recording and revision housekeeping

- **Recordings are compressed a day after the lecture.** The recorder writes a float32
  `.wav` (about 230 MB an hour). `src/archive.py` turns finished ones into Ogg Opus
  (`.ogg`, about 15 MB an hour), checks the copy reads back at the full length, and only
  then deletes the `.wav`. Playback, search links, corrections, `--list-sessions` and
  `--resume` all accept either. Compressed recordings older than 180 days are removed;
  transcripts are never removed. It runs after each lecture and when the dashboard
  starts, never while recording. (Re-transcribing from a compressed recording has not
  been compared against the original audio.)
- **Revision history is capped.** `notes/.revisions/<file>/` keeps the newest 30
  versions, plus the last version of each day for 60 days.
- **No Word copy.** Every save used to rebuild `notes/<CODE>.docx` from the whole notes file,
  3-5 s of CPU per autosave late in a semester. The dashboard reads the Markdown, so the Word
  copy and the `python-docx` dependency are gone.

## Pruning old backups

Recordings in `state/` (`.wav`, or `.ogg` once compressed) are there so `--resume` can
recover a crashed session and so search and highlights can play a moment back. To
delete them sooner than the automatic 180 days:

```bash
python src/main.py --prune-backups                    # dry run, default 30+ days old
python src/main.py --prune-backups --older-than 14     # dry run, custom threshold
python src/main.py --prune-backups --older-than 14 --confirm   # actually delete
```

Dry-run by default — lists exactly what would be deleted and the total space
freed; nothing is actually removed until you add `--confirm`.

## Where things live

- `schedule.json` — your class schedule (edit this each semester; see format
  in the file — day, start/end time in 24h, location, type).
- `vocab.json` — per-class vocabulary hints (Latin/technical terms) used to
  fuzzy-correct mis-transcriptions during proofreading/local formatting. Add your own terms per class code - or let it
  grow on its own: whenever the CLI/API proofreading pass fixes a mis-heard
  term (e.g. "amigdala" → "amygdala"), that correction is automatically
  detected and saved into `vocab.json` for that class, so the heuristic/local
  formatters catch the same term next time without needing an LLM at all.
  Deliberately conservative about what it learns (word-level, similarity-gated)
  to avoid picking up ordinary rewording as if it were a vocabulary term.
- `notes/<CLASS_CODE>.md` — the running notes file per class. New lectures are appended as dated sections, so each class builds
  one continuous notes doc across the semester.
- `state/*_raw.txt` — raw timestamped transcript backups per session.
- `state/*.wav` — full audio backup per session (also what diarization runs
  against, if enabled).

## Updating your schedule

Edit `schedule.json`. Each class has a `sessions` list; each session has
`day` (full weekday name), `start`/`end` (24h `HH:MM`), `location`, and `type`.
Add/remove classes or sessions as your schedule changes each term.

## Jev: exam hints, announcements, likely mis-hearings

[Jev](https://docs.typesafe.ai) is TypeSafe's small judgment model: instead of writing text,
it answers yes/no questions with a probability. The dashboard uses it to read every finished
recording's transcript, one segment (about 30 seconds) at a time, and asks four questions of each:

| | shown |
|---|---|
| Did the instructor say something specific will be tested, or that you need to know it? | **Notes**: "On the exam", under that lecture's date |
| Did they say a detail will *not* be tested or needn't be memorized? | **Notes**: "Not needed for the exam" |
| Did they announce a due date, exam or quiz, assignment, grading change, office hours...? | **Notes**: "Deadlines & announcements" |
| Is a word probably a speech-recognition error for a term from the course? | **Corrections**: "Show likely mis-hearings" |

Each item on the Notes page has **▶ time**, which plays the recording from that moment; click
the text to see all of it. A day recorded in several parts says which part. The notes files are
never changed; the results live beside each recording as `state/<recording>_highlights.json`
(probabilities only, no transcript text).

It runs in the background whenever the dashboard is open: newest recordings first, each one
once, and never the recording in progress. A segment is only asked again when its text changes
(a correction) or the questions do. **Diagnostics** shows what it is reading, what it has cost,
and a button to turn Jev off.

**What is sent.** Only to TypeSafe, and only this: the course name, the segment, up to 300
characters before it and 200 after (so sentences cut at the edges make sense), and the class's
glossary terms from `vocab.json`. Email addresses, phone numbers and 9+ digit numbers are replaced
first.
Nothing else leaves the machine, and nothing Jev sends back is stored except the probabilities.
Code: `src/jev.py`, `src/highlights.py`.

**Key.** Paste your TypeSafe API key into the Jev panel on the **Diagnostics** page and select
**Save key**.
- **Checked first.** The app sends one tiny request (a fraction of a cent). A key TypeSafe rejects
  isn't saved. If TypeSafe can't be reached, the key is saved anyway and the page says so.
- **Stored encrypted.** It goes into `state/jev_key.dat`, encrypted with Windows DPAPI, so only your
  Windows account on this PC can read it. The page never shows it again; **Remove saved key** deletes it.
- **Precedence.** `TYPESAFE_API_KEY` in the environment wins over the saved key. The old
  `C:\AI\Switchboard\.env` is still read if it exists.

With no key, or with Jev turned off, nothing is sent and the pages look exactly as before.

**Cost.** About 1,600 input tokens per segment, so roughly 1 cent for a 75-minute lecture
(TypeSafe bills input tokens, $0.042 per million).

**Accuracy.** The cut-offs in `highlights.THRESHOLDS` were chosen by reading every judgment on
three lectures (238 segments) and then checked on two more. Exam hints are listed from 0.4,
because missing one costs more than reading an extra line. Speech recognition errs often, so
about a third of segments score over 0.5 for a mis-hearing, and most really do contain one;
only those from 0.7 are listed. Jev reads transcripts, not slides, so it can miss a hint that
was only written down, and it sometimes lists a passage that only sounds like one. Changing a
cut-off takes effect without asking Jev again.

## Improving accuracy

The app is currently tuned for accuracy over live-update frequency:

- **Model**: Cohere Transcribe 03-2026, chosen by measurement. In a three-way test on
  real PSYC 1300 and BIOL 1440 lectures it disagreed least with the other two models
  on both clips, ran several times faster than Whisper large-v3 or Qwen3-ASR, and got
  technical terms right with no vocabulary prompt. It's the primary model - the Whisper
  fallback and its tuning tools were removed after Cohere ran every lecture without
  failing (results kept in `state/model_ab/`). Cohere itself returns no word timings; each piece it decodes (up
  to 35s) is one timed segment during recording. The optional forced aligner now
  adds word timings to the saved segment ledger at session end.
- **Cohere settings** (`COHERE_*` in `src/transcribe.py`): tuned by
  `tools/cohere_tuning.py` against human-verified TED-LIUM transcripts, not other
  models. The app hands Cohere 2-minute windows, which its own splitter cuts at the
  quietest moment near each 35s mark - versus fixed 20s cuts that land mid-word, WER
  went 2.88% → 2.44% on the tuning talks and 4.33% → 3.73% on held-out talks. Beam search (2/4/8), no dither, and full 32-bit precision were all
  within noise of greedy bf16 while running 2-8× slower, so the defaults stay. Even
  so it transcribes 2 minutes of audio in ~2-4 seconds.
- **Cohere failure guards** (`looks_degenerate` / `is_silent_audio` in
  `src/transcribe.py`): two failures seen live in CHEM 1450 (2026-09-14), both
  reproducible. A muted or dropped-out mic (pure digital silence) came back as
  invented sentences ("The world is a very important part of the world" ×6), so
  pieces with no sound get no text. Very quiet room audio (class working) made the
  decoder loop until its length cap ("the other one is the other one…", 770 words
  from 33s), so a piece that repeats a phrase 4+ times, or has more words than
  anyone can say in that time, is re-decoded in 10s sub-pieces and anything still
  looping is dropped. Pieces that pass both checks keep exactly the normal output:
  re-running that session changed only its 6 failed pieces out of 63. A repetition
  penalty was tried first and rejected because it also changed correct words. The
  diagnostics dashboard's **Transcript guard** tile counts both kinds for the session,
  and each time the guard acts it logs an event naming the minute of audio affected.
  A third guard (`is_quiet_stock_phrase`, added 2026-12-02) handles a quiet room that is
  *not* digital silence: 16 minutes of a quiet library (~0.004 RMS, above the 0.002
  dead-mic gate) came back as "Thank you." six times and nothing else, often after the
  loop guard re-decoded a looping piece, and past sessions held 307 lone "Thank you."
  pieces. A piece is dropped only when its whole text is a stock phrase ("Thank you.",
  "you", "Thanks for watching!"…) and 90% of its half-second slices are under 0.025 RMS,
  well below lecture speech (0.04-0.07). Re-running the library recording dropped all
  six; re-running the full 71-minute BIOL 1440 lecture of 2026-12-01 dropped nothing and
  kept all 8824 words. Dropped phrases count as silent pieces on the guard tile.
- **Frozen-audio watchdog** (`CaptureWatchdog` in `src/main.py`): after the laptop slept
  during HLTH 1320 (2026-09-16), the Windows audio call never returned and the recorder
  ran for four hours capturing nothing, with no warning. Now, if no audio arrives for 10
  seconds it warns (terminal and dashboard), keeps whatever audio was already captured,
  and reconnects the microphone - retrying every 30 seconds while it stays silent and
  saying when audio is flowing again. A gap of 45+ seconds between checks is reported as
  "the computer was asleep or unresponsive from X to Y", so a missing stretch of lecture
  is explained. Recording only prevents *idle* sleep by itself; closing the lid is handled
  by the **Lid watch** below, and a dead battery still powers the laptop off.
- **Mic signal-loss warning** (`DropoutMonitor` in `src/main.py`): a live mic never
  produces exact zeros, even in a silent room, so 3 seconds of exact zeros means the
  signal is gone (muted or disconnected) and nothing is being recorded. It warns in
  the terminal and dashboard within seconds, says whether Windows has the mic muted
  (a read-only check; it never unmutes mid-recording), and reports when the signal
  returns and for how long it was lost. The dashboard's **Mic signal** tile turns
  red while it's out.
- **Chunk size** (`--chunk`): defaults to Cohere's tuned 120s window. Canonical text arrives in 2-minute batches,
  with a separate native streaming preview when its assets are installed. A window is only
  skipped as silent if every 20s slice of it is silent.
- **No chunk overlap**: live Cohere output has no word timings to drop repeated words with, so
  windows run back to back - exactly how it was tested - and its splitter cuts each
  window at quiet points.
- **Latin/technical vocabulary**: add terms to `vocab.json` under your class's code
  (or `"_global"` for terms that apply everywhere). The proofreading pass
  fuzzy-corrects toward them (Cohere has no prompt input to prime). Terms are no longer learned
  automatically - that filled the list with ordinary words and mis-corrections that
  steered transcription toward words nobody said - so add them by hand or through the
  corrections review.
- **Proofreading + fact flags**: whenever the CLI/API is available, transcripts
  get proofread and possible mis-transcription-driven factual oddities get
  flagged inline (`⚠️ verify`) rather than silently changed — always double
  check flagged lines against your own memory of the lecture.

## GPU acceleration

This machine has an RTX 5070 Ti. Cohere Transcribe needs it (it's too slow on CPU),
and speaker diarization uses it too if enabled. The CUDA build of PyTorch ships its
own CUDA/cuDNN libraries, so it's the only GPU install needed:
```bash
./venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Preflight prints the device the model loaded on (`cuda/bfloat16`).

## Local GPU note formatting

`src/gpu_formatter.py` supplies the local LLM formatting tier. In `auto` mode,
formatting tries the Claude CLI, then API, then this tier, then the heuristic
formatter. In `local` mode, it tries this tier and the heuristic formatter
without contacting the CLI or API. `heuristic` mode skips LLM formatting.

The local tier uses the existing saved **lean Bonsai 27B** profile,
`Ternary-Bonsai-2-27B-PTQ1_0-mtp-lean.gguf`, from `C:/AI/Config/models.json`
and `C:/AI/models/`. Inference goes through the **shared dashboard-managed
llama.cpp server on port 10000**, with the manager on port 9090. There is no
project-private model download or independent inference server.

- An existing server is reused only after checking the exact model path, at
  least 32768 tokens of context, idle slots, process identity, and required RAM
  safety arguments (`--load-mode none --cache-ram 0`). A different, busy, or
  unverifiable model is left alone and formatting falls back to heuristics.
  Any `llama-server.exe` build inside `C:\AI\Tools` is accepted, since llama is
  recompiled often and each build gets its own folder. A server running from
  anywhere else is refused.
- When no inference server is present, a new load requires the saved RAM floor
  (at least 3.3 GiB of available physical RAM) and the manager's admission check.
  The recorder requests the saved profile with `persist: false`, `onlyIfIdle: true`,
  and a 32768-token context; it does not change saved settings. If the manager is
  absent, a guarded bootstrap can start only the fixed `C:/AI/dashboard-server.ps1`
  controller after checking that the relevant listeners/processes are absent and
  that available RAM is sufficient.
- Completion requests have a 180-second deadline and a RAM watchdog. RAM below
  0.8 GiB for 3 seconds aborts the request and can ask the manager to stop only the
  exact original, verified model process. Truncated completions are rejected.
- Ordinary recorder shutdown leaves the shared server and manager running. The
  manager owns the server's idle policy. Closing the recorder does not imply that
  shared GPU memory returns to zero.
- Missing files, failed admission, unavailable or busy services, and failed
  completions use the heuristic formatter. The glossary correction pass is also
  applied to successful local LLM output.

The local LLM prompt requires preserving the transcript's original wording,
facts, attribution, quantities, negations, and uncertainty. Generated notes still
need review against the source. Historical speed and quality results for the
retired private Qwen2.5-3B setup do not establish this shared profile's behavior.

`condense_session()` remains CLI/API-only: it replaces an existing session's
notes, and the local LLM tier is not used for that merge/deduplication step.
`local` and `heuristic` modes skip it.

## Running unattended (minimized / long sessions)

Several things address transcription silently stopping or losing audio when
the app is left running in the background for a while - two of these were
found and fixed from real, live failures during an actual lecture, not just
theoretical hardening:

- **Threaded audio capture** (`src/capture.py`) - the biggest one. Audio
  capture runs on its own dedicated background thread, continuously draining
  the microphone/system-audio buffer into a queue of references to persisted audio, completely
  decoupled from transcription and saving. This replaced an earlier
  single-threaded design where any slow step in the main loop (a stuck API
  call, and especially the diarization pass, which used to run every autosave)
  blocked the next audio read for however long that step took - and WASAPI's
  hardware capture buffer is small enough (a fraction of a second) that this
  silently **dropped** audio rather than just delaying it. Confirmed live: a
  slow diarization pass caused a real ~2 minute gap of lost lecture audio.
  With capture on its own thread, however long processing takes, it only adds
  latency to when segments show up in the live view - audio itself can no
  longer be silently lost this way.
- **Diarization only runs once, at the very end** (on Ctrl+C), never during
  autosaves. It was originally run on every autosave to keep Q&A labels
  reasonably fresh, but pyannote isn't a real-time/incremental process anyway
  (it needs a complete clip to compute speaker segments), so there was no
  actual live benefit being traded away by moving it to the end - only
  autosaves being pointlessly slow. This was the direct cause of the ~2 minute
  gap mentioned above, and is fixed independently of (in addition to) the
  threaded-capture change.
- **Sleep prevention** (`src/keep_awake.py`): blocks *system* sleep for the
  duration of a recording session (released automatically on Ctrl+C or exit) -
  without this, an idle timeout can suspend the whole process, not just dim
  the screen. Deliberately does NOT force the display to stay on - that would
  waste real battery for a 50+ minute lecture for no benefit, since the app
  doesn't need the screen on to keep recording in the background.
- **Lid watch** (`src/lid_watch.py`, `src/lid_override.py`, `src/quick_save.py`): closing
  the lid during a recording stops it and saves the notes, the same as Ctrl+C. Windows never
  lets an app delay a lid action, and on 2026-12-03 (BIOL 1440) the lid action shut the
  laptop down 20 seconds after the lid closed, before the final save; the notes had to be
  rebuilt with `--resume`. So while a recording runs, the recorder holds the lid action
  itself:
  - At the start, your lid-close settings (plugged in and on battery) are saved to
    `state/lid_override.json`, then both are set to **Do nothing** on the active power plan
    with `powercfg`. No admin rights are needed. If they already do nothing, nothing changes.
  - Closing the lid stops the recording. The unformatted end of the transcript goes into the
    notes first, in a `<!-- quick-save:... -->` block, then the normal formatted save runs
    and replaces it. The sleep block stays on the whole time.
  - When the save is done (or has failed), your settings are put back. If the lid was closed
    while they were held and is still closed, the laptop then does what you set for the
    current power source: sleep, hibernate (or sleep, if hibernation is off), or shut down.
    That includes closing the lid after pressing Stop, while the notes save. If you opened
    the lid again before the save finished, nothing happens.
  - Your settings are put back on every exit: the normal end, an error, Ctrl+C, closing the
    recorder window, and Python's exit handlers. After a hard kill or power loss, the next
    recorder or dashboard start puts them back, unless that recorder is still running, or you
    changed the lid setting since.
  - Each recording has a `state/<recording>.final_pending.json` marker until its final save
    succeeds. If the recorder never got that far, the next launch prints the exact
    `python src/main.py --resume "..."` command for that recording; resuming removes the marker.
  - Plugged-in sleep on this laptop is Modern Standby (S0). Windows doesn't document what a
    program's sleep request does there, so if `SetSuspendState` is refused the recorder turns
    the display off instead, which is how Modern Standby normally starts.
- **Silence detection** (`audio.is_silent`, used in `RollingTranscriber`): if
  a whole window is at/near total silence, it's skipped before ever reaching the
  model; silent pieces inside a window are dropped by the Cohere guard above.
  Feeding a model silence is a known way to get it to hallucinate repeated
  punctuation/filler (`...`, `you`) or whole invented sentences instead of just
  emitting nothing. If silence continues for about 45 seconds, you'll get a
  one-time console and dashboard warning suggesting you check
  whether your mic is muted/disconnected (or, on system audio, whether
  anything's actually playing) - the app keeps running either way, but this
  flags a real audio-source problem instead of silently producing garbage.
- **Repetition collapse** (`transcribe._collapse_repeated_segments`): on
  ambiguous/overlapping audio (several people answering quietly at once,
  seen live in an actual lecture), a model can get stuck emitting the same
  short segment over and over as separate consecutive segments - caught and
  capped, since per-segment checks only look within one segment's text and
  don't catch repetition spread across many.
- The capture thread also **auto-recovers from audio-device errors** (a
  dropout after a resume, a USB mic hiccup): it logs the error (surfaced in
  the console) and reopens the recorder instead of capture dying silently.

## MAX POWER SAVING (battery)

A switch at the top of the **Diagnostics** page for long lectures on battery. Code:
`src/power_saver.py`; routes `GET /api/power-saver` (status) and `POST /api/power-saver`
with `{"on": true}` or `{"on": false}`, from the dashboard's own page only.

**Turning it on** changes these **battery-only** power-plan settings. Plugged-in values are
never read or written.

| Setting | While on |
|---|---|
| Screen turns off | after 1 minute |
| Max processor state | 99% (turns CPU turbo off) |
| Wi-Fi adapter power saving | maximum (no effect when Wi-Fi is off) |
| USB selective suspend | on |

Before anything changes, each setting's current battery value is written to
`state/power_saver.json`. **Turning it off** writes those exact values back. Turning it on
again while it's already on doesn't overwrite them; it only sweeps for stray processes again
(the **End strays again** button does the same).

It also **ends stray processes**:
- Helper servers left by Claude sessions: every SolidWorks helper; Blender helpers unless
  Blender is open; extra copies of the Windows-control and Desktop Commander helpers (one
  copy per Claude process is kept).
- Edge running in the background, only when no Edge window is open.
- Idle background apps: NVIDIA App and its FrameView telemetry, Intel Graphics Command
  Center, Windows widgets, Phone Link, Snipping Tool, Realtek Audio Control, MSI Center's
  app and helpers, the Tailscale tray app, and Nahimic leftovers.

It never ends the recorder or dashboard, Claude, the shell and other core Windows processes,
audio, Defender, MSI Afterburner (it holds a GPU underclock) or browsers. Processes that need
admin rights are left running and listed in the report. Ended processes are not restarted
when the switch goes off; they come back when you open them or sign in again.

The sleep timeout isn't part of the switch: the recorder already blocks sleep while it
records (see **Sleep prevention** above), and battery sleep is set separately.

**What uses the most power while recording** (measured December 1, 2026, on the MSI Vector
16 HX, on battery):
- The NVIDIA GPU draws about **5 W the whole time** a program holds it open: the recorder
  while the model is loaded, or a browser rendering on it. It only powers off fully when no
  program is using it.
- While the GPU is held open it also adds roughly **+4-5 W for about 5 s every 11 s**, with
  no work running on it. This comes from the NVIDIA driver, not from any one program:
  stopping MSI, NVIDIA and Intel background services, Blender, Brave and the recorder one at
  a time didn't change it.
- Each 120-second transcription window costs about 3 s of GPU work (peak ~43-50 W), roughly
  0.7 W on average. A GPU underclock saves only about 0.1-0.3 W of that and doesn't change idle.
- With nothing set, Brave rendered on the NVIDIA GPU (`brave://gpu` listed it as GPU0
  *ACTIVE*). Setting **Settings → System → Display → Graphics → Brave → GPU preference →
  Power saving** and restarting Brave moved it to Intel graphics, and the NVIDIA GPU then
  powered down fully (device state D3). Set this in the Settings page: writing the same
  `UserGpuPreferences` registry value directly did not take effect on Windows build 26300.
  Check with `brave://gpu`: Intel should be the GPU marked *ACTIVE*.

## Battery batching (MAX POWER SAVING)

Part of **MAX POWER SAVING (battery)**; this section belongs under it. Off by default. Code:
`src/batching.py` and `src/transcribe_worker.py`.

Normally the recorder keeps the transcription model loaded on the NVIDIA GPU for the whole
lecture and transcribes each 2-minute window as soon as it ends. While the model is loaded the
GPU never powers down. With battery batching on, finished windows wait on disk instead. Every N
minutes (default 10) the recorder:

1. starts a transcription worker process, which loads the model,
2. sends it all queued windows in order and writes each result as it comes back,
3. lets the worker exit.

With batching on, the recorder process itself never imports torch or touches CUDA: the
startup check loads the model in a worker too, and the menu no longer preloads it. Within
seconds of a worker exiting the GPU drops to its off state (D3) and stays there until the
next batch. Window boundaries, decoding settings and the transcript are exactly the same as
without batching: the worker runs the same transcription code, and the stock-phrase guard's
record of how loud the lecturer is goes to each worker and comes back. Only the timing
changes, so the live transcript lags by up to N minutes.

**Why a separate process** (measured 2026-12-03/04 on the MSI Vector 16 HX):
- Until December 4 the recorder loaded and unloaded the model in its own process. The GPU
  still reached D3, but the process kept an empty CUDA context, and that alone kept the
  **dGPU indicator light on for the whole lecture**. The light goes off within seconds of the
  last process holding a CUDA context exiting.
- **RAM between batches.** The same 4 windows of a real lecture, in 2 batches, with the
  recorder process sampled 40 s after each batch:

  | Recorder process between batches | Model unloaded in-process (before) | Worker process (now) |
  |---|---|---|
  | Private memory | 2.33-2.38 GB | 59-60 MB |
  | Working set (physical RAM) | 1.68 GB | 72 MB |
  | torch imported / CUDA driver loaded | yes / yes | no / no |

  The transcript and the learned speaking level were identical both ways.
- **Battery draw: no measurable difference.** An A/B on battery (2026-12-04, three 3-minute
  phases with no CUDA process alternating with three holding an empty CUDA context, as the old
  recorder did between batches) gave median discharge of 15.4 / 16.6 / 21.9 W without the
  context and 30.2 / 21.1 / 17.2 W with it. That spread is noise, not a trend. After the first
  pair the GPU was in D3 for every sample either way, so an idle context does not keep the GPU
  powered. The gain is the RAM above and the indicator light, not watts.
- **The cost:** every batch now starts cold. A batch of two windows took 12.6-13.2 s (load
  7.6-7.8 s), against 13.4 s for the first in-process batch and 5.6 s for later ones (load
  3.8 s, with torch already imported). With 10-15 minute batches, that is a few extra seconds
  of work per batch, not a GPU held open all lecture.

**Turning it on.** Any of these work, and each applies to the next recording:
- **Diagnostics page:** the **Battery batching** panel, with the interval (2, 5, 10, 15, 20 or 30
  minutes).
- **Recorder menu:** option **6**. Enter `0` for off or `1`-`60` minutes.
- **One launch only:** `--battery-batching 10`, or `--battery-batching 0` to turn it off.
- **Environment:** `LECTURE_NOTES_BATTERY_BATCH_MINUTES=10`. It wins over the saved setting.

The menu and the Diagnostics panel save the setting to `state/recorder_choices.json`, next to the
audio source and formatting. Use 10 minutes for the biggest saving, or 5 for shorter, quieter
batches.

**While recording.** The Diagnostics page shows a **Battery batching** card with how many
windows are queued and when the next batch runs, so a transcript that stops moving for a few
minutes isn't mistaken for a stall. **Save** and **Stop** transcribe everything queued before
they save.

**Memory safety** (see `C:\AI\AGENTS.md`):
- **Checked before every worker starts.** Available physical RAM must cover a whole worker
  (2 GB; a worker peaked at 1.78 GB in the measurement above) plus a 1 GB margin. If it doesn't,
  nothing starts: the windows stay queued and the next interval tries again.
- **After 3 postponed batches in a row,** the recorder keeps one worker running, with the model
  loaded, for the rest of the lecture, as it does without batching. The card says so.
- **One worker at a time.** Workers start and stop on the same thread, and a new one never
  starts while an earlier one is still exiting.
- **A RAM watchdog** stops a worker if available RAM stays under 0.8 GB for 5 seconds.
- **Hard timeouts.** A worker that hasn't loaded the model within 5 minutes, or hasn't finished
  a window within 2 minutes plus 3x the window's length (8 minutes for a 2-minute window), is
  stopped.
- **Closing the recorder ends its worker too** (a kill-on-close job object).

**A failed or stopped worker loses nothing.** If the model can't load, the windows stay queued.
If a worker crashes, times out or is stopped by the watchdog, the window it was on and every
window after it go back in the queue, in order, for the next batch. A window that stops the
worker twice in a row is listed in `state/<recording>.failed.json` instead, like a window whose
transcription failed, so one bad window can't hold up the rest; `--resume` recovers it. A worker's
own errors go to `state/transcribe_worker.log`.

**Nothing is lost.** The WAV is always the record. Queued windows are listed in
`state/<recording>.queued.json` while they wait. Suppose the recorder crashes, or there still
isn't enough RAM after waiting 2 minutes at Stop. `--resume` then re-transcribes the whole
recording, queued windows included, and `--list-sessions` shows how many were never transcribed.

**What still keeps the GPU on.** Local note formatting (the llama-server formatter used with
`--formatting local`), live preview captions (off on battery by default), and any browser or app
rendering on the NVIDIA GPU. Word alignment, vocabulary retry and speaker separation still run
in the recorder process itself at the end of the lecture, after the last batch, so from then on
the recorder holds torch and a CUDA context (about 1.7 GB) until it closes. One more case: if the
schedule says a class is on and batching was off when the menu appeared, the menu starts loading
the model; turning batching on with option 6 frees the model again, but that recorder keeps its
CUDA context. Start the recorder again, or turn batching on before launching, to avoid it.

**Closing the lid on battery.** The queued batch, the final save and Claude's formatting all
run before the laptop hibernates (see **Lid watch** above). On 2026-12-03 the batch took 10 s and
the formatting about 27 s, so expect the laptop to stay on for up to a minute or two after the lid
closes.

**Close MSI Afterburner while recording on battery.** Its hardware polling wakes the GPU on every
poll. Measured 2026-12-03 with a 60 s poll period: the GPU left D3 every 60 s and stayed awake
about 10 s each time (about a sixth of the time), against one ~20 s wake per 15-minute batch from
the recorder. That costs more than an underclock saves (0.1-0.3 W, see above).

**Fewer Claude launches on battery.** Whether or not batching is on, a mid-lecture save on
battery proofreads and formats in one Claude call instead of two (`combine_proofread`). Each
Claude CLI launch takes about 0.3-0.7 GB and a burst of CPU; a 71-minute lecture made 28 of
them, and with batching plus this it makes about 5. Proofreading is not skipped, because the
final save only rewrites the whole lecture when speaker separation or vocabulary corrections
run. Saves while plugged in, and the final save, are unchanged.

## Recorder efficiency experiments

Measured results, accuracy checks, and the decisions about defaults are in
[the October 11 efficiency report](docs/recorder-efficiency-2026-10-11.md).

The transcription backend now skips quiet pieces before generation, using the
existing silence threshold and the processor's exact piece mapping. Speech keeps
its original feature padding and timestamps. Mapping mismatches decode the whole
batch. The repetition repair and final silence guards still run. The telemetry
field `guard_skipped_silent` counts avoided decodes separately from discarded text.

WASAPI discontinuity warnings are counted per capture thread and across device
reconnects. `capture_discontinuities` and dashboard events expose reported gaps;
the driver flag does not tell us how much audio was lost. Capture still persists
each block before inference. Mono remains the default; stereo can be compared
without changing the recorder's configuration:

```powershell
.\venv\Scripts\python.exe -B tools/capture_diagnostics.py --source mic --seconds 6 --output state/efficiency_experiment/capture_new.json
```

**Capture gaps and the GPU waking (changed 2026-12-03).** BIOL 1440 on 2026-12-03 logged 46
capture gaps (a fraction of a second each; the recording ended within ~5 s of the wall clock).
Most of them lined up with the NVIDIA GPU waking from D3: at each battery batch's model load,
and every 60 s from MSI Afterburner's hardware poll (6 of 7 sampled wakes were followed by
gaps 1-3 s later). A few lined up with hardware probes another session was running. A wake stalls the system for a moment, and the capture could only ride out
256 ms. Four changes:

- **2 s device buffer** (`audio.BUFFER_SECONDS`; it was 4096 frames = 256 ms). Windows grants
  it for the microphone and loopback. Blocks are still read every 0.5 s.
- **Audio priority for the capture thread.** It registers with MMCSS ("Audio", what Windows
  uses for its own audio threads) and opts out of power throttling (EcoQoS), best effort.
  The result is in `status.json` as `capture_priority` and as one Diagnostics event. The
  EcoQoS opt-out's battery cost isn't measured yet (`audio.prioritize_capture_thread`).
- **Nothing on the capture path waits on a big read.** The WAV header is flushed every
  `WAV_FLUSH_SECONDS` (2 s) instead of every block; samples still reach the OS on every
  write. Reading a 120 s window for a battery batch no longer holds the lock the capture
  thread writes under.
- **Per-lecture gap log**, `state/capture_gaps.jsonl` (format in `src/capture_gaps.py`).
  - **Each gap:** a line with its clock time (the transcript's clock) and how far into the
    recording it is. The Diagnostics event says the same.
  - **When capture stops:** a summary line with the gap count and the recording's length
    against the time it covered. It's written before the slow part of shutdown, so a stop
    that never finishes still logs it.
  - **Comparing lectures:** `--list-sessions` shows each lecture's gap count.

Still worth doing on battery: close MSI Afterburner (see above), and don't run hardware
probes (EC/ACPI, MSI services, GPU power checks) while a lecture is recording.

Offline experiments have RAM/VRAM gates, process-tree cleanup, hard timeouts,
and distinct output paths. Close the recorder normally before running them.
They preserve live telemetry, notes, and recordings. The model comparisons use
the installed checkpoint. VAD remains experiment-only; the pinned Nano runtime is
now integrated with bounded loading and reference fallback (see below). Raw benchmark artifacts and public
experiment dependencies are under ignored `state/efficiency_experiment/`.

```powershell
.\venv\Scripts\python.exe -B tools/prepare_recorder_experiments.py
.\venv\Scripts\python.exe -B tools/recorder_efficiency_benchmark.py --baseline state/efficiency_experiment/baseline --output state/efficiency_experiment/silence_new.json
.\venv\Scripts\python.exe -B tools/vad_benchmark.py --ami-limit 843 --output state/efficiency_experiment/vad_new.json
.\venv\Scripts\python.exe -B tools/decoder_benchmark.py --backend hf --dataset validation --output state/efficiency_experiment/hf_new.json
.\venv\Scripts\python.exe -B tools/decoder_benchmark.py --backend nano --dataset validation --output state/efficiency_experiment/nano_new.json
.\venv\Scripts\python.exe -B tools/formatter_benchmark.py --output state/efficiency_experiment/formatter_new.json
```

The silence comparison requires a `transcribe.py` working-tree snapshot from
before the change. VAD requires the pinned Silero ONNX model. Nano requires the
pinned upstream package and license in the experiment directory. See the
`assets_manifest.json` and `provenance.json` files for commit IDs and file hashes.
The preparation tool downloads only hash-pinned public code/model assets; it does
not install packages or change the recorder's environment. Validation also requires
the cached human-reference TED-LIUM/AMI data and `state/eval/normalizer.json`.
The formatting comparison uses the existing configured CLI model and synthetic
fixtures only; it never saves notes. Pattern checks require semantic review.

## Recorder priority implementation (October 12)

The six priorities are integrated in the requested order. See
[the implementation and verification report](docs/recorder-priorities-2026-10-12.md)
for timings, fidelity checks, and the decisions about defaults.

1. **Bounded loader:** `auto` uses the pinned Nano runtime with the same Cohere
   checkpoint, prompt, piece boundaries, silence checks and repetition repairs.
   Two 64 MiB pinned buffers stream the checkpoint to one GPU allocation. A failed
   bulk allocation falls back to tensor-at-a-time loading; a failed runtime load
   falls back to the reference Transformers backend. Use `--asr-runtime hf` to
   select the reference implementation explicitly.
2. **Lean formatting:** Claude gets a dedicated source-fidelity system prompt,
   no tools, no session persistence, and `--safe-mode` to skip coding customization
   while keeping subscription authentication. Proofreading and note writing remain
   two passes. Bare mode failed authentication here; it is available only through
   `NOTE_RECORDER_CLAUDE_BARE=1` for a separately configured job.
3. **Capture during preparation:** once class and source are selected, the WAV
   starts recording while the model loads and the remaining prompt is answered.
   Audio validation observes the first three persisted seconds from that same
   capture thread. Queued blocks refer to the WAV instead of accumulating audio
   arrays in RAM. Startup failure or Ctrl+C closes capture and preserves the WAV
   for `--resume`.
4. **Word alignment:** the local Qwen forced aligner adds validated word timestamps
   at session end. It preserves source words and punctuation, and speaker attribution
   can split a long transcript piece at word boundaries. Invalid alignment retains
   the original piece. Use `--word-alignment off` to skip it.
5. **Compiled encoder:** `--encoder compile-bf16` compiles single-piece batches and
   keeps larger batches eager, following the measured speed difference. It recovers
   eagerly on compiler failure. Compilation is opt-in because a new cache costs time.
   `--encoder compile-fp8` is experimental: it changes some recognized words and did
   not show a consistent speed win. The normal default remains `eager`.
6. **Streaming and vocabulary retries:** an isolated native CPU process provides
   provisional captions in Diagnostics while Cohere continues producing the final
   transcript. Capture never waits for it. A bounded queue resets the preview across
   a dropped interval; the WAV remains complete. At shutdown, selected glossary near
   misses get two local Qwen decodes. A correction requires their agreement, exactly
   one known glossary-word change, and every other word unchanged. The original and
   both candidates remain in the segment ledger. Accepted corrections refresh the
   complete session's notes. Use `--captions off` or `--vocabulary-retry off` to skip
   these paths. The live preview keeps about two CPU cores busy (measured), so by default
   (`--captions auto`) it runs only while plugged in; `--captions on` keeps it on battery.

Public assets are pinned in the project-owned `state/` directories:

```powershell
.\venv\Scripts\python.exe -B tools/prepare_priority_assets.py aligner
.\venv\Scripts\python.exe -B tools/prepare_priority_assets.py native
.\venv\Scripts\python.exe -B tools/prepare_priority_assets.py vocabulary
```

Those assets are already prepared on this machine. Optional compilation uses the
installed CUDA Torch 2.11 build and the matching Windows compiler:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements-encoder.txt
.\venv\Scripts\python.exe -B src/main.py --encoder compile-bf16
```

Python remains 3.13.15 so the existing narration stack stays compatible. Model
verification tools run in bounded offline children and never open the microphone.

## Notes on system audio

System-audio capture only picks up what plays through your speakers, so it
works for streamed/online lectures but not for playing back someone else's
copyrighted recording without permission — use it for your own classes.
