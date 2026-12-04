"""
Lecture Notes App
==================
Figures out what class you're in based on your schedule, records + transcribes
the lecture locally (Cohere Transcribe), and turns it into clean notes appended to that
class's ongoing notes file (Claude Code CLI / API when available, local
fallback otherwise). Optionally detects different speakers (Q&A) via
pyannote.audio diarization if it's installed and configured.

Audio capture runs on a dedicated background thread (see capture.py), decoupled from
transcription/saving - no matter how long a save/diarization/API call takes, capture
itself never stalls, so the OS audio buffer never gets a chance to silently overflow
and drop audio. This replaced an earlier single-threaded design after a real, confirmed
bug: a slow step blocking the main loop caused audio to be silently lost mid-lecture.

Usage:
    python src/main.py                 # auto-detect class from schedule, prompt for audio source
    python src/main.py --class "BIOL 1440"   # override class selection
    python src/main.py --source mic    # skip the audio-source prompt (mic | system)
    python src/main.py --chunk 20      # seconds of audio per transcription call (default: 120,
                                        # tuned for Cohere - see transcribe.py. Lower it for more
                                        # frequent live output at a real accuracy cost)
    python src/main.py --list          # list all classes in the schedule and exit

Stop recording any time with Ctrl+C. Notes are saved (with a safety autosave
every few minutes) even if you stop abruptly.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # before numpy: it reserves ~30 MB per CPU thread (0.6 GB here); nothing in the app needs BLAS threads

import storage
import argparse
import json
import os
import queue
import random
import re
import shutil
import signal
import copy
from performance import stage
import sys
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import schedule as sched
import audio
import capture as capture_module
import capture_gaps
import transcribe
import transcribe_worker
import batching
import notes
from storage import atomic_write
import diarize
import gpu_formatter
import soundfile as sf
import console_colors as c
import keep_awake
import lid_watch
import lid_override
import quick_save
import mic_mute
import telemetry as telemetry_module

try:
    import msvcrt  # Windows-only stdlib module for non-blocking console keypress detection
except ImportError:
    msvcrt = None

# Windows consoles default to a legacy codepage (e.g. cp1252), not UTF-8. Notes/flashcard
# text is LLM-generated and routinely contains characters outside that range (en dashes,
# arrows, "≈", degree signs, etc.) - printing one crashes with UnicodeEncodeError. Confirmed
# live: a flashcard explanation containing "≈" killed a quiz mid-session. Reconfigure stdout/
# stderr to UTF-8 unconditionally so any such content just prints correctly.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

STATE_DIR = Path(__file__).resolve().parent.parent / "state"
STATE_DIR.mkdir(exist_ok=True)

AUTOSAVE_EVERY_SECONDS = 5 * 60  # flush partial notes periodically, not just at the end
FINAL_SAVE_ATTEMPTS = 3
FINAL_SAVE_RETRY_SECONDS = 2.0
CAPTION_POWER_CHECK_SECONDS = 30  # --captions auto follows plugging in and unplugging
# The recording WAV's header is brought up to date at most this often (it was every 0.5 s
# block). The samples themselves reach the OS on every write; a reader of the file
# (read_audio) flushes first whenever it needs frames newer than the last flush.
WAV_FLUSH_SECONDS = 2.0

# Silence gate granularity: a long window is only skipped if every slice of this length is
# silent, so 110s of dead air around 10s of speech still gets transcribed.
SILENCE_CHECK_SECONDS = 20.0


def resolve_chunk_seconds(args) -> float:
    """--chunk if given, else the window Cohere was tuned for."""
    if args.chunk is None:
        args.chunk = transcribe.COHERE_WINDOW_SECONDS
    return args.chunk

# Finished recordings are compressed and aged out by archive.py (run in the background after
# each lecture, see start_after_lecture_cleanup); transcripts are always kept.
SAVE_NOW_KEY = b"s"

# The audio source and note formatting last answered at a prompt. With both known, Enter at
# the menu starts recording with no further questions.
LAST_CHOICES_PATH = STATE_DIR / "recorder_choices.json"
SOURCE_LABELS = {"mic": "microphone", "system": "system audio"}
FORMATTING_LABELS = {"auto": "auto formatting", "local": "local-only formatting",
                     "heuristic": "heuristic-only formatting"}
# When the schedule says a class is on, the model starts loading as the menu appears instead
# of after Record is chosen. Tests turn this off (see tests/conftest.py), including in the
# recorder processes they launch, through the environment variable.
PRELOAD_MODEL_AT_MENU = os.environ.get("LECTURE_NOTES_PRELOAD_AT_MENU", "1") != "0"
# Both sources deliver their first audio about 1 s after the window opens, and judging one
# needs 1 s of it. A remembered source chosen sooner than this waits (only) until then.
SOURCE_CHECK_READY_SECONDS = 2.5
RECORDING_FRESH_SECONDS = 120  # a status.json heartbeat this recent means a recorder is running


def load_last_choices() -> dict:
    """{"source": "mic"|"system", "formatting": "auto"|"local"|"heuristic"}, each key present
    only when it is known and valid. Before anything has been saved, the last recording's
    settings (state/status.json) count as "last time". Never raises: an unreadable or
    hand-edited file just means the prompts are asked again."""
    try:
        try:
            saved = json.loads(LAST_CHOICES_PATH.read_text(encoding="utf-8"))
        except FileNotFoundError:
            status = telemetry_module.read_status()
            saved = {"source": status.get("source"), "formatting": status.get("formatting_mode")}
        choices = {}
        if saved.get("source") in SOURCE_LABELS:
            choices["source"] = saved["source"]
        if saved.get("formatting") in notes.FORMATTING_MODES:
            choices["formatting"] = saved["formatting"]
        # Kept here so saving the source or formatting doesn't drop it (see batching.py).
        if batching.parse_minutes(saved.get(batching.CHOICE_KEY)) is not None:
            choices[batching.CHOICE_KEY] = batching.parse_minutes(saved[batching.CHOICE_KEY])
        return choices
    except Exception:
        return {}


def save_last_choices(**changes) -> None:
    """Remembers an answer typed at a prompt. Command-line flags are never saved: they are
    one launch's override, not a new habit. Never raises."""
    try:
        choices = {**load_last_choices(), **changes}
        partial = LAST_CHOICES_PATH.with_name(LAST_CHOICES_PATH.name + ".partial")
        partial.write_text(json.dumps(choices), encoding="utf-8")
        storage.replace_with_retry(partial, LAST_CHOICES_PATH)
    except Exception:
        pass


def choose_class(args):
    if args.klass:
        cls = sched.get_class_by_code(args.klass)
        if not cls:
            print(f"No class found matching '{args.klass}'. Known classes:")
            for code, title in sched.list_all_classes():
                print(f"  {code} - {title}")
            sys.exit(1)
        return {"code": cls["code"], "title": cls["title"], "status": "manual"}

    detected = sched.find_current_class()
    if detected:
        status_msg = {
            "in_session": "currently in session",
            "starting_soon": "starting soon",
            "just_ended": "just ended",
        }[detected["status"]]
        print(c.success(f"Detected class from your schedule: {detected['code']} - {detected['title']} "
                         f"({detected['location']}, {status_msg})"))
        return detected

    print(c.warning("No class found in your schedule for right now."))
    print("Known classes:")
    codes = sched.list_all_classes()
    for i, (code, title) in enumerate(codes, 1):
        print(f"  {i}. {code} - {title}")
    choice = input("Pick a number to transcribe anyway, or press Enter to quit: ").strip()
    if not choice:
        sys.exit(0)
    try:
        code, title = codes[int(choice) - 1]
        return {"code": code, "title": title, "status": "manual"}
    except (ValueError, IndexError):
        print(c.error("Invalid choice."))
        sys.exit(1)


def choose_action(args) -> str:
    """Top-level startup menu, shown whenever no flag already decided what to do (--list,
    --resume, --study-guide, --flashcards, --dashboard etc. all return before this runs).
    Everything here is also reachable by flag; the menu exists so none of it has to be
    remembered.

    Recording uses the audio source and note formatting from last time without asking
    again, and says which on the first line; option 6 changes them and comes back here."""
    while True:
        choices = load_last_choices()
        source = getattr(args, "source", None) or choices.get("source")
        formatting = getattr(args, "formatting", None) or choices.get("formatting")
        settings = ""
        if source in SOURCE_LABELS and formatting in FORMATTING_LABELS:
            batch = choices.get(batching.CHOICE_KEY) or 0
            batch_label = f", battery batching every {batch} min" if batch else ""
            settings = f" - {SOURCE_LABELS[source]}, {FORMATTING_LABELS[formatting]}{batch_label} (as last time)"
        print(c.heading("What would you like to do?"))
        print(f"  1. Record a lecture (default){settings}")
        print("  2. Generate a study guide from a class's notes so far")
        print("  3. Quiz yourself with flashcards")
        print("  4. Open the dashboard (browse/search notes, live diagnostics)")
        print("  5. Record a lecture for a class you pick (ignores the schedule)")
        print("  6. Change the audio source, note formatting or battery batching")
        print(c.dim("  (Already listening, so nothing is missed while you choose. Options 2-4 discard it.)"))
        if not battery_batching_on(args):  # batching keeps torch out of this process entirely
            transcribe.start_dependency_preparation()
        choice = input("Choose [1]: ").strip() or "1"
        if choice != "6":
            return {"2": "study_guide", "3": "flashcards", "4": "dashboard",
                    "5": "record_pick"}.get(choice, "record")
        change_recording_settings()
        print()


def change_recording_settings() -> None:
    """Menu option 6: asks the questions again, with the current answers as the defaults."""
    current = load_last_choices()
    source = ask_source(current.get("source", "mic"))
    formatting = ask_formatting_mode(current.get("formatting", "auto"))
    batch = ask_battery_batching(current.get(batching.CHOICE_KEY, 0))
    save_last_choices(source=source, formatting=formatting, **{batching.CHOICE_KEY: batch})
    batch_label = f", battery batching every {batch} min" if batch else ", battery batching off"
    print(c.success(f"Saved: {SOURCE_LABELS[source]}, {FORMATTING_LABELS[formatting]}{batch_label}."))


def ask_battery_batching(default: int = 0) -> int:
    """0 (off) or minutes between batches. Enter keeps the current answer."""
    print("Battery batching (lets the NVIDIA GPU power down between transcription batches; the live")
    print("transcript then lags by up to the interval):")
    print("  0 = off (transcribe each 2-minute window as it finishes)")
    print(f"  {batching.MIN_MINUTES}-{batching.MAX_MINUTES} = minutes between batches "
          f"(10 is a good default, 5 for shorter, quieter batches)")
    while True:
        answer = input(f"Minutes [{default}]: ").strip()
        if not answer:
            return default
        minutes = batching.parse_minutes(answer)
        if minutes is not None:
            return minutes
        print(c.warning(f"Enter 0 or a whole number from {batching.MIN_MINUTES} to {batching.MAX_MINUTES}."))


def battery_batching_on(args) -> bool:
    """Whether this launch would record with battery batching, by the same rules the recording
    uses (--battery-batching, then the environment, then the saved setting)."""
    try:
        return batching.resolve_minutes(getattr(args, "battery_batching", None), LAST_CHOICES_PATH)[0] > 0
    except ValueError:
        return False


def start_model_early_if_class_is_on() -> bool:
    """Starts loading the transcription model as the menu appears, when the schedule says a
    class is in session, about to start or only just over - the same detection that picks
    the class to record. Not while another window is recording: a second copy of the model
    would take RAM and VRAM from the live lecture. Never raises; without it the model loads
    when Record is chosen, as before."""
    if not PRELOAD_MODEL_AT_MENU:
        return False
    try:
        detected = sched.find_current_class()
        if not detected:
            return False
        status = telemetry_module.read_status()
        if status.get("active") and time.time() - float(status.get("updated_at") or 0) < RECORDING_FRESH_SECONDS:
            return False
        transcribe.start_model_preload()
        when = {"in_session": "is in session", "starting_soon": "starts soon",
                "just_ended": "has only just ended"}.get(detected.get("status"), "is on")
        print(c.dim(f"{detected['code']} {when}, so the transcription model is loading already."))
        return True
    except Exception:
        return False


def start_preroll(args):
    """Opens audio capture for the source(s) that might be recorded, before the first prompt
    (see capture.Preroll). Never raises: a failure here only means recording starts where it
    used to, once the audio source has been chosen."""
    sources = [args.source] if args.source in ("mic", "system") else ["mic", "system"]
    try:
        return capture_module.Preroll(
            sources, lambda source, on_block: capture_module.CaptureThread(source, on_block=on_block))
    except Exception:
        return None


def pick_class() -> dict:
    """Lists every class and returns the one chosen, whatever the schedule says right now."""
    codes = sched.list_all_classes()
    print(c.heading("Which class is this lecture for?"))
    for i, (code, title) in enumerate(codes, 1):
        print(f"  {i}. {code} - {title}")
    while True:
        choice = input("Class number: ").strip()
        try:
            code, title = codes[int(choice) - 1]
            if int(choice) < 1:
                raise IndexError
            return {"code": code, "title": title, "status": "manual"}
        except (ValueError, IndexError):
            print(c.error(f"Enter a number from 1 to {len(codes)}."))


def choose_notes_class(args) -> str:
    if args.klass:
        return args.klass
    codes = sched.list_all_classes()
    print("Which class?")
    for i, (code, title) in enumerate(codes, 1):
        print(f"  {i}. {code} - {title}")
    choice = input("Choose a number: ").strip()
    try:
        code, _ = codes[int(choice) - 1]
        return code
    except (ValueError, IndexError):
        print(c.error("Invalid choice."))
        sys.exit(1)


def ask_source(default: str | None = "mic") -> str:
    """The audio source prompt. With default=None there is no safe default, so only an
    explicit 1 or 2 is accepted."""
    numbers = {"1": "mic", "2": "system"}
    print("Audio source:")
    print("  1. Microphone (in-person lecture)")
    print("  2. System audio / loopback (online lecture, e.g. Zoom)")
    if default is None:
        while True:
            choice = input("Choose 1 or 2: ").strip()
            if choice in numbers:
                return numbers[choice]
    choice = input(f"Choose [{'2' if default == 'system' else '1'}]: ").strip()
    return numbers.get(choice, default)


def remembered_source_doubt(preroll, source: str) -> str | None:
    """A reason not to reuse last time's audio source without asking, or None.

    Recording the wrong source loses the lecture (system audio in a lecture hall is pure
    silence), and both sources have been listening since the app opened. So when the one
    used last time is silent, or has delivered nothing at all, while the other has sound, the
    question is asked after all. Enter pressed within SOURCE_CHECK_READY_SECONDS of the
    window opening waits until then, so there is audio to judge (the model is loading
    meanwhile, so this rarely adds to the wait)."""
    other = "system" if source == "mic" else "mic"
    try:
        if preroll is None or not (preroll.has(source) and preroll.has(other)):
            return None
        ready = getattr(preroll, "started", time.monotonic()) + SOURCE_CHECK_READY_SECONDS
        while time.monotonic() < ready and (preroll.heard(source) is None or preroll.heard(other) is None):
            time.sleep(0.05)
        if preroll.heard(other) is True and preroll.heard(source) is not True:
            return (f"The {SOURCE_LABELS[source]} (used last time) is silent right now, but the "
                    f"{SOURCE_LABELS[other]} has sound. Which should this lecture record?")
    except Exception:
        pass
    return None


def choose_source(args, preroll=None):
    if args.source in ("mic", "system"):
        return args.source
    remembered = load_last_choices().get("source")
    doubt = remembered_source_doubt(preroll, remembered) if remembered else None
    if remembered and not doubt:
        print(c.dim(f"Audio source: {SOURCE_LABELS[remembered]} (as last time; option 6 on the menu changes it)"))
        return remembered
    if doubt:
        print(c.warning(doubt))
    source = ask_source(None if doubt else "mic")
    save_last_choices(source=source)
    return source


def ask_formatting_mode(default: str = "auto") -> str:
    numbers = {"1": "auto", "2": "local", "3": "heuristic"}
    default_number = next(number for number, mode in numbers.items() if mode == default)
    print("Note formatting:")
    print("  1. Auto - Claude CLI/API when available, falls back to local GPU model then heuristic")
    print("  2. Local only - local GPU model + heuristic only, no network calls at all (CLI/API skipped)")
    print("  3. Heuristic only - no LLM anywhere, fastest and fully deterministic")
    choice = input(f"Choose [{default_number}]: ").strip()
    return numbers.get(choice, default)


def choose_formatting_mode(args):
    if args.formatting in notes.FORMATTING_MODES:
        return args.formatting
    remembered = load_last_choices().get("formatting")
    if remembered:
        return remembered
    mode = ask_formatting_mode()
    save_last_choices(formatting=mode)
    return mode


MODEL_COUNTERS = ("repaired_pieces", "silent_pieces", "skipped_silent_pieces", "generated_tokens")


def _model_ref(model):
    try:
        return weakref.ref(model)  # never keeps an unloaded model (and its VRAM) alive
    except TypeError:
        return lambda id_=id(model): id_


def _same_model(ref, model) -> bool:
    if ref is None:
        return False
    current = ref()
    return current is model or (isinstance(current, int) and current == id(model))


class RollingTranscriber:
    """Transcribes back-to-back windows, skipping the model on silence, and counts
    consecutive silent windows for the "check the mic" warning."""

    def __init__(self, segments_fn=None):
        self.consecutive_silent_chunks = 0
        # The model call: transcribe.transcribe_chunk_segments in this process, or with battery
        # batching a transcribe_worker.ChildTranscriber's transcribe, which runs the same
        # function in the worker process.
        self.segments_fn = segments_fn

    def process(self, new_chunk: np.ndarray) -> list[dict]:
        """Returns segments (start/end/text) with timestamps relative to `new_chunk`,
        ready to pass to Session.write_chunk alongside it."""
        step = int(SILENCE_CHECK_SECONDS * audio.SAMPLE_RATE)
        if all(audio.is_silent(new_chunk[i:i + step]) for i in range(0, max(len(new_chunk), 1), step)):
            # Skip the model entirely on (near-)silence - otherwise it tends to hallucinate
            # filler rather than emitting nothing, which is what happens if the mic gets
            # muted/disconnected or the "system audio" source goes quiet while the app
            # keeps running unattended.
            self.consecutive_silent_chunks += 1
            return []
        self.consecutive_silent_chunks = 0
        return (self.segments_fn or transcribe.transcribe_chunk_segments)(new_chunk)


class SaveWorker:
    """Runs the slow part of a save (notes.format_and_save, which can block for however
    long a Claude CLI/API call takes - up to CLI_TIMEOUT_SECONDS = 180s) on a background
    thread, so an autosave doesn't stall the main loop from pulling new audio off the
    capture queue and printing/transcribing it. Confirmed live: the main loop visibly
    stopped producing new transcript lines for the whole duration of a slow autosave -
    audio itself was never lost (capture.py's own thread keeps buffering regardless of
    what the main loop is doing), but live output and the save itself both stalled.

    Jobs run strictly one at a time, in submission order (a plain queue + a single
    worker thread, not a thread pool) - two saves running concurrently could interleave
    writes to the same notes file and corrupt it. wait_idle() blocks until every
    submitted job has finished; call it before anything that reads the notes file
    (the final Ctrl+C save, full-session diarization's truncation, the condense pass)
    so none of them can run against a file a still-in-flight autosave hasn't finished
    writing to yet."""

    def __init__(self):
        self._queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True, name="save-worker")
        self._thread.start()

    def _run(self):
        while True:
            job = self._queue.get()
            try:
                job()
            except Exception as e:
                print(c.error(f"Background save failed: {e}"))
            finally:
                self._queue.task_done()

    def submit(self, job):
        self._queue.put(job)

    def has_pending(self) -> bool:
        return not self._queue.empty()

    def pending_count(self) -> int:
        return self._queue.qsize()

    def wait_idle(self):
        self._queue.join()


class TranscriptionWorker:
    """Runs RollingTranscriber.process() (the blocking model inference call) on a
    background thread, so the main loop is never stuck inside it - it can immediately go
    back to the interruptible capture.collect_chunk() wait, instead of only checking for
    a Ctrl+C/save-now keypress once the current chunk's transcription happens to finish.
    Confirmed live: that could add several real seconds of extra delay before a
    keypress registered, on top of the resolved-elsewhere autosave stall.

    Chunks are processed strictly one at a time, in submission order (single worker
    thread + ordered queue, not a thread pool) - RollingTranscriber keeps rolling state
    (the silence counter) across calls that only makes sense if
    calls happen in the same order the audio was captured; two chunks processed out of
    order, or concurrently, would corrupt that state.

    `on_result(chunk_audio, segments)` runs on the worker thread for each chunk,
    in order - the caller is expected to do its printing/session-writing/silence-check
    there. Since only this one thread ever calls it, none of that needs its own lock."""

    def __init__(self, transcriber: "RollingTranscriber", on_result, audio_reader=None, failure_path=None):
        self._transcriber = transcriber
        self._audio_reader = audio_reader
        self.failure_path = Path(failure_path) if failure_path else None
        self.failures = []
        self._scheduled_frames = 0
        self._on_result = on_result
        self._queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True, name="transcription-worker")
        self._thread.start()

    def _run(self):
        while True:
            job = self._queue.get()
            try:
                if callable(job):
                    job()
                else:
                    self.process(job)
            except Exception as e:
                print(c.error(f"Transcription worker step failed: {e}"))
            finally:
                self._queue.task_done()

    def process(self, job):
        """Transcribes one window, (offset, frames or audio), and hands its result to
        on_result. A failure is recorded in the recovery ledger, never raised. Runs on the
        worker thread: from the queue, or from a battery batch (see batching.py)."""
        offset, payload = job
        try:
            with stage('audio_read'):
                chunk_audio = self._audio_reader(offset, payload) if self._audio_reader else payload
            started = time.time()
            # Restore rolling context on inference failure; never retry result writes.
            snapshot = {key: copy.deepcopy(getattr(self._transcriber, key))
                        for key in ('consecutive_silent_chunks',)
                        if hasattr(self._transcriber, key)}
            for attempt in range(2):
                try:
                    with stage('transcription_window'):
                        segments = self._transcriber.process(chunk_audio)
                    break
                except Exception as error:
                    for key, value in snapshot.items():
                        setattr(self._transcriber, key, copy.deepcopy(value))
                    if attempt or isinstance(error, transcribe_worker.WorkerLost):
                        raise
            if self._audio_reader:
                self._on_result(chunk_audio, segments, time.time() - started,
                                offset / audio.SAMPLE_RATE)
            else:
                self._on_result(chunk_audio, segments, time.time() - started)
        except transcribe_worker.WorkerLost:
            # Battery batching's worker process went away, not this window: the scheduler puts
            # the window back in its queue. Neither retried nor recorded as a failure.
            raise
        except Exception as e:
            self.record_failure(job, e)

    def record_failure(self, job, error):
        """Lists a window that could not be transcribed in the recovery ledger (.failed.json)."""
        offset, payload = job
        self.failures.append({'offset_frames': offset,
                              'frames': payload if self._audio_reader else len(payload),
                              'error': str(error)})
        if self.failure_path:
            try:
                atomic_write(self.failure_path, json.dumps(self.failures, indent=2))
            except Exception as ledger_error:
                print(c.error(f'Could not write recovery ledger: {ledger_error}'))
        print(c.error(f"Transcription failed at {offset / audio.SAMPLE_RATE:.1f}s: {error}. "
                      "Captured audio remains available for recovery."))

    def reserve(self, chunk_audio):
        """The window's place in the recording, (offset, frames) - or (offset, audio) without
        an audio reader. Windows must be reserved in capture order."""
        offset = self._scheduled_frames
        self._scheduled_frames += len(chunk_audio)
        # A slow GPU queues offsets, not hours of float arrays in memory.
        return offset, len(chunk_audio) if self._audio_reader else chunk_audio

    def enqueue(self, job):
        self._queue.put(job)

    def submit(self, chunk_audio):
        self.enqueue(self.reserve(chunk_audio))

    def after_pending(self, callback):
        """Run a save snapshot after all audio already submitted, before later audio."""
        self._queue.put(callback)

    def has_pending(self) -> bool:
        return not self._queue.empty()

    def pending_count(self) -> int:
        return self._queue.qsize()

    def wait_idle(self):
        self._queue.join()


class SaveNowListener:
    """Background thread that watches for a keypress (Windows console only, via
    msvcrt - no Enter needed, a raw keystroke is enough) to request an immediate
    manual save. Deliberately does nothing but set an event: the actual save always
    happens on the main loop, same as autosave, so there's no risk of the listener
    thread and the main loop both touching Session/notes state at the same time.
    A no-op (start() does nothing) if msvcrt isn't available (non-Windows)."""

    def __init__(self, key: bytes = SAVE_NOW_KEY):
        self.key = key.lower()
        self.requested = threading.Event()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="save-now-listener", daemon=True)

    def start(self):
        if msvcrt is None:
            return
        self._thread.start()

    def stop(self):
        self._stop_event.set()

    def _run(self):
        while not self._stop_event.is_set():
            if msvcrt.kbhit():
                ch = msvcrt.getch()
                if ch.lower() == self.key:
                    self.requested.set()
            time.sleep(0.1)


class StopRequest:
    """Ctrl+C handling for a live recording. The first press asks the main loop to stop at
    a safe point (never mid queue/offset bookkeeping) and wakes a part-filled audio
    collection so its audio goes into the final window. Later presses don't abort
    shutdown, since that would lose the final transcription and notes. They get a message
    saying it's already stopping.

    The handler itself never prints: shutdown prints constantly, and a signal handler that
    printed while the main thread was mid-print could raise a reentrant-call error inside
    the save. A small thread prints the message instead."""

    MESSAGE = ("\nAlready stopping - finishing transcription and saving your notes. Please wait; "
               "closing this window now could lose the final notes (the audio backup is kept).")

    def __init__(self, wake_event: threading.Event):
        self.requested = threading.Event()
        self._wake = wake_event
        self._repeats = 0
        self._announce = threading.Event()
        self._closed = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="stop-feedback")
        self._thread.start()

    def handle(self, signum, frame):
        if self.requested.is_set():
            self._repeats += 1
            self._announce.set()
            return
        self.requested.set()
        self._wake.set()

    def _run(self):
        while True:
            self._announce.wait()
            self._announce.clear()
            if self._repeats:
                self._repeats = 0
                print(c.warning(self.MESSAGE))
            if self._closed.is_set():
                return

    def close(self):
        self._closed.set()
        self._announce.set()
        self._thread.join(timeout=2)


class DropoutMonitor:
    """Warns within seconds when the input signal disappears.

    A live microphone never produces exact zeros, even in a silent room: there is always
    some noise floor. Exact zeros mean the signal itself is gone - the mic was muted or the
    device dropped out. In CHEM 1450 on 2026-09-14 that happened twice for about a minute
    each, and those minutes were simply not recorded. The general silence warning (tuned
    for a dead or quiet source) takes 45s; this checks for the specific no-signal case
    every half second and also says when audio comes back."""

    ZERO_LEVEL = 1e-6          # at or below this in every sample of a block = no signal
    WARN_AFTER_SECONDS = 3.0
    BLOCK_SECONDS = 0.5

    def __init__(self, sample_rate: int, muted_check=None):
        self.sample_rate = sample_rate
        self.dropout_seconds = 0.0
        self._warned = False
        self._muted_check = muted_check  # optional read-only "is the OS mic muted?" probe

    def feed(self, samples) -> list[tuple[str, str]]:
        """Returns (level, message) pairs to show, in order."""
        messages = []
        block = max(1, int(self.BLOCK_SECONDS * self.sample_rate))
        for i in range(0, len(samples), block):
            part = samples[i:i + block]
            if not len(part):
                continue
            if float(np.max(np.abs(part))) <= self.ZERO_LEVEL:
                self.dropout_seconds += len(part) / self.sample_rate
                if not self._warned and self.dropout_seconds >= self.WARN_AFTER_SECONDS:
                    self._warned = True
                    messages.append(("error", self._lost_message()))
            else:
                if self._warned:
                    messages.append(("success", f"Microphone signal is back after {self.dropout_seconds:.0f}s "
                                                f"- that stretch wasn't recorded."))
                self.dropout_seconds = 0.0
                self._warned = False
        return messages

    def _lost_message(self) -> str:
        muted = None
        if self._muted_check is not None:
            try:
                muted = self._muted_check()
            except Exception:
                muted = None
        cause = ("Windows has the microphone muted" if muted
                 else "the audio is exactly zero, so it's muted or disconnected")
        return f"Microphone signal lost - {cause}. Nothing is being recorded until it comes back."


class CaptureWatchdog:
    """Keeps audio capture alive through a laptop sleeping or a device freezing.

    Seen live in HLTH 1320 on 2026-09-16: the laptop slept at 2:49 PM, and after it woke
    the Windows audio call inside the capture thread never returned - no error, no audio.
    The recorder kept running (and its dashboard heartbeat kept updating) for four hours
    while recording nothing, and neither silence warning fired, because both only look at
    audio that arrives. This watches for audio not arriving at all:
      - no audio for STALL_SECONDS: warn, abandon the frozen capture (keeping any audio it
        had already delivered) and open a fresh one; retry every RESTART_INTERVAL_SECONDS
        while it stays silent, and say so once audio is flowing again
      - a gap of SLEEP_GAP_SECONDS between checks means the computer itself was asleep or
        frozen: say when, since that stretch of the lecture wasn't recorded
    """

    STALL_SECONDS = 10.0
    RESTART_INTERVAL_SECONDS = 30.0
    SLEEP_GAP_SECONDS = 45.0
    POLL_SECONDS = 3.0  # longest the recording loop waits for audio before checking in

    def __init__(self, make_capture, source_label: str = "microphone", clock=time.time, existing=None):
        """`existing`: a capture that is already running (the one that has been recording
        since the app opened, see capture.Preroll); replacements still come from make_capture."""
        self._make_capture = make_capture
        self._clock = clock
        self._source_label = source_label
        if existing is not None:
            self.capture = existing
        else:
            self.capture = make_capture()
            self.capture.start()
        self.restarts = 0
        self._retired_discontinuities = 0
        self._retired_gap_times = []
        self._gap_times_taken = 0  # how many of the current capture's gap_times were handed out
        self._last_check = clock()
        self._last_restart = None
        self._reconnecting = False

    @property
    def discontinuities(self):
        return self._retired_discontinuities + getattr(self.capture, "discontinuities", 0)

    def take_gap_times(self) -> list:
        """Times of the gaps reported since the last call, across reconnects, oldest first."""
        current = getattr(self.capture, "gap_times", [])
        end = len(current)  # first: the capture thread may append while this runs
        fresh = self._retired_gap_times + current[self._gap_times_taken:end]
        self._gap_times_taken = end
        self._retired_gap_times = []
        return fresh

    def check(self) -> tuple[list[tuple[str, str]], "np.ndarray | None"]:
        """(messages to show as (level, text), audio recovered from an abandoned capture)."""
        now = self._clock()
        messages, recovered = [], None
        if now - self._last_check >= self.SLEEP_GAP_SECONDS:
            start, end = (time.strftime("%I:%M %p", time.localtime(t)).lstrip("0") for t in (self._last_check, now))
            messages.append(("warning", f"The computer was asleep or unresponsive from {start} to {end} "
                                        f"(about {max(1, round((now - self._last_check) / 60))} min) - "
                                        f"audio from that time wasn't recorded."))
        self._last_check = now

        stalled = self.capture.seconds_since_audio(now)
        if self._reconnecting and stalled < self.STALL_SECONDS and self.capture.last_audio_at:
            self._reconnecting = False
            messages.append(("success", f"Audio from the {self._source_label} is coming in again - recording resumed."))
        if stalled >= self.STALL_SECONDS and (self._last_restart is None
                                              or now - self._last_restart >= self.RESTART_INTERVAL_SECONDS):
            messages.append(("error", f"No audio has arrived from the {self._source_label} for {stalled:.0f}s - "
                                      f"the audio device stopped responding (this can happen after sleep). "
                                      f"Reconnecting..."))
            self._retired_discontinuities += getattr(self.capture, "discontinuities", 0)
            recovered = self.capture.abandon()  # first, so its thread adds no gaps after they're collected
            self._retired_gap_times += getattr(self.capture, "gap_times", [])[self._gap_times_taken:]
            self._gap_times_taken = 0
            self.capture = self._make_capture()
            self.capture.start()
            self.restarts += 1
            self._last_restart = now
            self._reconnecting = True
        return messages, recovered


class PersistedBlock:
    """A queue entry backed by the durable WAV, so a slow start cannot grow RAM."""
    def __init__(self, reader, offset, frames):
        self.reader, self.offset, self.frames = reader, offset, frames

    def __len__(self):
        return self.frames

    def __array__(self, dtype=None, copy=None):
        result = self.reader(self.offset, self.frames)
        return np.asarray(result, dtype=dtype)


class Session:
    """Tracks the running WAV recording + transcript segments for one lecture. Autosaves
    just flush plain transcript text (no diarization - see pop_pending_text for why);
    the final save at session end can instead re-diarize the WHOLE session (see
    run()'s shutdown sequence) using all_segments, which - unlike pending_segments -
    is never cleared, so it always has the complete session's transcript available.

    write_chunk() and pop_pending_text() can now run on different threads at the same
    time (chunk transcription moved to a background TranscriptionWorker, and an autosave
    can fire from the main loop while a later chunk is still being written) - _lock
    protects every read/mutation of the shared frame counters and segment lists so the
    two never corrupt each other's view of the session."""

    def __init__(self, wav_path):
        self.wav_path = wav_path
        self._sf = sf.SoundFile(str(wav_path), mode="x", samplerate=audio.SAMPLE_RATE,
                                 channels=1, subtype="FLOAT")
        self._lock = threading.RLock()
        self.session_id = wav_path.stem
        self.segments_path = wav_path.with_name(wav_path.stem + "_segments.jsonl")
        self.total_frames = 0
        self._flushed_at = time.monotonic()
        self._flushed_frames = 0
        self.last_save_frame = 0
        self.last_save_elapsed = 0.0
        self.pending_segments = []  # [{"start","end","text"}] since the last save - cleared on save
        self.all_segments = []      # every segment for the whole session - never cleared
        self.best_save_method = None  # "cli"/"api" > "gpu" > "local"; see note_saved()
        self.session_start = time.time()

    def elapsed(self):
        return time.time() - self.session_start

    def flush(self):
        with self._lock:
            self._flush_locked()

    def has_pending(self) -> bool:
        with self._lock:
            return bool(self.pending_segments)

    def persist_audio(self, block):
        """Runs on the capture thread, so it must stay quick: anything it waits for is time
        the audio device's buffer (audio.BUFFER_SECONDS) has to cover."""
        with self._lock:
            offset = self.total_frames
            self._sf.write(block)  # reaches the OS straight away: a crash of this process can't lose it
            self.total_frames += len(block)
            now = time.monotonic()
            if now - self._flushed_at >= WAV_FLUSH_SECONDS:
                self._flush_locked(now)
            return PersistedBlock(self.read_audio, offset, len(block))

    def _flush_locked(self, now=None):
        self._sf.flush()  # update the WAV header as well as the samples
        self._flushed_at = time.monotonic() if now is None else now
        self._flushed_frames = self.total_frames

    def read_audio(self, offset, frames):
        # Only the flush holds the lock. The read itself doesn't: a battery batch reads a whole
        # 120 s window, and while it held the lock the capture thread couldn't write its next
        # block, which is exactly the kind of stall that loses audio. The frames asked for are
        # already written, and nothing ever rewrites them.
        with self._lock:
            if offset + frames > self._flushed_frames and not self._sf.closed:
                self._flush_locked()
        result = self._read_wav(offset, frames)
        if len(result) != frames:
            with self._lock:  # read while a header update was half done: once more, undisturbed
                result = self._read_wav(offset, frames)
        if len(result) != frames:
            raise IOError("Audio backup is shorter than the queued chunk")
        return result

    def _read_wav(self, offset, frames):
        with sf.SoundFile(str(self.wav_path)) as source:
            source.seek(offset)
            return source.read(frames, dtype="float32")

    def record_segments(self, segments, chunk_offset):
        with self._lock:
            entries = []
            for seg in segments:
                entry = {**seg, 'start': chunk_offset + seg['start'], 'end': chunk_offset + seg['end']}
                if seg.get('words'):
                    entry['words'] = [{**word, 'start': chunk_offset + word['start'],
                                      'end': chunk_offset + word['end']} for word in seg['words']]
                entries.append(entry)
            with self.segments_path.open("a", encoding="utf-8") as handle:
                for entry in entries:
                    handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
                handle.flush()
            self.pending_segments.extend(entries)
            self.all_segments.extend(entries)

    def write_chunk(self, chunk_audio, segments):
        """Compatibility helper for offline callers; live capture persists independently."""
        with self._lock:
            offset = self.total_frames / audio.SAMPLE_RATE
            self.persist_audio(chunk_audio)
            self.record_segments(segments, offset)

    def pop_pending_text(self, run_diarization: bool = False) -> str:
        """Text-only form of take_pending(), for callers that never need to hand it back."""
        return self.take_pending(run_diarization)[0]

    def restore_pending(self, taken):
        """Puts a save window back after its save failed, so the next save writes that text
        instead of the notes silently missing it. `taken` is take_pending()'s second value."""
        if not taken:
            return
        with self._lock:
            # Sorted, because a later window may have been taken (and put back too) meanwhile.
            self.pending_segments = sorted(list(taken["segments"]) + self.pending_segments,
                                           key=lambda seg: seg["start"])
            self.last_save_frame = min(self.last_save_frame, taken["frame"])
            self.last_save_elapsed = min(self.last_save_elapsed, taken["elapsed"])

    def take_older_than(self, start: float) -> list:
        """Pending segments from before `start`: text a failed save put back after a later window
        was already queued. That later save writes them first, so the notes stay in lecture order."""
        with self._lock:
            older = [seg for seg in self.pending_segments if seg["start"] < start]
            if older:
                self.pending_segments = [seg for seg in self.pending_segments if seg["start"] >= start]
            return older

    def note_saved(self, method: str):
        """Remembers the best formatter that has written this session's notes, so an end-of-lecture
        rewrite that only reaches a lower tier leaves them alone."""
        rank = notes.METHOD_RANK.get
        if rank(method, 0) > rank(self.best_save_method, 0):
            self.best_save_method = method

    def take_pending(self, run_diarization: bool = False):
        """Returns (text, taken): the text pop_pending_text describes, plus what was taken
        so a failed save can hand it back via restore_pending().

        Returns speaker-labeled (if diarization succeeds and run_diarization=True) or
        plain transcript text for everything recorded since the last save, and resets
        the save window.

        Only the quick part (snapshotting pending segments, resetting the window) holds
        _lock - diarization (when run_diarization=True) does slow file I/O and GPU
        inference against a local snapshot instead, so it never blocks a concurrent
        write_chunk() call from a still-running TranscriptionWorker. In practice that
        never actually happens today: run_diarization=True is only ever passed for the
        final save, by which point the caller has already drained the transcription
        worker - but the snapshot-then-release pattern keeps this correct regardless of
        when it's called, not just under today's call sites.

        run_diarization defaults to False deliberately: diarization needs a complete
        clip to compute speaker segments (it can't label speakers incrementally), so
        there's no live-transcription benefit to running it on every autosave - only
        cost. Callers should only pass True for the final save at the end of a session,
        after recording has already stopped."""
        with self._lock:
            if not self.pending_segments:
                return "", None
            window_start_sec = self.last_save_elapsed
            window_start_frame = self.last_save_frame
            window_end_frame = self.total_frames
            pending_snapshot = self.pending_segments
            taken = {"segments": pending_snapshot, "frame": window_start_frame, "elapsed": window_start_sec}
            text = " ".join(seg["text"] for seg in pending_snapshot)
            self.last_save_frame = self.total_frames
            self.last_save_elapsed = self.elapsed()
            self.pending_segments = []

        if run_diarization and diarize.available() and window_end_frame > window_start_frame:
            with self._lock:
                self._flush_locked()
            clip_path = self.wav_path.with_name(self.wav_path.stem + "_clip.wav")
            try:
                with sf.SoundFile(str(self.wav_path), mode="r") as full:
                    full.seek(window_start_frame)
                    clip_data = full.read(window_end_frame - window_start_frame, dtype="float32")
                sf.write(str(clip_path), clip_data, audio.SAMPLE_RATE, subtype="FLOAT")

                diar_segments = diarize.diarize(clip_path)
                if diar_segments:
                    relative_segments = [
                        {"start": s["start"] - window_start_sec, "end": s["end"] - window_start_sec,
                         "text": s["text"]}
                        for s in pending_snapshot
                    ]
                    labeled = diarize.assign_speakers(relative_segments, diar_segments)
                    labeled_text = diarize.to_labeled_transcript(labeled)
                    if labeled_text.strip():
                        text = labeled_text
            except Exception:
                pass  # diarization is best-effort; fall back to the plain joined text
            finally:
                clip_path.unlink(missing_ok=True)

        return text, taken

    def close(self):
        with self._lock:
            if not self._sf.closed:
                self._sf.close()


MIN_FREE_DISK_GB = 2.0
MODEL_LOAD_ATTEMPTS = 3
MODEL_LOAD_RETRY_SECONDS = 5.0
STARTUP_FAILURE_LOG = STATE_DIR / "startup_failures.log"
PREFLIGHT_AUDIO_SAMPLE_SECONDS = 3.0  # long enough that a natural pause between words
                                       # doesn't get mistaken for a dead/muted mic


def _check_audio_device(source: str, capture=None) -> tuple[bool, str]:
    """Returns (blocks_startup, message). Runs concurrently with the other preflight
    checks - safe because it only touches the audio subsystem (WASAPI), no shared
    state with the GPU/model or filesystem checks."""
    try:
        if capture is not None:
            test_clip = capture.startup_sample(PREFLIGHT_AUDIO_SAMPLE_SECONDS)
        else:
            test_recorder = audio.get_recorder(source)
            with test_recorder:
                test_clip = audio.record_chunk(test_recorder, PREFLIGHT_AUDIO_SAMPLE_SECONDS)
        peak = float(np.max(np.abs(test_clip))) if test_clip.size else 0.0
        source_label = "microphone" if source == "mic" else "system audio"
        # Check sub-windows individually rather than the RMS of the whole sample - a
        # single silent instant during a longer sample would otherwise dilute a real,
        # brief utterance below the threshold even though speech was genuinely present.
        # (A too-short single sample was a real false-positive bug: on 0.5s, roughly a
        # coin flip whether it landed on a natural pause between words, even during
        # active conversation - see git history if this needs adjusting again.)
        window_frames = int(0.5 * audio.SAMPLE_RATE)
        any_sound = any(
            not audio.is_silent(test_clip[i:i + window_frames])
            for i in range(0, len(test_clip), window_frames)
        )
        if not any_sound:
            return False, c.warning(f"  Audio device opened, but picked up only silence over "
                                     f"{PREFLIGHT_AUDIO_SAMPLE_SECONDS:.0f}s (peak {peak:.4f}) - "
                                     f"check your {source_label} is unmuted/active before you start talking.")
        return False, c.success(f"  Audio device OK ({source_label}, peak level {peak:.3f})")
    except Exception as e:
        return True, c.error(f"  Audio device FAILED to open: {e}")


def _check_disk_space() -> str | None:
    try:
        usage = shutil.disk_usage(STATE_DIR)
        free_gb = usage.free / 1e9
        if free_gb < MIN_FREE_DISK_GB:
            return c.warning(f"  Low disk space: {free_gb:.1f}GB free - audio/notes backups need room.")
        return c.success(f"  Disk space OK ({free_gb:.1f}GB free)")
    except Exception:
        return None  # non-critical, skip silently if the check itself fails


def _check_transcription_model() -> tuple[bool, str]:
    """Loads Cohere Transcribe. Recording is blocked if it can't load - there's no fallback."""
    for attempt in range(MODEL_LOAD_ATTEMPTS):
        try:
            transcribe.get_model()
            return False, c.success(f"  Transcription model OK ({transcribe.backend_name()}, "
                                    f"{transcribe.device_info()})")
        except Exception as e:
            # RAM/VRAM headroom checks depend on what else is running this second (another
            # app finishing a load, a model server releasing VRAM); a short wait often clears it.
            # get_model() reports every failure as a RuntimeError, so the shortage is its cause.
            shortage = isinstance(e, MemoryError) or isinstance(e.__cause__, MemoryError)
            if shortage and attempt + 1 < MODEL_LOAD_ATTEMPTS:
                time.sleep(MODEL_LOAD_RETRY_SECONDS)
                continue
            return True, c.error(f"  Transcription model FAILED to load: {e}")


def _check_transcription_model_in_child(child) -> tuple[bool, str]:
    """Battery batching's startup check: loads the model in a transcription worker process,
    which then exits, so this process never imports torch or starts CUDA. Same guarantee as
    _check_transcription_model: recording is blocked if the model can't load."""
    for attempt in range(MODEL_LOAD_ATTEMPTS):
        try:
            child.start()
            return False, c.success(f"  Transcription model OK ({child.backend}, {child.device_desc}; "
                                    f"loaded in {child.load_seconds}s by a worker process, as each "
                                    f"battery batch will be)")
        except Exception as e:
            if isinstance(e, MemoryError) and attempt + 1 < MODEL_LOAD_ATTEMPTS:
                time.sleep(MODEL_LOAD_RETRY_SECONDS)
                continue
            return True, c.error(f"  Transcription model FAILED to load: {e}")
        finally:
            child.stop()


class PreflightFailed(RuntimeError):
    pass


_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _record_startup_failure(reasons, wav_path=None):
    """Keeps why a recording didn't start in state/startup_failures.log. The recorder window
    can close before anyone reads it, and the failures are often intermittent (RAM or GPU
    memory briefly short), so the reason has to outlive the window."""
    clean = [_ANSI.sub("", str(r)).strip() for r in reasons]
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        from health import _read_memory
        available, _ = _read_memory()
        memory = f" (RAM available {available / 2**30:.1f} GiB)"
    except Exception:
        memory = ""
    try:
        STATE_DIR.mkdir(exist_ok=True)
        with STARTUP_FAILURE_LOG.open("a", encoding="utf-8") as log:
            log.write(f"{stamp} recording did not start{memory}"
                      + (f"; audio kept in {wav_path}" if wav_path else "") + "\n")
            for reason in clean:
                log.write(f"    {reason}\n")
    except OSError:
        pass


STARTUP_TIMING_LOG = STATE_DIR / "startup_timings.jsonl"


def _record_startup_timing(entry: dict):
    """One line per launch in state/startup_timings.jsonl: how long each check took, which
    transcription runtime loaded, and how much RAM was free. Launches are usually ready in
    seconds; when one isn't, this says which part was slow. Never raises."""
    try:
        entry = {"at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), **entry}
        try:
            if "runtime" not in entry:  # battery batching passes its worker's, never loading here
                entry["runtime"] = transcribe.device_info() if entry.get("ok") else "not loaded"
        except Exception:
            pass
        try:
            from health import _read_memory
            entry["ram_available_gib"] = round(_read_memory()[0] / 2**30, 1)
        except Exception:
            pass
        with STARTUP_TIMING_LOG.open("a", encoding="utf-8") as log:
            log.write(json.dumps(entry) + "\n")
    except Exception:
        pass


def _pause_before_closing():
    """Leaves the reason on screen when the recorder runs in its own window."""
    if sys.stdin is not None and sys.stdin.isatty():
        try:
            input("Press Enter to close this window...")
        except (EOFError, KeyboardInterrupt):
            pass


class PreflightRunner:
    """Prepare model/disk checks during the class and source prompts.

    The recorder attaches its already-running capture thread before the audio
    check. Its first three persisted seconds provide device and signal validation,
    without opening a second device or discarding the sample. Local formatting
    warm-up still runs only when explicitly selected. finish() joins the checks,
    prints their results, and blocks transcription on a model/device failure;
    startup cleanup preserves the captured WAV for recovery.
    """

    def __init__(self, child_transcriber=None):
        self._executor = ThreadPoolExecutor(max_workers=4)
        self._timings = {}
        self._created = time.monotonic()
        self._child = child_transcriber  # battery batching: the model check runs in a worker process
        self._disk_future = self._executor.submit(_check_disk_space)
        if child_transcriber is None:
            self._model_future = self._executor.submit(self._timed, "model", _check_transcription_model)
        else:
            self._model_future = self._executor.submit(self._timed, "model", _check_transcription_model_in_child,
                                                       child_transcriber)
        self._audio_future = None
        self._gpu_future = None

    def _timed(self, name, check, *args):
        started = time.monotonic()
        try:
            return check(*args)
        finally:
            self._timings[name] = round(time.monotonic() - started, 2)

    def prepare_source(self, source: str):
        """Clear OS mute before the capture thread opens its one recording device."""
        if source == "mic" and not getattr(self, '_source_unmuted', False):
            # Synchronous, and must happen before the mic gets opened by the audio-device
            # check below - if muted at the OS level, this clears it first so that check
            # actually picks up real audio instead of reporting silence. Only covers
            # OS-level mute (see mic_mute.py docstring for what it can't see).
            if mic_mute.check_and_unmute() == "unmuted":
                print(c.warning("  Microphone was muted at the system level - unmuted it automatically."))
                self._source_unmuted = True
                return True  # audio captured before this moment was silence
        self._source_unmuted = True
        return False

    def start_audio_check(self, source: str):
        if self._audio_future is not None:
            return
        self.prepare_source(source)
        capture = getattr(self, '_startup_capture', None)
        self._audio_future = self._executor.submit(self._timed, "audio_check", _check_audio_device, source, capture)

    def start_gpu_warmup(self, formatting_mode: str):
        if self._gpu_future is not None:
            return
        # Only in "local" mode is this tier guaranteed to be needed - in "auto" mode
        # it's a fallback that's usually never touched (Claude CLI/API handle
        # everything), so warming it up there would just burn VRAM/startup time for
        # nothing in the common case. See gpu_formatter.warm_up() for the full reasoning.
        if formatting_mode == "local" and gpu_formatter.available():
            self._gpu_future = self._executor.submit(self._timed, "local_formatter", gpu_formatter.warm_up)

    def finish(self, source: str, formatting_mode: str) -> bool:
        self.start_audio_check(source)
        self.start_gpu_warmup(formatting_mode)

        print(c.heading("Running preflight checks..."))
        wait_started = time.monotonic()
        ok = True
        self.failures = []

        blocks, msg = self._audio_future.result()
        print(msg)
        ok = ok and not blocks
        if blocks:
            self.failures.append(msg)

        disk_msg = self._disk_future.result()
        if disk_msg is not None:
            print(disk_msg)

        blocks, msg = self._model_future.result()
        print(msg)
        ok = ok and not blocks
        if blocks:
            self.failures.append(msg)

        if self._gpu_future is not None:
            print(c.success("  Local GPU formatter warmed up and ready.")
                  if self._gpu_future.result() else
                  c.warning("  Local GPU formatter failed to warm up - will retry lazily when actually needed."))

        if diarize.available():
            print(c.warning("  Speaker diarization: ON (--diarize) - adds roughly half the "
                             "lecture's length to the Ctrl+C wait"))
        elif diarize.ENABLED:
            print(c.dim("  Speaker diarization: requested but unavailable (no HUGGINGFACE_TOKEN)"))
        else:
            print(c.dim("  Speaker diarization: off (default - measured as not worth its cost "
                         "for single-speaker lectures; pass --diarize for seminars/discussions)"))

        waited = time.monotonic() - wait_started
        parts = ", ".join(f"{name.replace('_', ' ')} {seconds:.1f}s" for name, seconds in self._timings.items())
        early = transcribe.preload_seconds()
        if early is not None:
            parts += f"; the model had started loading at the menu and took {early:.1f}s"
        print(c.dim(f"  Checks finished {waited:.1f}s after your last answer ({parts}). "
                     "Audio was being recorded the whole time."))
        entry = {"ok": ok, "waited_after_prompts": round(waited, 2),
                 "since_record_chosen": round(time.monotonic() - self._created, 2), **self._timings}
        if early is not None:
            entry["model_load_at_menu"] = early
        if self._child is not None:
            entry["runtime"] = (f"{self._child.device_desc} (worker process)"
                                if ok and self._child.device_desc else "not loaded")
        _record_startup_timing(entry)
        print()
        self._executor.shutdown(wait=False)
        return ok


def _resume_backup_paths(given: Path) -> tuple[Path, Path, str, str]:
    """Given either a *_raw.txt or a recording (.wav, or the .ogg archive.py compresses it
    to) from state/, returns (raw_log_path, audio_path, class_code, session_date) - the
    sibling backup file (which may or may not exist; the .ogg when only that is left) and the
    class/date parsed from the shared filename stem ("{CODE}_{YYYYMMDD_HHMMSS}")."""
    name = given.name
    if name.endswith("_raw.txt"):
        base = name[: -len("_raw.txt")]
    elif name.endswith((".wav", ".ogg")):
        base = name[: -len(".wav")]
    else:
        raise ValueError(f"Not a recognized backup filename: {name}")

    m = re.match(r"^(.+)_(\d{8}_\d{6})$", base)
    if not m:
        raise ValueError(f"Couldn't parse class code/timestamp from filename: {name}")
    code_slug, ts = m.groups()
    class_code = code_slug.replace("_", " ")
    session_dt = datetime.strptime(ts, "%Y%m%d_%H%M%S")
    session_date = f"{session_dt.strftime('%A, %B')} {session_dt.day}, {session_dt.strftime('%Y')}"

    directory = given.parent
    audio_path = directory / f"{base}.wav"
    if not audio_path.exists() and (directory / f"{base}.ogg").exists():
        audio_path = directory / f"{base}.ogg"
    return directory / f"{base}_raw.txt", audio_path, class_code, session_date


def _find_date_section_boundary(content: str, session_date: str) -> int:
    """Returns the byte offset where `session_date`'s "## <date>" section(s) first
    appear in `content`. Used so a resume's condense pass only touches today's content
    (any pre-crash autosaves plus the newly recovered tail) and leaves every other
    lecture date in the file untouched. Returns len(content) if that date doesn't
    appear yet (nothing to protect - the recovered section will be the first)."""
    for m in re.finditer(r"^## (.+)$", content, re.MULTILINE):
        if m.group(1).strip() == session_date:
            return m.start()
    return len(content)


def _relative_time(dt: datetime) -> str:
    seconds = (datetime.now() - dt).total_seconds()
    if seconds < 3600:
        return f"{max(1, int(seconds // 60))} min ago"
    if seconds < 86400:
        return f"{seconds / 3600:.1f} hr ago"
    days = int(seconds // 86400)
    return f"{days} day{'s' if days != 1 else ''} ago"


def _queued_window_count(wav_path: Path) -> int:
    """Windows battery batching queued but never transcribed (a crash, or no RAM at Stop)."""
    try:
        ledger = json.loads(wav_path.with_name(wav_path.stem + ".queued.json").read_text(encoding="utf-8"))
        return len(ledger.get("windows", []))
    except (OSError, ValueError, AttributeError):
        return 0


def list_session_backups():
    # A crash before the first successful transcription can leave only the WAV.
    by_session = {p.name.removesuffix("_raw.txt"): p for p in STATE_DIR.glob("*_raw.txt")}
    by_session.update({p.stem: p for suffix in ("*.ogg", "*.wav") for p in STATE_DIR.glob(suffix)
                       if re.fullmatch(r".+_\d{8}_\d{6}", p.stem)})
    backups = sorted(by_session.values(), key=lambda p: p.stat().st_mtime, reverse=True)
    if not backups:
        print("No session backups found in state/.")
        return
    print(c.heading("Session backups available to resume (most recent first):\n"))
    gap_summaries = capture_gaps.summaries()
    for backup in backups:
        try:
            raw_path, wav_path, class_code, _ = _resume_backup_paths(backup)
        except ValueError:
            continue

        m = re.search(r"(\d{8}_\d{6})", backup.name)
        when = _relative_time(datetime.strptime(m.group(1), "%Y%m%d_%H%M%S")) if m else "?"

        if wav_path.exists():
            size_mb = wav_path.stat().st_size / 1e6
            if wav_path.suffix == ".ogg":
                duration_min = sf.info(str(wav_path)).duration / 60
            else:
                duration_min = wav_path.stat().st_size / 4 / audio.SAMPLE_RATE / 60  # mono float32
            audio_note = c.success(f"~{duration_min:.0f} min audio, {size_mb:.0f}MB")
        else:
            audio_note = c.warning("no audio backup (raw transcript only)")

        queued = _queued_window_count(wav_path)
        if queued:
            audio_note += c.warning(f", {queued} window(s) never transcribed (battery batching)")
        gaps = gap_summaries.get(wav_path.stem, {}).get("gaps")
        if gaps:
            audio_note += c.warning(f", {gaps} capture gap(s) (state/capture_gaps.jsonl)")
        print(f"  {class_code:<16} {when:<12} {audio_note}")
        print(c.dim(f"    --resume \"{wav_path if wav_path.exists() else raw_path}\""))


def resume_command(recording) -> str:
    return f'python src/main.py --resume "{recording}"'


def announce_unfinished_sessions() -> None:
    """Recordings that stopped before their final notes save (the laptop powered off or the
    recorder crashed), with the exact command that rebuilds each one's notes."""
    try:
        unfinished = quick_save.unfinished_sessions(STATE_DIR)
    except Exception:
        return
    for stem, recording in unfinished:
        print(c.warning(f"{stem} stopped before its final notes save, so the end of that lecture "
                         "may be missing from the notes. Rebuild them with:"))
        print(c.info(f"  {resume_command(recording)}"))
    if unfinished:
        print()


def start_after_lecture_cleanup(class_code: str, session_id: str, formatting_mode: str) -> None:
    """Hands the after-lecture cleanup to repair.py in its own process, so it never delays this
    window closing: in "auto" mode the lecture's uncertain spots are resolved and any lecture
    Claude missed is re-formatted; in every mode finished recordings are compressed. The
    local-only modes never send notes to Claude, so they only get the housekeeping. Never
    raises: this runs during shutdown, after the notes are already safely written."""
    try:
        import repair
        if formatting_mode == "auto":
            repair.spawn_auto((class_code, session_id))
        else:
            repair.spawn_housekeeping()
        print(c.dim("Note cleanup and recording compression continue in the background."))
    except Exception:
        pass


def check_class(cls, session, tel, live=True) -> bool:
    """Warns when what's being recorded sounds like a different class (class_match.py).
    Returns True once it has warned, so the recording loop asks only until then."""
    try:
        import class_match
        text = " ".join(s["text"] for s in list(session.all_segments))
        # This lecture's own autosaved notes are already in its class's file; left in, they
        # would make any lecture look like it belongs where it was filed.
        found = class_match.suggest(text, cls["code"], exclude_session=session.session_id,
                                    min_words=class_match.LIVE_MIN_WORDS if live else class_match.MIN_WORDS,
                                    min_score=class_match.LIVE_MIN_SCORE if live else class_match.MIN_SCORE)
    except Exception:
        return False
    if not found:
        return False
    message = (f"This lecture sounds like {found['code']}, not {cls['code']}. If it is, move it after "
               f"the lecture: dashboard > {cls['code']} > Cleanup > Move.")
    print(c.warning("\n" + message))
    tel.add_event("warning", message)
    return True


def prune_backups(older_than_days: int, confirm: bool):
    """Deletes state/ backups (.wav and _raw.txt) older than `older_than_days`. Dry-run
    by default - only actually deletes when `confirm` is True, since these are the only
    recovery path (--resume) for a crashed session, so deleting them isn't reversible."""
    cutoff = time.time() - older_than_days * 86400
    candidates = sorted(
        p for pattern in ("*.wav", "*.ogg", "*_raw.txt") for p in STATE_DIR.glob(pattern)
        if p.stat().st_mtime < cutoff
    )
    if not candidates:
        print(c.info(f"No backups older than {older_than_days} day(s) found - nothing to prune."))
        return

    total_bytes = sum(p.stat().st_size for p in candidates)
    verb = "Deleting" if confirm else "Would delete"
    print(c.heading(f"{verb} {len(candidates)} backup file(s) older than {older_than_days} "
                     f"day(s), {total_bytes / 1e9:.2f}GB total:\n"))
    for p in candidates:
        print(f"  {p.name} ({p.stat().st_size / 1e6:.1f}MB)")

    if not confirm:
        print(c.warning(f"\nDry run only - nothing deleted. Re-run with --prune-backups "
                         f"--confirm to actually delete these {len(candidates)} file(s)."))
        return

    deleted = 0
    for p in candidates:
        try:
            p.unlink()
            deleted += 1
        except Exception as e:
            print(c.error(f"  Failed to delete {p.name}: {e}"))
    print(c.success(f"\nDeleted {deleted}/{len(candidates)} file(s), freed {total_bytes / 1e9:.2f}GB."))


def _pause_before_exit():
    """Keeps the console window open until a keypress before the process exits. Real
    problem when the app is launched from a shortcut/double-click rather than an
    already-open terminal: the window vanishes the instant the process exits, so a
    result printed right before returning (a quiz score, a study guide path) is never
    actually seen - confirmed live, this is why a flashcard score seemed to "not show"."""
    input("\nPress Enter to exit...")


def _resolve_class_for_llm_feature(code: str, feature: str) -> dict:
    """Shared setup for --study-guide/--flashcards: resolve the class code and confirm
    Claude CLI/API is available (both features need real cross-lecture synthesis - see
    notes.generate_study_guide/generate_flashcards for why the local model isn't used)."""
    cls = sched.get_class_by_code(code)
    if cls is None:
        print(c.error(f"No class with code '{code}' found in schedule.json."))
        print(c.info("Known classes:"))
        for known_code, title in sched.list_all_classes():
            print(f"  {known_code} - {title}")
        _pause_before_exit()
        sys.exit(1)

    if not notes.cli_available() and not os.environ.get("ANTHROPIC_API_KEY"):
        print(c.error(f"{feature} needs the Claude CLI (logged in) or "
                       "ANTHROPIC_API_KEY - neither is available right now."))
        _pause_before_exit()
        sys.exit(1)
    return cls


def run_study_guide(code: str):
    """Generates a consolidated, cross-lecture study guide for one class from all of its
    notes so far. CLI/API only - see notes.generate_study_guide for why the local model
    isn't used here."""
    cls = _resolve_class_for_llm_feature(code, "Study guide generation")

    print(c.heading(f"Building study guide for {cls['code']} - {cls['title']} "
                     f"from all notes so far..."))
    start = time.time()
    ok, reason, path = notes.generate_study_guide(cls["code"], cls["title"])
    if not ok:
        print(c.error(f"Could not generate study guide: {reason}"))
        _pause_before_exit()
        sys.exit(1)

    print(c.success(f"Study guide saved to {path} ({time.time() - start:.1f}s)."))
    _pause_before_exit()


def run_search(query: str, class_code: str | None = None):
    """Terminal-side search. The dashboard's search box hits the same search module, so
    both surfaces always agree about what a query matches."""
    import search as search_module

    if class_code and sched.get_class_by_code(class_code) is None:
        print(c.error(f"No class with code '{class_code}' found in schedule.json."))
        sys.exit(1)

    hits = search_module.search(query, class_code=class_code)
    if not hits:
        print(c.warning(f"No matches for '{query}'"
                         f"{f' in {class_code}' if class_code else ''}."))
        return

    notes_hits = [h for h in hits if h.source == "notes"]
    transcript_hits = [h for h in hits if h.source == "transcript"]
    print(c.heading(f"{len(hits)} match(es) for '{query}'"
                     f"{f' in {class_code}' if class_code else ''}\n"))

    if notes_hits:
        print(c.info(f"In your notes ({len(notes_hits)}):"))
        for h in notes_hits:
            where = f"{h.class_code} · {h.location}" + (f" · {h.section}" if h.section else "")
            print(f"  {c.dim(where)}\n    {h.text}")
        print()

    if transcript_hits:
        print(c.info(f"In raw transcripts ({len(transcript_hits)}):"))
        for h in transcript_hits[:40]:
            print(f"  {c.dim(f'{h.class_code} · {h.location} · {h.timestamp}')}\n    {h.text}")
        if len(transcript_hits) > 40:
            print(c.dim(f"  ... and {len(transcript_hits) - 40} more"))


def run_flashcards(code: str):
    """Generates a multiple-choice quiz from a class's notes so far, then runs it
    interactively in the terminal: one question at a time, immediate right/wrong feedback
    with a short explanation, and a final score. CLI/API only - see
    notes.generate_flashcards for why the local model isn't used here.

    Also exports the same question set as an Anki-importable deck (recall-style, not
    multiple-choice - see notes.export_flashcards_anki for why) - the terminal quiz is a
    one-off test of where you stand right now, the Anki export is for actual ongoing
    spaced-repetition review afterward, which Anki's scheduler already does well."""
    cls = _resolve_class_for_llm_feature(code, "Flashcard generation")

    print(c.heading(f"Building a {notes.FLASHCARD_COUNT}-question quiz for {cls['code']} - "
                     f"{cls['title']} from all notes so far..."))
    start = time.time()
    ok, reason, questions = notes.generate_flashcards(cls["code"], cls["title"])
    if not ok:
        print(c.error(f"Could not generate flashcards: {reason}"))
        _pause_before_exit()
        sys.exit(1)
    print(c.success(f"Quiz ready ({len(questions)} questions, {time.time() - start:.1f}s).\n"))

    anki_path = notes.export_flashcards_anki(cls["code"], cls["title"], questions)
    print(c.info(f"Anki-importable deck saved to {anki_path} (Anki: File > Import).\n"))

    random.shuffle(questions)
    score = 0
    answered = 0
    letters = ["A", "B", "C", "D"]

    for i, q in enumerate(questions, 1):
        # Shuffle each question's option order independently, rather than trusting the LLM
        # to vary the correct answer's position on its own (models tend toward a favorite
        # slot, e.g. always "B") - keeps the quiz from becoming guessable by pattern.
        order = list(range(4))
        random.shuffle(order)
        shuffled_options = [q["options"][j] for j in order]
        correct_letter = letters[order.index(q["correct_index"])]

        print(c.heading(f"Q{i}/{len(questions)}: ") + q["question"])
        for letter, option in zip(letters, shuffled_options):
            print(f"  {letter}. {option}")

        answer = input("Your answer (A/B/C/D, or 'q' to quit): ").strip().upper()
        if answer == "Q":
            break
        while answer not in letters:
            answer = input("Please enter A, B, C, D, or 'q' to quit: ").strip().upper()
            if answer == "Q":
                break
        if answer == "Q":
            break

        answered += 1
        if answer == correct_letter:
            score += 1
            print(c.success(f"Correct! {q['explanation']}\n"))
        else:
            print(c.error(f"Incorrect - the answer was {correct_letter}. {q['explanation']}\n"))

    if answered == 0:
        print(c.dim("No questions answered - quiz ended."))
        _pause_before_exit()
        return

    pct = 100 * score / answered
    print(c.heading("=" * 40))
    print(c.heading(f"Quiz complete! Score: {score}/{answered} ({pct:.0f}%)"))
    print(c.heading("=" * 40))
    _pause_before_exit()


def run_resume(target: str, args):
    """Recovers a crashed/interrupted session from its state/ backups: re-transcribes
    the audio backup if present (enabling diarization, since resuming only happens
    after recording has already stopped), or falls back to the raw transcript log text
    if the audio backup is missing, then formats and saves it exactly like a normal
    final save - including condensing against any content already saved for that same
    date (e.g. from autosaves that succeeded before the crash)."""
    given = Path(target)
    if not given.exists():
        print(c.error(f"Backup not found: {given}"))
        sys.exit(1)

    try:
        raw_log_path, wav_path, class_code, session_date = _resume_backup_paths(given)
    except ValueError as e:
        print(c.error(str(e)))
        sys.exit(1)

    cls_info = sched.get_class_by_code(class_code)
    class_title = cls_info["title"] if cls_info else class_code

    formatting_mode = choose_formatting_mode(args)
    print(c.heading(f"\nRecovering session for {class_code} - {class_title} ({session_date})\n"))

    transcript_text = None
    correction_path = wav_path.with_name(wav_path.stem + "_corrections.json")
    if correction_path.exists():
        # User-reviewed corrections take precedence over a fresh transcription.
        from transcripts import load_transcript
        reviewed = load_transcript(wav_path.parent, wav_path.stem)
        transcript_text = " ".join(s["text"] for s in reviewed["segments"])
        print(c.info("Using reviewed transcript corrections; original audio is unchanged."))
        if reviewed["timed"] and wav_path.exists() and diarize.available():
            diar_segments = diarize.diarize(wav_path)
            if diar_segments:
                labeled = diarize.assign_speakers(reviewed["segments"], diar_segments)
                transcript_text = diarize.to_labeled_transcript(labeled) or transcript_text
    elif wav_path.exists():
        print(c.info(f"Found audio backup ({wav_path.name}) - re-transcribing so diarization "
                      f"can run on it (safe now: recording has already stopped)..."))
        transcribe.get_model()
        transcriber = RollingTranscriber()

        chunk_frames = max(1, int(resolve_chunk_seconds(args) * audio.SAMPLE_RATE))
        all_segments = []
        offset_seconds = 0.0
        with sf.SoundFile(str(wav_path), mode="r") as source:
            if source.samplerate != audio.SAMPLE_RATE or source.channels != 1:
                raise ValueError("Recovery expects a mono 16 kHz session recording")
            while True:
                piece = source.read(chunk_frames, dtype="float32")
                if not len(piece):
                    break
                for seg in transcriber.process(piece):
                    all_segments.append({"start": offset_seconds + seg["start"],
                                         "end": offset_seconds + seg["end"], "text": seg["text"]})
                offset_seconds += len(piece) / audio.SAMPLE_RATE
        # Refresh source-linked search for recovered sessions only after transcription succeeds.
        sidecar = wav_path.with_name(wav_path.stem + "_segments.jsonl")
        atomic_write(sidecar, "".join(json.dumps(seg, ensure_ascii=False) + "\n" for seg in all_segments))
        # Windows battery batching had queued but not transcribed are part of the recording,
        # so the pass above covered them.
        wav_path.with_name(wav_path.stem + ".queued.json").unlink(missing_ok=True)
        if not raw_log_path.exists():
            atomic_write(raw_log_path, "".join(seg["text"] + "\n" for seg in all_segments))

        transcript_text = " ".join(s["text"] for s in all_segments)

        if diarize.available() and all_segments:
            print(c.info("Running speaker diarization on the recovered audio..."))
            diar_segments = diarize.diarize(wav_path)
            if diar_segments:
                labeled = diarize.assign_speakers(all_segments, diar_segments)
                labeled_text = diarize.to_labeled_transcript(labeled)
                if labeled_text.strip():
                    transcript_text = labeled_text
    elif raw_log_path.exists():
        print(c.warning(f"No audio backup found - recovering from the raw transcript log only "
                         f"({raw_log_path.name}); no diarization possible without audio."))
        parts = []
        for line in raw_log_path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^\[\d{2}:\d{2}:\d{2}\]\s?(.*)$", line)
            parts.append(m.group(1) if m else line)
        transcript_text = " ".join(p for p in parts if p.strip())
    else:
        print(c.error(f"Neither {wav_path.name} nor {raw_log_path.name} exist - nothing to recover."))
        sys.exit(1)

    if not transcript_text or not transcript_text.strip():
        print(c.warning("Nothing was transcribed from the backup - nothing to save."))
        return

    existing_notes_path = notes.notes_path(class_code)
    existing_content = existing_notes_path.read_text(encoding="utf-8") if existing_notes_path.exists() else ""
    boundary = _find_date_section_boundary(existing_content, session_date)

    path, method = notes.format_and_save(class_code, class_title, transcript_text,
                                          session_date, mode=formatting_mode,
                                          session_id=wav_path.stem, replace_session=True)
    print(c.success(f"Recovered transcript formatted and saved (method: {method})."))
    quick_save.mark_final_save_done(wav_path)  # the next launch stops pointing at this session

    if formatting_mode == "auto" and notes.cli_available():
        print(c.info("Condensing recovered notes against any earlier autosaves from the same date..."))
        ok, reason = notes.condense_session(class_code, class_title, boundary, mode=formatting_mode, session_id=wav_path.stem)
        if ok:
            print(c.success("Recovered notes condensed and cleaned up."))
        else:
            print(c.warning(f"Skipped condense: {reason}"))
    elif formatting_mode != "auto":
        print(c.dim(f"Skipped condense: formatting mode is '{formatting_mode}' (no CLI/API calls)."))
    else:
        print(c.dim("Skipped condense: Claude CLI not available."))

    print(c.info(f"Notes (markdown): {notes.notes_path(class_code)}"))


def try_full_session_diarization(cls, session: Session, session_date, session_start_offset, formatting_mode) -> bool:
    """At session end, if diarization is available, re-diarizes the WHOLE session's
    audio (not just whatever's pending since the last autosave) using session.all_segments
    - which, unlike pending_segments, holds the complete session transcript - so Q&A
    sections come out across the entire lecture instead of just the last few minutes.
    Replaces this session's whole contribution to the notes file with one clean,
    fully speaker-labeled section (discarding the plain-text autosave sections that
    already exist for it - there's nothing to condense-merge anymore since this writes
    the complete, correct version in one shot).

    Returns True if this path was used (caller should skip the normal tail-save +
    condense flow entirely); False if diarization isn't available/failed, in which
    case the caller should fall back to the standard flow; notes.KEPT_EXISTING if the
    rewrite only reached heuristic formatting and the autosaved notes were kept, in which
    case the caller saves the tail normally and doesn't try another whole-session rewrite."""
    if not diarize.available() or not session.all_segments:
        return False

    print(c.info("Running speaker diarization on the FULL session audio (not just the "
                  "final segment) so Q&A sections cover the whole lecture - this can "
                  "take a while on a long recording..."))
    diar_start = time.time()
    session.flush()
    diar_segments = diarize.diarize(session.wav_path)
    if not diar_segments:
        print(c.warning("  Full-session diarization returned nothing - falling back to a normal save."))
        return False

    labeled = diarize.assign_speakers(session.all_segments, diar_segments)
    labeled_text = diarize.to_labeled_transcript(labeled)
    if not labeled_text.strip():
        return False
    print(c.dim(f"  Diarization complete ({time.time() - diar_start:.1f}s)."))

    save_start = time.time()
    try:
        path, method = notes.format_and_save(cls["code"], cls["title"], labeled_text, session_date,
                                              mode=formatting_mode, combine_proofread=True,
                                              session_id=session.session_id, replace_session=True,
                                              existing_method=session.best_save_method)
    except Exception as error:
        # Nothing was taken from the session, so the normal end-of-lecture save still has it all.
        print(c.error(f"  The whole-lecture rewrite could not be saved ({type(error).__name__}: {error}). "
                       "Saving the rest of the lecture normally."))
        return False
    if method == notes.KEPT_EXISTING:
        print(c.warning("  The whole-lecture rewrite came out rougher than the notes saved during the "
                         "lecture, so those were kept. Saving the rest of the lecture normally."))
        return notes.KEPT_EXISTING
    print(c.success(f"  Full session formatted and saved as one clean section "
                     f"(method: {method}, {time.time() - save_start:.1f}s)."))
    return True


def run():
    parser = argparse.ArgumentParser(description="Auto-transcribe your current lecture into notes.")
    parser.add_argument("--class", dest="klass", help="Override class code, e.g. 'BIOL 1440'")
    parser.add_argument("--source", choices=["mic", "system"], help="Audio source, skips the prompt")
    parser.add_argument("--chunk", type=float, default=None,
                         help="Seconds of audio per transcription call (default: 120, tuned for Cohere)")
    parser.add_argument("--formatting", choices=notes.FORMATTING_MODES,
                         help="Note formatting mode, skips the prompt (auto/local/heuristic)")
    parser.add_argument("--list", action="store_true", help="List classes from schedule.json and exit")
    parser.add_argument("--list-sessions", action="store_true",
                         help="List session backups in state/ available to --resume")
    parser.add_argument("--resume", metavar="PATH",
                         help="Recover a crashed/interrupted session from its state/ backup "
                              "(.wav or _raw.txt path) instead of recording")
    parser.add_argument("--prune-backups", action="store_true",
                         help="Delete old state/ backups (dry-run unless --confirm is also given)")
    parser.add_argument("--older-than", type=int, default=30, metavar="DAYS",
                         help="Age threshold in days for --prune-backups (default 30)")
    parser.add_argument("--confirm", action="store_true",
                         help="Actually perform the deletion for --prune-backups (otherwise dry-run only)")
    parser.add_argument("--study-guide", metavar="CODE",
                         help="Generate a consolidated, topic-organized study guide from all of a "
                              "class's notes so far (e.g. 'PSYC 1300') and exit. Requires Claude "
                              "CLI or API - needs real synthesis across lectures, the local model "
                              "isn't reliable enough for this.")
    parser.add_argument("--flashcards", metavar="CODE",
                         help="Quiz yourself with an interactive multiple-choice flashcard session "
                              "generated from all of a class's notes so far, and exit. Same CLI/API "
                              "requirement as --study-guide.")
    parser.add_argument("--asr-runtime", choices=["auto", "nano", "hf"], default=None,
                        help="Cohere runtime (auto uses the bounded lean runtime, with reference fallback)")
    parser.add_argument("--word-alignment", choices=['auto', 'off'], default='auto',
                        help="Add local word timestamps at session end when aligner assets are installed")
    parser.add_argument("--encoder", choices=['eager', 'compile-bf16', 'compile-fp8'], default=None,
                        help="Encoder runtime (BF16 compiles single-piece batches; experimental FP8 changes some words)")
    parser.add_argument('--captions', choices=['auto', 'on', 'off'], default='auto',
                        help='Fast local provisional captions when native assets are installed. '
                             'auto: on while plugged in, off on battery (the preview keeps about two '
                             'CPU cores busy); on: always; off: never')
    parser.add_argument('--battery-batching', metavar='MINUTES', default=None,
                        help='Transcribe in batches every MINUTES (1-60; 0 or off = transcribe each window '
                             'as it finishes), unloading the model in between so the NVIDIA GPU can power '
                             'down. Default: the saved setting (menu option 6 or the dashboard), or '
                             f'{batching.ENV_VAR}; off unless set')
    parser.add_argument('--vocabulary-retry', choices=['auto', 'off'], default='auto',
                        help='Retry selected glossary near misses locally after recording')
    parser.add_argument("--diarize", action="store_true",
                         help="Enable speaker diarization (off by default: measured at ~0.55x "
                              "realtime on the whole session at Ctrl+C - ~27 min for a 50 min "
                              "lecture - to find under 2s of non-instructor speech. Worth it "
                              "for genuinely multi-voice recordings like seminars.)")
    parser.add_argument("--search", metavar="QUERY",
                         help="Search your notes (and raw transcripts) for a term and exit. "
                              "Combine with --class to search one class only.")
    parser.add_argument("--dashboard", action="store_true",
                         help="Open the web dashboards (notes browser + live diagnostics) and exit. "
                              "Runs as its own process - safe to leave open during a recording.")
    args = parser.parse_args()
    if args.asr_runtime is not None:
        os.environ['NOTE_RECORDER_ASR'] = args.asr_runtime
    if args.encoder is not None:
        os.environ['NOTE_RECORDER_ENCODER'] = args.encoder
    import alignment
    alignment.MODE = args.word_alignment
    diarize.ENABLED = args.diarize  # opt-in; see diarize.py for why it's off by default
    # A recorder that crashed while holding the lid-close action leaves it at "Do nothing".
    restored = lid_override.restore_after_crash()
    if restored:
        print(c.warning(restored))

    if args.list:
        for code, title in sched.list_all_classes():
            print(f"{code} - {title}")
        return

    if args.list_sessions:
        list_session_backups()
        return

    if args.prune_backups:
        prune_backups(args.older_than, args.confirm)
        return

    if args.resume:
        run_resume(args.resume, args)
        return

    if args.study_guide:
        run_study_guide(args.study_guide)
        return

    if args.flashcards:
        run_flashcards(args.flashcards)
        return

    if args.search:
        run_search(args.search, args.klass)
        return

    if args.dashboard:
        import dashboard
        dashboard.serve()
        return

    try:
        batching.resolve_minutes(args.battery_batching, LAST_CHOICES_PATH)  # a bad value fails here, before recording
    except ValueError as error:
        parser.error(str(error))

    announce_unfinished_sessions()

    # Listening starts before the first question is asked, so a lecture that is already under
    # way isn't lost while the menu is on screen. Choosing anything but Record drops it.
    preroll = start_preroll(args)
    # With battery batching on, the model only ever loads in a transcription worker process,
    # so nothing here may load it (or import torch) in this one.
    if not battery_batching_on(args):
        start_model_early_if_class_is_on()
    action = choose_action(args)
    if action != "record" and action != "record_pick":
        if preroll is not None:
            preroll.discard(everything=True)
        transcribe.cancel_model_preload()  # nothing to cancel unless a class was on
    elif battery_batching_on(args):
        # Menu option 6 turned batching on after the menu had started loading the model. It is
        # freed again, but this process keeps its CUDA context until the recorder exits.
        transcribe.cancel_model_preload()
    if action == "study_guide":
        run_study_guide(choose_notes_class(args))
        return
    if action == "flashcards":
        run_flashcards(choose_notes_class(args))
        return
    if action == "dashboard":
        # Blocks until Ctrl+C, same as --dashboard. Picked from the menu it takes over
        # this terminal, which is the honest behaviour: the dashboard is a long-running
        # server, not a command that finishes. Run it in its own window (or with
        # --dashboard) if you want to record at the same time.
        import dashboard
        dashboard.serve()
        return

    # Starts the checks that don't depend on any answer below (disk space, transcription model
    # load - the slowest of the four) right now, so they run during the wall-clock time
    # spent waiting on the user to answer the prompts below instead of only starting
    # once every prompt is already answered.
    # Battery batching is read once, here: the startup model check and the recording use the
    # same answer (menu option 6 above may have changed it; the command line and env still win).
    batch_minutes, batch_source = batching.resolve_minutes(args.battery_batching, LAST_CHOICES_PATH)
    child_transcriber = (transcribe_worker.ChildTranscriber(log_path=transcribe_worker.LOG_PATH)
                         if batch_minutes else None)
    preflight = PreflightRunner(child_transcriber)

    session = watchdog = None
    caption_holder = {'worker': None, 'token': None}
    def persist_for_capture(block):
        durable = session.persist_audio(block)
        worker = caption_holder['worker']
        if worker is not None:
            try:
                worker.submit(block)
            except Exception:
                pass  # provisional captions must never interrupt the durable recorder
        return durable
    try:
        cls = pick_class() if action == "record_pick" else choose_class(args)
        source = choose_source(args, preroll)
        was_muted = preflight.prepare_source(source)
        use_preroll = preroll is not None and preroll.has(source)
        # The recording's name and clock times count from its first sample, which is now
        # earlier than this moment by however much was captured while the prompts were up.
        now = datetime.now() - timedelta(seconds=preroll.held_seconds(source) if use_preroll else 0.0)
        session_date = f"{now.strftime('%A, %B')} {now.day}, {now.strftime('%Y')}"
        ts = now.strftime("%Y%m%d_%H%M%S")
        raw_log_path = STATE_DIR / f"{cls['code'].replace(' ', '_')}_{ts}_raw.txt"
        wav_path = STATE_DIR / f"{cls['code'].replace(' ', '_')}_{ts}.wav"
        existing_notes_path = notes.notes_path(cls["code"])
        session_start_offset = len(existing_notes_path.read_text(encoding="utf-8")) if existing_notes_path.exists() else 0
        session = Session(wav_path)
        keep_awake.prevent_sleep()
        early = None
        kept_seconds = 0.0
        if use_preroll:
            early, kept_seconds, recent = preroll.adopt(source, persist_for_capture)
            session.session_start -= kept_seconds
            # The audio check can use what was just captured instead of waiting 3 s for more,
            # unless the microphone was muted until a moment ago (that audio is silence).
            early.reset_startup_sample(None if was_muted else recent)
        elif preroll is not None:
            preroll.discard(everything=True)
        watchdog = CaptureWatchdog(lambda: capture_module.CaptureThread(source, on_block=persist_for_capture),
                                   source_label="microphone" if source == "mic" else "system audio",
                                   existing=early)
        capture = watchdog.capture
        preflight._startup_capture = capture
        print(c.info(f"Audio backup is recording while the model prepares: {wav_path}"))
        if kept_seconds >= 1:
            print(c.info(f"Kept the {kept_seconds:.0f}s recorded since the app opened."))
        preflight.start_audio_check(source)
        formatting_mode = choose_formatting_mode(args)
        preflight.start_gpu_warmup(formatting_mode)
        print()
        if not preflight.finish(source, formatting_mode):
            raise PreflightFailed("Preflight checks failed; captured audio is preserved for --resume.")
        resolve_chunk_seconds(args)
    except BaseException as error:
        if watchdog is not None:
            watchdog.capture.stop()
            watchdog.capture.abandon()  # suppress a late driver response after closing the WAV
        if preroll is not None:
            preroll.discard(everything=watchdog is None)
        if session is not None:
            session.close()
            print(c.warning(f"Audio preserved. Recover with --resume \"{session.wav_path}\""))
        keep_awake.allow_sleep()
        executor = getattr(preflight, '_executor', None)
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            raise
        reasons = getattr(preflight, 'failures', None) or [f"{type(error).__name__}: {error}"]
        _record_startup_failure(reasons, session.wav_path if session is not None else None)
        if isinstance(error, PreflightFailed):
            print(c.error(str(error)))
        _pause_before_closing()
        if isinstance(error, PreflightFailed):
            raise SystemExit(1) from None
        raise

    mode_descriptions = {
        "auto": "auto (Claude CLI/API -> local GPU model -> heuristic)",
        "local": "local only (GPU model -> heuristic, no network calls)",
        "heuristic": "heuristic only (no LLM anywhere)",
    }
    print(c.info(f"Note formatting: {mode_descriptions[formatting_mode]}"))

    print(c.heading(f"\nRecording from {'microphone' if source == 'mic' else 'system audio'} for "
                     f"{cls['code']} - {cls['title']}."))
    save_now_hint = (f" Press '{SAVE_NOW_KEY.decode()}' anytime to save immediately "
                      f"(also resets the autosave timer)." if msvcrt is not None else "")
    print(c.heading(f"Press Ctrl+C to stop and save notes.{save_now_hint}\n"))

    last_autosave = time.time()
    class_warned = False  # check_class has warned that this sounds like another class
    # With battery batching on, every model call goes to the transcription worker process.
    transcriber = RollingTranscriber(child_transcriber.transcribe if child_transcriber else None)
    silence_warned = False
    SILENCE_WARNING_SECONDS = 45

    save_listener = SaveNowListener()
    save_listener.start()
    save_worker = SaveWorker()

    if child_transcriber is not None:
        model_device = ((child_transcriber.device_desc or "not checked")
                        + " (separate worker process per batch)")
    else:
        model_device = transcribe.device_info()
    # Everything the diagnostics dashboard shows comes from here. Best-effort throughout:
    # a telemetry failure must never affect the recording itself (see telemetry.py).
    tel = telemetry_module.Telemetry()
    tel.start_session(class_code=cls["code"], class_title=cls["title"], source=source,
                       formatting_mode=formatting_mode, model_device=model_device,
                       notes_path=str(notes.notes_path(cls["code"])), wav_path=str(wav_path))
    tel.add_event("info", f"Recording started: {cls['code']} ({source})")
    import streaming
    import power

    def start_captions():
        import vocab
        preview_completed = []
        preview_flush = {'at': 0.0}
        token = caption_holder['token'] = object()
        def caption_event(event):
            if caption_holder['token'] is not token:
                return  # a worker already switched off; its last words don't belong on screen
            kind = event['type']
            if kind == 'caption':
                text = event.get('text', '')
                if event.get('final'):
                    preview_completed.append(text)
                    del preview_completed[:-4]
                    current = ''
                else:
                    current = text
                tel.update(caption_preview=(' '.join(preview_completed) + ' ' + current).strip()[-2000:],
                           caption_state='ready')
            elif kind == 'reset':
                preview_completed.clear()
                tel.update(caption_preview='', caption_state='restarted')
                tel.add_event('warning', 'Live preview fell behind and restarted; the audio backup remains complete.')
            elif kind == 'error':
                tel.update(caption_state='unavailable')
                tel.add_event('warning', 'Live preview: ' + event['message'])
            elif kind == 'ready':
                tel.update(caption_state='ready')
            if time.monotonic() - preview_flush['at'] >= .5:
                tel.flush()
                preview_flush['at'] = time.monotonic()
        caption_holder['worker'] = streaming.Captions(caption_event, vocab.terms_for_class(cls['code']))
        tel.update(caption_state='preparing')

    def stop_captions():
        worker = caption_holder['worker']
        caption_holder['worker'] = None  # capture stops feeding it at once
        caption_holder['token'] = None   # and its remaining events are ignored
        tel.update(caption_state='off', caption_preview='')
        if worker is not None:
            # close() can wait several seconds for the worker process; never stall the loop on it.
            threading.Thread(target=worker.close, daemon=True, name='caption-close').start()

    captions_available = streaming.available()
    captions_wanted = args.captions == 'on' or (args.captions == 'auto' and not power.on_battery())
    if args.captions == 'auto' and not captions_wanted and captions_available:
        tel.add_event('info', 'Live preview captions are off while on battery to save power '
                              '(they keep about two CPU cores busy). They turn on when you plug in. '
                              'The recording and final notes are unaffected; start with --captions on to keep them.')
    if captions_wanted and captions_available:
        start_captions()
    caption_power_checked = time.monotonic()

    def follow_power_for_captions():
        """--captions auto: captions stop when the laptop is unplugged and come back on AC."""
        on_battery = power.on_battery()
        if on_battery and caption_holder['worker'] is not None:
            stop_captions()
            message = ('Unplugged: live preview captions turned off to save battery. '
                       'The recording and final notes are unaffected.')
        elif not on_battery and caption_holder['worker'] is None:
            start_captions()
            message = 'Plugged in: live preview captions turned back on.'
        else:
            return
        print(c.dim(message))
        tel.add_event('info', message)

    # Collect short slices for controls and silence checks; transcribe only full windows.
    collect_seconds = min(5.0, args.chunk)
    window_parts = []
    # Failure-guard and token counters live on the loaded backend; report this session's share.
    # With battery batching they live on the ChildTranscriber instead: each worker process
    # reports its windows' increases and the ChildTranscriber adds them up for the lecture.
    counters = {"model": None, "seen": {}, "total": dict.fromkeys(MODEL_COUNTERS, 0)}

    def _counter_source():
        return child_transcriber if child_transcriber is not None else transcribe.loaded_model()

    def _counter_increases(model) -> dict:
        if model is None:
            return dict.fromkeys(MODEL_COUNTERS, 0)
        if not _same_model(counters["model"], model):
            first = counters["model"] is None
            counters["model"] = _model_ref(model)
            # The model the startup check loaded may carry counts from before this session.
            counters["seen"] = {name: (getattr(model, name, 0) or 0) if first else 0 for name in MODEL_COUNTERS}
        increases = {}
        for name in MODEL_COUNTERS:
            value = getattr(model, name, 0) or 0
            increases[name] = max(0, value - counters["seen"].get(name, 0))
            counters["seen"][name] = value
            counters["total"][name] += increases[name]
        return increases

    _counter_increases(_counter_source())  # this session's starting point
    # Each lecture learns its own speaking level. With battery batching this copy is the one
    # that counts: it goes to the worker with every window and comes back updated.
    transcribe.speaking_level.reset()

    def _handle_transcription_result(chunk_audio, segments, transcribe_seconds=0.0, chunk_offset=0.0):
        session.record_segments(segments, chunk_offset)
        for seg in segments:
            stamp = time.strftime("%H:%M:%S", time.localtime(session.session_start + chunk_offset + seg["start"]))
            print(f"{c.timestamp('[' + stamp + ']')} {c.transcript(seg['text'])}")
            tel.add_transcript(stamp, seg["text"])
            with open(raw_log_path, "a", encoding="utf-8") as f:
                f.write(f"[{stamp}] {seg['text']}\n")

        increases = _counter_increases(_counter_source())
        tel.record_chunk(len(chunk_audio) / audio.SAMPLE_RATE, transcribe_seconds,
                         len(segments), generated_tokens=increases["generated_tokens"])
        window_start = time.strftime("%H:%M", time.localtime(session.session_start + chunk_offset))
        if increases["repaired_pieces"]:
            tel.add_event("warning", f"Transcript guard: re-transcribed {increases['repaired_pieces']} "
                                     f"looping piece(s) in the audio from {window_start}")
        if increases["silent_pieces"]:
            tel.add_event("warning", f"Transcript guard: discarded invented text for {increases['silent_pieces']} "
                                     f"silent piece(s) in the audio from {window_start}")
        total = counters["total"]
        tel.update(guard_repaired=total["repaired_pieces"], guard_silent=total["silent_pieces"],
                   guard_skipped_silent=total["skipped_silent_pieces"])
        tel.update(consecutive_silent_chunks=transcriber.consecutive_silent_chunks,
                    queue_transcription=_transcription_backlog(),
                    queue_saves=save_worker.pending_count())
        tel.flush()


    transcription_worker = TranscriptionWorker(transcriber, _handle_transcription_result, session.read_audio,
                                              wav_path.with_suffix('.failed.json'))
    # Battery batching (off by default): windows queue up and are transcribed every few minutes
    # by a worker process that exits after each batch, so the NVIDIA GPU can power down and
    # this process never holds torch or a CUDA context. See batching.py and transcribe_worker.py.
    batcher = None
    if batch_minutes:
        def batch_notice(level, message):
            print({"error": c.error, "warning": c.warning}.get(level, c.dim)(message))
            tel.add_event(level, message)

        batcher = batching.BatchScheduler(
            transcription_worker, batch_minutes, ledger_path=wav_path.with_suffix('.queued.json'),
            telemetry=tel, notify=batch_notice, load=child_transcriber.start, unload=child_transcriber.stop)
        batcher.start()
        message = (f"Battery batching on ({batch_source}): transcribing every {batch_minutes} min in a "
                   f"worker process that exits after each batch, so the GPU can power down. The live "
                   f"transcript lags by up to {batch_minutes} min; Save and Stop transcribe everything "
                   f"queued first.")
        print(c.info(message))
        tel.add_event("info", message)
    window_target = batcher or transcription_worker  # where finished windows and save snapshots go

    def _transcription_backlog() -> int:
        return transcription_worker.pending_count() + (batcher.queued_windows() if batcher else 0)

    def _flush_window():
        """Sends everything captured since the last window to the accurate pass."""
        if window_parts:
            window_target.submit(np.concatenate(window_parts))
            window_parts.clear()

    # Ctrl+C requests shutdown; it must never interrupt queue/offset mutations.
    stop_request = StopRequest(save_listener.requested)  # wakes collection, keeping its partial audio
    stop_requested = stop_request.requested
    previous_sigint = signal.signal(signal.SIGINT, stop_request.handle)
    # Closing the lid ends the lecture the same way Ctrl+C does: stop, transcribe what's left, save.
    # Windows never lets an app veto a lid action, so while recording the lid-close action is
    # set to "Do nothing" (lid_override.py) and the sleep block (keep_awake) stays on until the
    # whole save is done. Then the user's lid setting comes back and, if the lid is still
    # closed, the laptop sleeps, hibernates or shuts down the way they set it. Lessons being
    # built are separate processes with their own sleep block, so they keep going.
    lid_events = {"closed": False, "closed_while_held": False}

    def _lid_closed():
        held = lid_hold is not None and lid_hold.engaged
        lid_events["closed"] = True
        lid_events["closed_while_held"] = lid_events["closed_while_held"] or held
        if stop_request.requested.is_set():
            message = ("Laptop lid closed - your notes are still saving; the laptop will follow "
                       "your lid setting once they're done" if held else "Laptop lid closed")
            tel.add_event("info", message)
            return
        message = "Laptop lid closed - stopping the recording and saving your notes"
        print(c.warning("\n" + message))
        tel.add_event("warning", message)
        stop_request.handle(None, None)

    def _lid_opened():
        if lid_events["closed"]:
            tel.add_event("info", "Laptop lid opened")

    lid_hold = None
    lid = lid_watch.LidWatcher(_lid_closed, _lid_opened)
    if lid.start():
        lid_hold = lid_override.LidOverride()
        if lid_hold.engage():
            tel.add_event("info", "Lid watch on: closing the lid stops the recording and saves the notes, "
                                  "then the laptop sleeps or hibernates as usual")
        elif lid_hold.original == (lid_override.DO_NOTHING, lid_override.DO_NOTHING):
            tel.add_event("info", "Lid watch on: closing the lid will stop the recording and save the notes")
        else:
            message = (f"Couldn't take over the lid-close action ({lid_hold.problem}). Closing the lid may "
                       "sleep the laptop before the notes are saved; stop the recording first.")
            print(c.warning(message))
            tel.add_event("warning", message)
    quick_save.mark_final_save_pending(wav_path)
    silent_seconds = 0.0
    reported_discontinuities = 0
    reported_priority = ""
    dropout = DropoutMonitor(audio.SAMPLE_RATE,
                             muted_check=getattr(mic_mute, "is_muted", None) if source == "mic" else None)
    try:
        while True:
            chunk_audio = capture.collect_chunk(collect_seconds, interrupt_event=save_listener.requested,
                                                max_wait_seconds=CaptureWatchdog.POLL_SECONDS)
            for err in capture.poll_errors():
                print(c.error(f"Audio device error (auto-recovering, capture continues): {err}"))

            if capture.fatal_error:
                raise RuntimeError(f"Audio backup failed; recording stopped: {capture.fatal_error}")
            watchdog_messages, recovered = watchdog.check()
            if recovered is not None and len(recovered):
                chunk_audio = recovered if chunk_audio is None else np.concatenate([chunk_audio, recovered])
            capture = watchdog.capture
            for level, message in watchdog_messages:
                print({"error": c.error, "warning": c.warning}.get(level, c.success)(message))
                tel.add_event(level, message)
            tel.update(audio_stalled_seconds=round(capture.seconds_since_audio(), 1))
            discontinuities = watchdog.discontinuities
            gap_entries = capture_gaps.record_gaps(session.session_id, watchdog.take_gap_times(),
                                                   session.session_start)
            if discontinuities > reported_discontinuities:
                where = capture_gaps.describe(gap_entries)
                tel.add_event("warning", f"Audio device reported {discontinuities - reported_discontinuities} "
                                         f"capture gap(s){' ' + where if where else ''}; Windows doesn't say how "
                                         "much audio was missed (usually a fraction of a second).")
                reported_discontinuities = discontinuities
            priority = getattr(capture, "priority", "")
            if priority and priority != reported_priority:
                # Said once per capture: "audio priority (MMCSS), no power throttling" when it worked.
                refused = "no audio priority" in priority or "unchanged" in priority
                tel.add_event("warning" if refused else "info", f"Audio capture thread: {priority}")
                reported_priority = priority
            tel.update(capture_discontinuities=discontinuities, capture_priority=priority)
            if (args.captions == 'auto' and captions_available
                    and time.monotonic() - caption_power_checked >= CAPTION_POWER_CHECK_SECONDS):
                caption_power_checked = time.monotonic()
                try:
                    follow_power_for_captions()
                except Exception as error:  # an optional preview must never end the recording
                    tel.add_event('warning', f'Live preview captions could not follow the power state: {error}')
            if chunk_audio is not None:
                step = int(SILENCE_CHECK_SECONDS * audio.SAMPLE_RATE)
                for start in range(0, len(chunk_audio), step):
                    part = chunk_audio[start:start + step]
                    silent_seconds = silent_seconds + len(part) / audio.SAMPLE_RATE if audio.is_silent(part) else 0.0
                for level, message in dropout.feed(chunk_audio):
                    print((c.error if level == "error" else c.success)(message))
                    tel.add_event(level, message)
                tel.update(silent_seconds=silent_seconds, dropout_seconds=dropout.dropout_seconds)
                if silent_seconds >= SILENCE_WARNING_SECONDS and not silence_warned:
                    message = f"No audio detected for ~{silent_seconds:.0f} seconds - check your audio source (muted? disconnected?)."
                    print(c.warning(message))
                    tel.add_event("warning", message)
                    silence_warned = True
                elif silent_seconds == 0:
                    silence_warned = False
                window_parts.append(chunk_audio)
                if sum(len(p) for p in window_parts) >= int(args.chunk * audio.SAMPLE_RATE):
                    _flush_window()

            if stop_requested.is_set():
                raise KeyboardInterrupt

            # The diagnostics dashboard's buttons land here - same two actions the
            # terminal offers ('s' and Ctrl+C), just arriving from another process.
            # Routed through the identical code paths rather than duplicated, so the
            # two front-ends can't drift apart in behaviour.
            dashboard_command = telemetry_module.take_command()
            if dashboard_command == "save_now":
                save_listener.requested.set()
                tel.add_event("info", "Save requested from dashboard")
            elif dashboard_command == "stop":
                tel.add_event("info", "Stop requested from dashboard")
                raise KeyboardInterrupt

            if save_listener.requested.is_set():
                save_listener.requested.clear()
                if stop_requested.is_set():
                    raise KeyboardInterrupt  # Ctrl+C just woke collection; not a save request
                _flush_window()  # a manual save cuts the window short
                print(c.autosave("\nSave requested - transcribing the latest audio, then saving..."))
                def save_requested_audio():
                    if session.has_pending():
                        _save(cls, session, session_date, formatting_mode, note="(manual save)",
                              save_worker=save_worker, telemetry=tel)
                window_target.after_pending(save_requested_audio)
                last_autosave = time.time()  # reset either way - that's what was asked for
                continue

            if batcher is not None:
                batcher.tick()
                tel.update(queue_transcription=_transcription_backlog())

            if chunk_audio is None:
                continue  # nothing captured yet (e.g. very start) - keep waiting

            if time.time() - last_autosave > AUTOSAVE_EVERY_SECONDS and session.has_pending():
                # Printed the instant this kicks off, not just when it finishes - the
                # save itself runs on save_worker's background thread now, so without
                # this it could look like nothing was happening for however long that
                # takes, then a "Saved..." line would just appear out of nowhere.
                print(c.autosave("\n(autosaving in background...)"))
                tel.add_event("info", "Autosave started (background)")
                _save(cls, session, session_date, formatting_mode, note="(autosave)",
                      save_worker=save_worker, telemetry=tel)
                last_autosave = time.time()
                if not class_warned:
                    class_warned = check_class(cls, session, tel)
    except KeyboardInterrupt:
        print(c.autosave("\nStopping - wrapping up your notes now, this can take a moment..."))
    finally:
        try:
            shutdown_start = time.time()
            notes_complete = True  # False when part of the lecture needs --resume; keeps its marker
            tel.mark_stopping()  # the dashboard stops offering Save/Stop; nothing reads commands now

            def _step(msg):
                print(c.heading(f"[{time.time() - shutdown_start:5.1f}s] ") + c.info(msg))

            # The lid watch keeps running until the save is done: whether the lid is still
            # closed then decides if the laptop sleeps afterwards.
            save_listener.stop()

            _step("Stopping audio capture...")
            capture.stop()
            if caption_holder['worker'] is not None:
                caption_holder['worker'].close()
                caption_holder['worker'] = None
            print(c.dim("  capture thread stopped."))
            # Logged now, before the slow part of shutdown, so it survives a stop that never finishes.
            capture_gaps.record_gaps(session.session_id, watchdog.take_gap_times(), session.session_start)
            gap_summary = capture_gaps.record_summary(session.session_id, watchdog.discontinuities,
                                                      session.total_frames / audio.SAMPLE_RATE,
                                                      time.time() - session.session_start)
            if gap_summary["gaps"]:
                print(c.warning(f"  {gap_summary['gaps']} capture gap(s) this lecture; times in "
                                f"{capture_gaps.LOG_PATH}"))

            # Drain any chunks still queued for background transcription before touching
            # `transcriber` directly below (tail-audio processing) or reading
            # session.all_segments further down - RollingTranscriber's rolling state
            # (overlap audio, recent text) only makes sense processed in capture order, and
            # a still-in-flight chunk's segments wouldn't be in the session yet otherwise.
            if transcription_worker.has_pending():
                _step("Waiting for background transcription to catch up...")
            tail_audio = capture.drain_available()
            if tail_audio is not None and len(tail_audio) > 0:
                window_parts.append(tail_audio)
            _flush_window()  # the partly filled last window plus the tail, as one accurate pass
            if batcher is not None:
                queued = batcher.queued_windows()
                if queued:
                    _step(f"Transcribing the {queued} queued window(s) (battery batching)...")
                untranscribed = batcher.finish()
                if untranscribed:
                    notes_complete = False
                    message = (f"{untranscribed} audio window(s) could not be transcribed before stopping "
                               f"({batcher.note}). The audio is safe; run --resume \"{wav_path}\" later.")
                    print(c.error(message))
                    tel.add_event("error", message)
            transcription_worker.wait_idle()
            if transcription_worker.failures:
                notes_complete = False
                message = f'{len(transcription_worker.failures)} audio window(s) need recovery. Run --resume "{wav_path}" after this session.'
                print(c.error(message))
                tel.add_event('error', message)

            if save_worker.has_pending():
                _step("Waiting for a still-in-flight background autosave to finish...")
            save_worker.wait_idle()  # nothing below this point may run against the notes file
                                      # until every prior background autosave has actually written it

            # Lid closed: the unformatted text goes into the notes now, before the slow steps
            # below, in case the laptop loses power before the formatted save finishes.
            if lid_events["closed"] and session.has_pending():
                with session._lock:
                    unsaved = " ".join(seg["text"] for seg in session.pending_segments)
                if quick_save.write_draft(notes.notes_path(cls["code"]), cls["code"], cls["title"],
                                          session.session_id, session_date, unsaved,
                                          resume_hint=resume_command(wav_path)):
                    _step("Lid closed: saved the unformatted transcript to the notes first.")
                    tel.add_event("info", "Saved the unformatted end of the lecture to the notes; "
                                          "formatting it now")
            final_saved = True  # False once a final save fails; the draft and marker then stay

            import vocab
            import vocabulary_retry
            accepted_retries = 0
            if args.vocabulary_retry != 'off' and session.all_segments:
                terms = vocab.terms_for_class(cls['code'])
                if terms and any(vocabulary_retry.target(s['text'], terms) for s in session.all_segments):
                    _step('Checking selected vocabulary against the saved audio...')
                    transcribe.unload_model()
                    retry_result = vocabulary_retry.retry_session(session, terms)
                    accepted_retries = retry_result['accepted']
                    tel.add_event('warning' if retry_result['reason'] else 'info',
                                  f"Vocabulary retry: {retry_result['accepted']} accepted out of "
                                  f"{retry_result['attempted']}. {retry_result['reason'] or ''}")

            if alignment.available() and session.all_segments:
                _step('Adding word timestamps to the saved transcript...')
                transcribe.unload_model()  # inference is drained; alignment gets its own GPU budget
                alignment_result = alignment.align_session(session)
                tel.add_event('warning' if alignment_result['failed'] else 'info',
                              f"Word alignment: {alignment_result['aligned']} pieces, "
                              f"{alignment_result['failed']} skipped. {alignment_result['reason'] or ''}")

            used_full_diarization = False
            full_rewrite_kept = False  # a rewrite fell back to heuristics; another would too
            if diarize.available() and session.all_segments:
                full_result = try_full_session_diarization(
                    cls, session, session_date, session_start_offset, formatting_mode)
                full_rewrite_kept = full_result == notes.KEPT_EXISTING
                used_full_diarization = full_result is True
            if accepted_retries and not used_full_diarization and not full_rewrite_kept:
                _step('Saving the complete transcript with verified vocabulary corrections...')
                try:
                    _, method = notes.format_and_save(cls['code'], cls['title'],
                        ' '.join(s['text'] for s in session.all_segments), session_date,
                        mode=formatting_mode, session_id=session.session_id, replace_session=True,
                        existing_method=session.best_save_method)
                except Exception as error:
                    method = None
                    message = (f"The corrected whole-lecture rewrite could not be saved ({type(error).__name__}: "
                               f"{error}). Saving the rest of the lecture normally.")
                    print(c.error("  " + message))
                    tel.add_event("error", message)
                if method == notes.KEPT_EXISTING:
                    print(c.warning("  The rewrite came out rougher than the notes saved during the lecture, "
                                     "so those were kept. Saving the rest of the lecture normally."))
                elif method is not None:
                    session.pending_segments = []
                    used_full_diarization = True

            if not used_full_diarization:
                if session.pending_segments:
                    n_pending = len(session.pending_segments)
                    _step(f"Formatting and saving the final segment ({n_pending} transcribed chunk(s))...")
                    save_start = time.time()
                    # A failed save keeps its text pending, so a retry writes the same window. Most
                    # failures are brief: the notes file open in another program, or a busy lock.
                    saved = False
                    for attempt in range(FINAL_SAVE_ATTEMPTS):
                        if attempt:
                            _step(f"Retrying the final save ({attempt + 1} of {FINAL_SAVE_ATTEMPTS})...")
                            time.sleep(FINAL_SAVE_RETRY_SECONDS)
                        if _save(cls, session, session_date, formatting_mode, is_final=False, telemetry=tel):
                            saved = True
                            break
                    if saved:
                        print(c.dim(f"  final save completed in {time.time() - save_start:.1f}s."))
                    else:
                        final_saved = False
                        message = (f"The final notes save failed, so part of this lecture is not in the notes yet. "
                                   f"The transcript is safe in {raw_log_path}; rebuild the notes with "
                                   f'--resume "{wav_path}".')
                        print(c.error(message))
                        tel.add_event("error", message)
                else:
                    _step("Nothing pending to save (already flushed by the last autosave).")
            if final_saved:
                if quick_save.remove_draft(notes.notes_path(cls["code"]), session.session_id) and notes_complete:
                    quick_save.mark_final_save_done(wav_path)
            session.close()

            elapsed_min = session.elapsed() / 60
            print(c.success(f"\nRecording done - captured ~{elapsed_min:.1f} minutes of lecture."))

            if used_full_diarization:
                print(c.dim("Skipped condense pass: full-session formatting already wrote one clean "
                             "section covering the whole lecture - nothing left to merge."))
            elif formatting_mode != "auto":
                print(c.dim(f"Skipped condense pass: formatting mode is '{formatting_mode}' (no CLI/API calls)."))
            elif notes.cli_available():
                _step("Reviewing this session's notes with Claude CLI (condensing duplicate autosave "
                      "sections, cleaning up formatting)...")
                condense_start = time.time()
                # Condense only this session; keep earlier same-day recordings intact.
                ok, reason = notes.condense_session(cls["code"], cls["title"], 0, mode=formatting_mode,
                                                    session_id=session.session_id)
                if ok:
                    print(c.success(f"  Notes condensed and cleaned up ({time.time() - condense_start:.1f}s)."))
                else:
                    print(c.warning(f"  Skipped condense pass: {reason}"))
            else:
                print(c.dim("Skipped condense pass: Claude CLI not available."))

            total_shutdown = time.time() - shutdown_start
            print(c.heading(f"\nAll done ({total_shutdown:.1f}s from Ctrl+C to finish)."))
            print(c.info(f"Notes (markdown): {notes.notes_path(cls['code'])}"))
            print(c.dim(f"Raw transcript backup: {raw_log_path}"))
            print(c.dim(f"Audio backup: {wav_path}"))

            tel.add_event("info", f"Session ended after {session.elapsed()/60:.1f} min")
            tel.end_session()  # dashboard flips to "idle" and disables its controls

            if not class_warned:
                check_class(cls, session, tel, live=False)
            start_after_lecture_cleanup(cls["code"], session.session_id, formatting_mode)  # last: it
            # can never delay or endanger saving the notes
        finally:
            capture.stop()
            if caption_holder['worker'] is not None:
                caption_holder['worker'].close()
                caption_holder['worker'] = None
            session.close()
            # The local formatter is a child owned by this recorder run.  Stop it
            # explicitly after all final saves/condensing are complete; its Windows
            # Job Object is the backstop if the console is closed too abruptly for
            # this finally block or Python's atexit handlers to run.
            gpu_formatter.stop_server()
            lid_closed_now = lid.state == lid_watch.LID_CLOSED
            lid.stop()
            import power
            lid_action = lid_override.settle(lid_hold, lid_closed_now, lid_events["closed_while_held"],
                                             power.on_battery)
            if lid_hold is not None and lid_hold.engaged:
                print(c.error(f"Couldn't put your lid-close setting back ({lid_hold.problem}). "
                              "It's put back the next time the recorder or dashboard starts."))
            keep_awake.allow_sleep()  # only now: a lid-close during the save must not suspend it
            if lid_action != lid_override.DO_NOTHING:
                name = lid_override.ACTION_NAMES[lid_action]
                print(c.info(f"Lid is closed - the notes are saved, so the laptop will {name} now."))
                tel.add_event("info", f"Notes saved with the lid closed: carrying out the lid action ({name})")
            tel.end_session()
            signal.signal(signal.SIGINT, previous_sigint)
            stop_request.close()
            if lid_action != lid_override.DO_NOTHING:
                outcome = lid_override.carry_out(lid_action)  # last: everything is written and restored
                if "failed" in outcome or "still on" in outcome:
                    print(c.error(f"The lid action didn't work ({outcome}). The laptop is still on."))


def _save(cls, session: Session, session_date, mode, note="", is_final=False,
          save_worker: "SaveWorker | None" = None, telemetry=None):
    """pop_pending_text() always runs synchronously on the calling thread right now, so
    it correctly snapshots whatever's pending at this instant - the actual slow work
    (format_and_save's CLI/API/file-write call) is handed to `save_worker` when given,
    so the main loop can immediately go back to transcribing instead of blocking on it.
    Pass save_worker=None (the final Ctrl+C save does this) to run it synchronously
    instead - at that point there's no more live output to keep flowing anyway, and the
    caller needs it to have actually finished before moving on to condensing.

    A synchronous save returns whether it was written. A failed save hands its text back to
    the session, so the next save (or the final one) writes it rather than leaving a hole."""
    def do_save():
        save_started = time.time()
        text, window = full_text, taken
        if window:
            # An earlier save that failed after this window was taken put its text back; it is
            # older than this window, so it goes in front of it.
            older = session.take_older_than(window["segments"][0]["start"])
            if older:
                text = " ".join(seg["text"] for seg in older) + " " + text
                window = {**window, "segments": older + list(window["segments"])}
        # On battery, a mid-lecture save proofreads and formats in ONE Claude call instead of two:
        # every Claude CLI launch costs ~0.3-0.7 GB and a burst of CPU, and the notes come out the
        # same. Proofreading is not skipped: the final save doesn't redo earlier windows.
        import power
        combine = not is_final and power.on_battery()
        try:
            path, method = notes.format_and_save(cls["code"], cls["title"], text, session_date, mode=mode,
                                                 combine_proofread=combine, session_id=session.session_id)
        except Exception as error:
            session.restore_pending(window)
            message = (f"Notes save failed ({type(error).__name__}: {error}). That part of the "
                       "transcript is kept and goes into the next save.")
            print(c.error(message))
            if telemetry is not None:
                telemetry.add_event("error", message)
                telemetry.flush()
            return False
        fell_back = notes.last_fallback_reason if method in ("gpu", "local") else None
        session.note_saved(method)
        if telemetry is not None:
            telemetry.record_save(method, time.time() - save_started)
            telemetry.add_event("success" if method in ("cli", "api") else "warning",
                                 f"Saved via {method} in {time.time() - save_started:.1f}s {note}".strip()
                                 + (f" - {fell_back}" if fell_back else ""))
            telemetry.flush()
        chose_this_mode = mode != "auto"
        tag, colorize = {
            "cli": (" [formatted with Claude Code CLI]", c.success),
            "api": (" [formatted with Claude API]", c.success),
            "gpu": (" [formatted with local GPU model]" if chose_this_mode
                    else f" [formatted with local GPU model - {fell_back or 'Claude CLI/API unavailable'}]", c.warning),
            "local": (" [heuristic local formatting]" if chose_this_mode and not fell_back
                      else f" [heuristic local formatting - {fell_back or 'Claude CLI/API/GPU model unavailable'}]", c.warning),
            "none": ("", c.dim),
        }[method]
        note_colored = c.autosave(note) if note else ""
        print(colorize(f"Saved notes to {path}{tag}") + (f" {note_colored}" if note_colored else ""))
        return True

    # Taking the pending text and queueing its save is one step. Autosave runs on the main
    # loop and a manual save on the transcription worker; if one were preempted between
    # the two, a later snapshot could be queued first and write newer notes above older.
    with _SAVE_ORDER_LOCK:
        full_text, taken = session.take_pending(run_diarization=is_final)
        if save_worker is not None:
            save_worker.submit(do_save)
            return None
    return do_save()


_SAVE_ORDER_LOCK = threading.Lock()


if __name__ == "__main__":
    run()
