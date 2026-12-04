"""Battery batching: transcribe every few minutes, so the NVIDIA GPU can power down in between.

Normally the recorder keeps Cohere Transcribe loaded on CUDA for the whole lecture and
transcribes each 120 s window as soon as it is captured. While the model is resident the GPU
never powers down, which costs about 5 W on battery plus driver bursts (measured
2026-12-01 on the MSI Vector 16 HX, see README "MAX POWER SAVING (battery)").

With batching on, finished windows are queued instead. Every N minutes (default 10) a batch
starts a transcription worker process (transcribe_worker.py), which loads the model;
every queued window is transcribed in order through exactly the same code path as before, and
the worker exits. The recorder process itself never imports torch or touches CUDA while
batching is on. Unloading the model inside the recorder (as this did until 2026-12-03) let
the GPU reach device state D3, but the process kept an empty CUDA context, which kept the
dGPU indicator light on all lecture and held about 1.46 GB of RAM between batches. Window
boundaries, decoding settings and output are unchanged; only the timing moves, so the live
transcript can lag by up to one interval.

RAM safety (C:\\AI\\AGENTS.md): before each worker starts, available physical RAM must cover
a whole worker (LOAD_RAM_BYTES) plus a 1 GiB margin. If it doesn't, nothing starts: windows
stay queued and the next interval tries again. After MAX_DEFERRALS failed attempts in a row
the recorder gives up on batching for the rest of the lecture and keeps one worker running,
with the model loaded, as it does without batching, and says so on the Diagnostics page.
Workers start and stop on the one transcription thread, and a new one never starts while an
earlier one is still exiting.

A worker that crashes, hangs past its hard timeout or is stopped by its RAM watchdog loses
nothing: the window it was on and every window after it go back in the queue for the next
batch. A window that loses the worker twice in a row goes to <recording>.failed.json instead,
like a window whose transcription raised, so one bad window can't hold up the rest.

The WAV on disk is always the source of truth. Queued windows are only (offset, length)
pairs into it, also written to <recording>.queued.json, so a crash loses nothing: --resume
re-transcribes the whole recording.
"""
import json
import os
import threading
import time
from pathlib import Path

STATE_DIR = Path(__file__).resolve().parent.parent / "state"
CHOICES_PATH = STATE_DIR / "recorder_choices.json"   # shared with main.LAST_CHOICES_PATH
ENV_VAR = "LECTURE_NOTES_BATTERY_BATCH_MINUTES"
CHOICE_KEY = "battery_batch_minutes"
DEFAULT_MINUTES = 10
MIN_MINUTES, MAX_MINUTES = 1, 60

# Host RAM a whole transcription worker takes at its peak: a fresh process importing torch,
# starting CUDA and loading the model. Measured 2026-12-04 on two batches of real lecture
# audio: peak working set 1.78 GB (the in-process path kept 1.68 GB resident between batches).
# Rounded up; the 1 GiB margin AGENTS.md asks for comes on top.
LOAD_RAM_BYTES = 2 * 2**30
RAM_MARGIN_BYTES = 2**30
MAX_DEFERRALS = 3                 # failed attempts in a row before keeping the model loaded
KEPT_LOADED_RETRY_SECONDS = 60.0  # a load that failed after falling back retries this often
MAX_WINDOW_LOSSES = 2             # a window the worker is lost on this often goes to .failed.json
FINAL_RAM_WAIT_SECONDS = 120.0    # at Stop, how long to wait for RAM before leaving it to --resume
FINAL_RAM_POLL_SECONDS = 5.0


def parse_minutes(value):
    """0 for off, 1-60 for on, None if `value` means neither. Accepts ints and strings
    ("off", "0", "on" = the default interval, "10")."""
    if isinstance(value, bool):
        return DEFAULT_MINUTES if value else 0
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("off", "false", "no", ""):
            return 0
        if text in ("on", "true", "yes"):
            return DEFAULT_MINUTES
        try:
            value = float(text)
        except ValueError:
            return None
    if isinstance(value, (int, float)):
        if value == 0:
            return 0
        if MIN_MINUTES <= value <= MAX_MINUTES and float(value).is_integer():
            return int(value)
    return None


def _read_choices(path) -> dict:
    try:
        saved = json.loads(Path(path).read_text(encoding="utf-8"))
        return saved if isinstance(saved, dict) else {}
    except (OSError, ValueError):
        return {}


def saved_minutes(path=None) -> int:
    """The interval saved from the recorder menu or the dashboard; 0 (off) when unset."""
    return parse_minutes(_read_choices(path or CHOICES_PATH).get(CHOICE_KEY, 0)) or 0


def env_minutes():
    """The environment override, or None when it isn't set (or isn't valid)."""
    raw = os.environ.get(ENV_VAR)
    return None if raw is None else parse_minutes(raw)


def resolve_minutes(cli_value=None, path=None) -> tuple[int, str]:
    """(minutes, where it came from): --battery-batching, then the environment variable, then
    the saved setting. 0 means off, which is the default."""
    if cli_value is not None:
        minutes = parse_minutes(cli_value)
        if minutes is None:
            raise ValueError(f"--battery-batching takes 0 (off) or {MIN_MINUTES}-{MAX_MINUTES} minutes")
        return minutes, "command line"
    from_env = env_minutes()
    if from_env is not None:
        return from_env, ENV_VAR
    return saved_minutes(path), "saved setting"


def save_minutes(minutes: int, path=None) -> None:
    """Writes the setting next to the recorder's other remembered choices, keeping them."""
    import storage
    path = Path(path or CHOICES_PATH)
    choices = {**_read_choices(path), CHOICE_KEY: minutes}
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(choices), encoding="utf-8")
    storage.replace_with_retry(partial, path)


# -- dashboard routes (GET/POST /api/battery-batching) ---------------------------------

def settings_status() -> dict:
    minutes = saved_minutes()
    return {"on": minutes > 0, "minutes": minutes or DEFAULT_MINUTES, "default_minutes": DEFAULT_MINUTES,
            "min_minutes": MIN_MINUTES, "max_minutes": MAX_MINUTES, "env_override": env_minutes(),
            "env_var": ENV_VAR}


def set_setting(payload: dict) -> dict:
    """{"on": bool, "minutes"?: int}. Applies to the next recording, not one already running."""
    on = payload.get("on")
    if not isinstance(on, bool):
        raise ValueError('"on" must be true or false')
    minutes = payload.get("minutes", saved_minutes() or DEFAULT_MINUTES)
    if isinstance(minutes, bool) or parse_minutes(minutes) in (None, 0):
        raise ValueError(f"minutes must be a whole number from {MIN_MINUTES} to {MAX_MINUTES}")
    save_minutes(int(minutes) if on else 0)
    status = settings_status()
    if not on:
        status["minutes"] = int(minutes)
    return status


def available_ram() -> int:
    from health import _read_memory
    return _read_memory()[0]


def _default_load() -> bool:
    """In-process model (tests and tools; the recorder passes a ChildTranscriber's start)."""
    import transcribe
    loading = transcribe.loaded_model() is None
    transcribe.get_model()
    return loading


def _default_unload():
    import transcribe
    transcribe.unload_model()


class BatchScheduler:
    """Sits between the recorder's window flush and its TranscriptionWorker.

    submit() and after_pending() mirror the worker's own methods. tick() runs on the main loop
    every few seconds and starts a batch when one is due; the batch itself runs on the
    worker thread, in order with everything else the worker does.

    `load` and `unload` start and stop whatever transcribes: the recorder passes a
    transcribe_worker.ChildTranscriber's start and stop (and routes its transcriber's model
    call to that child); the defaults load the model in this process, for tests and tools.
    `load` returns whether it started anything (False: already running)."""

    def __init__(self, worker, interval_minutes, *, ledger_path=None, telemetry=None, notify=None,
                 load=None, unload=None, available_ram=None, clock=time.monotonic,
                 wall=time.time, ram_needed=LOAD_RAM_BYTES + RAM_MARGIN_BYTES,
                 max_deferrals=MAX_DEFERRALS):
        self.worker = worker
        self.interval = float(interval_minutes) * 60
        self.interval_minutes = interval_minutes
        self.ledger_path = Path(ledger_path) if ledger_path else None
        self.telemetry = telemetry
        self._notify = notify
        self._load = load or _default_load
        self._unload = unload or _default_unload
        self._available_ram = available_ram
        self._clock, self._wall = clock, wall
        self.ram_needed = ram_needed
        self.max_deferrals = max_deferrals
        self._lock = threading.RLock()
        self._held = []          # ("window", (offset, payload)) or ("callback", fn), in order
        self._running = 0        # windows in the batch on the worker right now
        self.in_flight = False
        self.mode = "batching"   # or "kept_loaded" after the fallback
        self.deferrals = 0
        self.note = ""
        self.batches = 0
        self.last = {}
        self.next_due = clock() + self.interval
        self._now_requested = False  # a manual save asked for a batch before it was due
        self._lost_offset, self._losses = None, 0  # the window the worker was last lost on

    # -- recorder side ----------------------------------------------------------------

    def start(self):
        """Frees anything the startup check left loaded, so the GPU can power down straight away."""
        self.worker.after_pending(self._unload_safely)
        self._publish(flush=True)

    def submit(self, chunk_audio):
        item = self.worker.reserve(chunk_audio)
        with self._lock:
            self._held.append(("window", item))
            self._write_ledger()
        if self.mode == "kept_loaded":
            # Each window goes to the running worker straight away, as a batch of one, so a
            # worker lost on it puts it back in the queue like any other batch.
            self.tick()
        self._publish()

    def after_pending(self, callback):
        """A manual save: runs after every window already submitted. While batching, it also
        asks for a batch now, so Save transcribes what's queued before saving."""
        with self._lock:
            if self.mode == "kept_loaded" and not self._held and not self.in_flight:
                self.worker.after_pending(callback)
                return
            self._held.append(("callback", callback))
            self._now_requested = True
        self.tick()

    def queued_windows(self) -> int:
        with self._lock:
            return self._running + sum(1 for kind, _ in self._held if kind == "window")

    def queued_frames(self) -> int:
        with self._lock:
            return sum(_frames(payload) for kind, payload in self._held if kind == "window")

    def tick(self):
        """Starts a batch if one is due and RAM allows. Never blocks on the batch itself."""
        with self._lock:
            due = self._clock() >= self.next_due
            if self.in_flight or not self._held or not (due or self._now_requested):
                self._publish()
                return
            self._now_requested = False
            if self.mode == "batching":
                available = self._safe_available()
                if available is not None and available < self.ram_needed:
                    # Only the regular schedule counts toward giving up on batching; an early
                    # batch for a manual save that can't run just saves what's transcribed.
                    self._defer(f"waiting for memory: {available / 2**30:.1f} GB available, "
                                f"a batch needs {self.ram_needed / 2**30:.1f} GB", counts=due)
                    return
            self._release(unload=self.mode == "batching")
        self._publish()

    def finish(self, sleep=time.sleep, wait_seconds=FINAL_RAM_WAIT_SECONDS) -> int:
        """Stop: transcribes everything still queued, then returns how many windows could not
        be (normally 0). Waits up to `wait_seconds` for RAM; whatever is left stays in the
        ledger for --resume. Leaves the model unloaded."""
        self.worker.wait_idle()
        deadline = self._clock() + wait_seconds
        while True:
            with self._lock:
                if not any(kind == "window" for kind, _ in self._held):
                    break
                if self.mode == "batching":
                    available = self._safe_available()
                    if available is not None and available < self.ram_needed:
                        if self._clock() >= deadline:
                            self.note = (f"not enough memory to transcribe the last "
                                         f"{self.queued_windows()} window(s); recover them with --resume")
                            break
                        self.note = (f"waiting for memory to transcribe the last windows: "
                                     f"{available / 2**30:.1f} GB available, needs "
                                     f"{self.ram_needed / 2**30:.1f} GB")
                        self._publish(flush=True)
                        sleep(FINAL_RAM_POLL_SECONDS)
                        continue
                self._release(unload=True, final=True)
            self.worker.wait_idle()
            with self._lock:
                left = any(kind == "window" for kind, _ in self._held)
            if left:  # the load failed
                if self._clock() >= deadline:
                    break
                sleep(FINAL_RAM_POLL_SECONDS)
        with self._lock:
            remaining = sum(1 for kind, _ in self._held if kind == "window")
            self._held = [item for item in self._held if item[0] == "window"]  # saves: the final save covers them
            self._write_ledger()
        self._unload_safely()  # the kept-loaded worker, or one a failed final batch left
        self._publish(flush=True)
        return remaining

    def remaining_windows(self) -> list[dict]:
        with self._lock:
            return [{"offset_frames": payload[0], "frames": _frames(payload)}
                    for kind, payload in self._held if kind == "window"]

    # -- internals ---------------------------------------------------------------------

    def _safe_available(self):
        try:
            return (self._available_ram or available_ram)()
        except Exception:
            return None  # can't read it (not Windows): the loader's own RAM guard still applies

    def _say(self, level, message):
        if self._notify is not None:
            try:
                self._notify(level, message)
            except Exception:
                pass

    def _defer(self, reason, counts=True):
        """Called with the lock held. Leaves the windows queued for the next interval. Saves
        that were waiting on this batch run now, with the text transcribed so far: the queued
        windows' text goes into a later save, after it (saves keep lecture order)."""
        callbacks = [payload for kind, payload in self._held if kind == "callback"]
        self._held = [item for item in self._held if item[0] == "window"]
        for callback in callbacks:
            self.worker.after_pending(callback)
        if counts:
            self.deferrals += 1
            self.next_due = self._clock() + self.interval
        if self.deferrals >= self.max_deferrals:
            self._fall_back(reason)
            return
        self.note = f"batch postponed ({reason}); retrying in {self.interval_minutes:g} min"
        self._write_ledger()
        self._say("warning", f"Battery batching: {self.note}. The audio is safe on disk.")
        self._publish(flush=True)

    def _fall_back(self, reason):
        self.mode = "kept_loaded"
        self.next_due = self._clock()  # from now on windows go to the worker as they come
        self.note = (f"kept the model loaded for the rest of the lecture after {self.deferrals} "
                     f"postponed batches ({reason}); the GPU stays on")
        self._say("warning", f"Battery batching: {self.note}.")
        if not self.in_flight and self._held:
            self._release(unload=False)
        self._publish(flush=True)

    def _release(self, unload, final=False):
        """Called with the lock held: hands every queued item to the worker as one batch."""
        items, self._held = self._held, []
        self._running = sum(1 for kind, _ in items if kind == "window")
        self.in_flight = True
        self.worker.after_pending(lambda: self._run_batch(items, unload, final))

    def _run_batch(self, items, unload, final):
        """On the worker thread: load, transcribe every window in order, unload."""
        from transcribe_worker import WorkerLost
        started = self._clock()
        try:
            loaded = self._load()
        except Exception as error:
            reason = f"the model could not load ({type(error).__name__}: {error})"
            with self._lock:
                self._held[0:0] = items
                self._running = 0
                self.in_flight = False
                if final:
                    self.note = reason
                elif self.mode == "batching":
                    self._defer(reason)
                else:
                    self.next_due = self._clock() + KEPT_LOADED_RETRY_SECONDS
                    self.note = f"{reason}; retrying in {KEPT_LOADED_RETRY_SECONDS:.0f}s"
                    self._say("error", f"Battery batching: {self.note}. The audio is safe on disk.")
                self._write_ledger()
            self._publish(flush=True)
            return
        loaded = True if loaded is None else bool(loaded)
        load_seconds = self._clock() - started
        windows = 0
        lost = None
        try:
            for index, (kind, payload) in enumerate(items):
                if kind == "window":
                    try:
                        self.worker.process(payload)
                    except WorkerLost as error:
                        lost = (index, error)
                        break
                    windows += 1
                    with self._lock:
                        self._running = max(0, self._running - 1)
                        self._lost_offset, self._losses = None, 0
                else:
                    try:
                        payload()
                    except Exception as error:
                        self._say("error", f"Save after a batch failed: {error}")
                self._publish()
        finally:
            if lost is not None:
                self._unload_safely()  # it has gone already; this only forgets it
                with self._lock:
                    self._handle_lost(items, *lost, final=final)
                    self._write_ledger()
                self._publish(flush=True)
            else:
                self._finish_batch(unload, loaded, started, load_seconds, windows)

    def _finish_batch(self, unload, loaded, started, load_seconds, windows):
        if unload and self.mode == "batching":
            self._unload_safely()
        # In kept-loaded mode most "batches" are one more window for the running worker.
        counts = self.mode == "batching" or loaded
        with self._lock:
            self._running = 0
            self.in_flight = False
            self.deferrals = 0
            if counts:
                self.batches += 1
                self.last = {"load_seconds": round(load_seconds, 1), "windows": windows,
                             "seconds": round(self._clock() - started, 1), "at": self._wall()}
            if self.mode == "batching":
                self.note = ""
                self.next_due = self._clock() + self.interval
            else:
                self.next_due = self._clock()  # the next window goes to the worker at once
            self._write_ledger()
        if counts:
            self._say("info", f"Battery batch {self.batches}: model loaded in {load_seconds:.1f}s, "
                              f"{windows} window(s) transcribed in {self.last['seconds']:.1f}s total"
                              + ("; model unloaded" if unload and self.mode == "batching" else ""))
        self._publish(flush=True)

    def _handle_lost(self, items, index, error, final):
        """Called with the lock held, after the worker was lost on items[index] (a window).
        That window and everything after it go back to the front of the queue, in order,
        unless the worker has now been lost on that same window MAX_WINDOW_LOSSES times in a
        row: then it goes to the failure ledger (--resume recovers it) and the rest carry on."""
        rest = list(items[index:])
        offset = rest[0][1][0]
        memory = getattr(error, "memory", False)  # the RAM watchdog: not the window's fault
        self._running = 0
        self.in_flight = False
        if not memory:
            self._losses = self._losses + 1 if self._lost_offset == offset else 1
            self._lost_offset = offset
        if not memory and self._losses >= MAX_WINDOW_LOSSES:
            _, payload = rest.pop(0)
            record = getattr(self.worker, "record_failure", None)
            if record is not None:
                record(payload, f"the transcription worker was lost on this window "
                                f"{self._losses} times ({error})")
            self._lost_offset, self._losses = None, 0
            self._held[0:0] = rest
            self._now_requested = any(kind == "window" for kind, _ in self._held)
            self.note = (f"one window stopped the transcription worker {MAX_WINDOW_LOSSES} times "
                         f"({error}); it is listed for --resume and the rest carry on")
            self._say("error", f"Battery batching: {self.note}.")
            return
        self._held[0:0] = rest
        reason = f"the transcription worker was lost ({error})"
        if final:
            self.note = reason
        elif self.mode == "batching":
            self._defer(reason)
        else:
            self.next_due = self._clock() + KEPT_LOADED_RETRY_SECONDS
            self.note = f"{reason}; retrying in {KEPT_LOADED_RETRY_SECONDS:.0f}s"
            self._say("error", f"Battery batching: {self.note}. The audio is safe on disk.")

    def _unload_safely(self):
        try:
            self._unload()
        except Exception as error:
            self._say("warning", f"Battery batching: unloading the model failed ({error})")

    def _write_ledger(self):
        if self.ledger_path is None:
            return
        try:
            windows = self.remaining_windows()
            if not windows and not self._running:
                self.ledger_path.unlink(missing_ok=True)
                return
            from storage import atomic_write
            atomic_write(self.ledger_path, json.dumps(
                {"note": "Audio windows recorded but not transcribed yet (battery batching). "
                         "The recording holds them; --resume re-transcribes it.",
                 "windows": windows}, indent=2))
        except Exception:
            pass  # the WAV is the record; the ledger is only a pointer into it

    def status(self) -> dict:
        with self._lock:
            now = self._clock()
            due = None if not self._held or self.in_flight else self._wall() + max(0.0, self.next_due - now)
            return {"mode": self.mode, "interval_minutes": self.interval_minutes,
                    "queued_windows": self.queued_windows(),
                    "queued_seconds": round(self.queued_frames() / 16000),
                    "running": self.in_flight, "next_batch_at": due, "deferrals": self.deferrals,
                    "max_deferrals": self.max_deferrals, "note": self.note, "batches": self.batches,
                    "last": dict(self.last)}

    def _publish(self, flush=False):
        if self.telemetry is None:
            return
        try:
            self.telemetry.update(battery_batching=self.status())
            if flush:
                self.telemetry.flush()
        except Exception:
            pass


def _frames(payload) -> int:
    """A held window's length: (offset, frames) when the worker reads from the WAV, else
    (offset, array)."""
    value = payload[1]
    return int(value) if isinstance(value, (int, float)) else len(value)
