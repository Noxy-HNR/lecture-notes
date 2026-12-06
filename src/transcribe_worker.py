"""Battery batching's transcription worker: one short-lived child process per batch.

Between batches the recorder used to keep torch and an empty CUDA context in its own process
after unloading the model. Measured 2026-12-03 on the MSI Vector 16 HX: that alone keeps the
dGPU indicator light on for the whole lecture (it goes off seconds after the last process
holding a CUDA session exits) and held about 1.46 GB of private memory between batches. With
battery batching on, the recorder never imports torch: each batch starts this module as a
child process, which loads the model, transcribes the batch's windows and exits.

The child runs exactly the same code as the in-process path, transcribe.transcribe_chunk_segments,
with the same decoding settings. Only the model call moves: the recorder still reads each
window from the WAV, applies its silence gate, writes the segments and keeps every ledger.

Protocol. Parent to child on stdin: one JSON line per message, followed for a window by its
samples as little-endian float32. Child to parent on stdout: one JSON line per message. The
child points file descriptor 1 (and the Windows standard-output handle) at stderr before
loading anything, so a library that prints can't corrupt the protocol; stderr goes to
state/transcribe_worker.log.

    -> {"type": "start", "performance_path": ...}
    <- {"type": "ready", "backend": ..., "device": ..., "load_seconds": ...}
       or {"type": "error", "message": ..., "memory": bool}, then the child exits
    -> {"type": "window", "frames": N, "sample_rate": 16000, "speaking_level": [...]} + samples
    <- {"type": "result", "segments": [...], "counters": {...}, "speaking_level": [...], "seconds": ...}
       or {"type": "failed", "message": ...}: that window raised; the child carries on
    -> {"type": "exit"}: the child exits at once

State that lives in the transcription module across windows (transcribe.speaking_level, the
stock-phrase guard's record of how loud the lecturer is) stays in the recorder. It goes out
with every window and comes back with every result, so a child that is killed and replaced
part-way through a batch carries on exactly where the last one stopped. The model's guard and
token counters come back as per-window increases and add up here, so the Diagnostics totals
are the same as with the model in the recorder.

Failures. A child that dies, stops answering within its hard timeout, or is stopped by the RAM
watchdog raises WorkerLost from transcribe(); battery batching then puts the window, and every
window after it, back in its queue. A child is never started while an earlier one is still
exiting (C:\\AI\\AGENTS.md: starting a second model process while one is stuck is what crashed
this PC), and every child is tied to the recorder with a kill-on-close job object, so closing
the recorder window ends it too.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # before numpy: see main.py

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = ROOT / "state" / "transcribe_worker.log"
LOG_MAX_BYTES = 2 * 2**20

COUNTERS = ("repaired_pieces", "silent_pieces", "skipped_silent_pieces", "generated_tokens")

# Hard timeouts. A load is torch import, CUDA start-up, the weights and decoder-graph capture:
# 11-25 s at the startup check on AC power, slower with the GPU held at its lowest clocks on
# battery. A window's real-time factor is usually well under 0.1, but the loop guard's
# re-decode and the battery clocks can make one many times slower, so the limit scales
# with the window's length: 120 s of audio may take up to 8 minutes before it counts as hung.
LOAD_TIMEOUT_SECONDS = 300.0
WINDOW_TIMEOUT_BASE_SECONDS = 120.0
WINDOW_TIMEOUT_PER_AUDIO_SECOND = 3.0
EXIT_TIMEOUT_SECONDS = 30.0       # a clean exit takes about a second
KILL_WAIT_SECONDS = 20.0          # after TerminateProcess, how long to wait before calling it stuck

# RAM watchdog while a child is alive (AGENTS.md): stop it if available RAM stays under the
# floor for this long. Its windows stay queued.
WATCHDOG_FLOOR_BYTES = int(0.8 * 2**30)
WATCHDOG_SECONDS = 5.0
WATCHDOG_POLL_SECONDS = 1.0


class WorkerLost(RuntimeError):
    """The child died, hung or was stopped. Unlike an ordinary transcription error, nothing
    about the window itself failed: battery batching puts it back in the queue."""

    def __init__(self, message, memory=False):
        super().__init__(message)
        self.memory = memory  # stopped by the RAM watchdog, not by anything the window did


def available_ram() -> int:
    from health import _read_memory
    return _read_memory()[0]


def interpreter() -> tuple[str, dict]:
    """The Python to start a worker with, and the environment it needs. In a venv on Windows,
    sys.executable is a small launcher that starts the real interpreter as a second process, so
    the process we'd hold, time out and watch would be the launcher, not the one with the
    model in it. Like multiprocessing, start the base interpreter directly and tell it which
    venv it belongs to."""
    base = getattr(sys, "_base_executable", None)
    if (os.name == "nt" and sys.prefix != sys.base_prefix and base and Path(base).is_file()
            and Path(base).resolve() != Path(sys.executable).resolve()):
        return base, {"__PYVENV_LAUNCHER__": sys.executable}
    return sys.executable, {}


def default_command() -> list[str]:
    """How the child is started. -B: no .pyc writes into src/ from a background process."""
    return [interpreter()[0], "-B", str(Path(__file__).resolve())]


# Every child this module has started that hasn't been seen to exit, across instances: a new
# one never starts while any of them is still alive.
_children = []
_children_lock = threading.Lock()


def _previous_child_running() -> bool:
    with _children_lock:
        _children[:] = [p for p in _children if p.poll() is None]
        return bool(_children)


class ChildTranscriber:
    """The recorder's side of one transcription worker process at a time.

    start() spawns a child and waits until its model has loaded, transcribe() is a drop-in for
    transcribe.transcribe_chunk_segments, and stop() asks the child to exit (and kills it if it
    doesn't). All three run on the recorder's single transcription thread; only the preflight
    check uses its own instance, before recording starts."""

    def __init__(self, *, command=None, env=None, ram_needed=None, available_ram=None,
                 speaking_level=None, log_path=None, load_timeout=LOAD_TIMEOUT_SECONDS,
                 window_timeout=(WINDOW_TIMEOUT_BASE_SECONDS, WINDOW_TIMEOUT_PER_AUDIO_SECOND),
                 exit_timeout=EXIT_TIMEOUT_SECONDS, watchdog_floor=WATCHDOG_FLOOR_BYTES,
                 watchdog_seconds=WATCHDOG_SECONDS):
        self.command = command
        self.env = env
        if ram_needed is None:
            import batching
            ram_needed = batching.LOAD_RAM_BYTES + batching.RAM_MARGIN_BYTES
        self.ram_needed = ram_needed
        self._available_ram = available_ram
        self._speaking_level = speaking_level
        self.log_path = Path(log_path) if log_path else None
        self.load_timeout = load_timeout
        self.window_timeout = window_timeout
        self.exit_timeout = exit_timeout
        self.watchdog_floor = watchdog_floor
        self.watchdog_seconds = watchdog_seconds
        self.process = None
        self._job = None
        self._lines = None
        self._lost_reason = None
        self._lost_memory = False
        self.backend = None        # "cohere-transcribe", from the last child that loaded
        self.device_desc = None    # e.g. "cuda/bfloat16/nano/bulk"
        self.load_seconds = None
        self.spawns = 0
        for name in COUNTERS:      # session totals, read like a backend's by main._counter_increases
            setattr(self, name, 0)

    # -- lifecycle --------------------------------------------------------------------------

    @property
    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def start(self) -> bool:
        """Spawns a child and waits for its model to load. Returns False if one is already
        running. Raises MemoryError when RAM is short (before spawning, or from the child's
        own check) and RuntimeError for any other failure; no child is left behind either way."""
        if self.alive:
            return False
        self._reap()
        if _previous_child_running():
            raise RuntimeError("an earlier transcription worker is still exiting; not starting another")
        available = self._safe_available()
        if available is not None and available < self.ram_needed:
            raise MemoryError(f"{available / 2**30:.1f} GB RAM available, a transcription worker "
                              f"needs {self.ram_needed / 2**30:.1f} GB")
        self._spawn()
        try:
            self._send({"type": "start", "performance_path": _performance_path()})
            message = self._receive(self.load_timeout, "loading the model")
        except WorkerLost as lost:
            self.kill()
            raise (MemoryError if lost.memory else RuntimeError)(f"transcription worker: {lost}") from None
        if message.get("type") != "ready":
            self.kill()
            error = MemoryError if message.get("memory") else RuntimeError
            raise error(message.get("message") or f"unexpected reply {message.get('type')!r}")
        self.backend = message.get("backend")
        self.device_desc = message.get("device")
        self.load_seconds = message.get("load_seconds")
        return True

    def stop(self) -> None:
        """Asks the child to exit, then kills it if it hasn't within exit_timeout."""
        process = self.process
        if process is None:
            return
        if process.poll() is None:
            try:
                self._send({"type": "exit"})
            except OSError:
                pass
            try:
                process.wait(timeout=self.exit_timeout)
            except subprocess.TimeoutExpired:
                self.kill()
                return
        self._reap()

    def kill(self) -> None:
        """Ends the child now. If it doesn't exit (stuck in kernel I/O), it stays on the list
        of running children and no new one starts until it has gone."""
        process = self.process
        if process is None:
            return
        if process.poll() is None:
            try:
                process.kill()
                process.wait(timeout=KILL_WAIT_SECONDS)
            except (OSError, subprocess.TimeoutExpired):
                pass
        self._reap()

    # -- transcription ---------------------------------------------------------------------

    def transcribe(self, audio, sample_rate=16000) -> list[dict]:
        """Same contract as transcribe.transcribe_chunk_segments. Raises WorkerLost if the
        child is gone or hangs (it is killed first), RuntimeError if the window itself failed."""
        import numpy as np
        if not self.alive:
            reason = self._lost_reason or "no transcription worker is running"
            self._reap()
            raise WorkerLost(reason, memory=self._lost_memory)
        samples = np.ascontiguousarray(audio, dtype="<f4")
        seconds = len(samples) / sample_rate
        base, per_second = self.window_timeout
        timeout = base + per_second * seconds
        # A write can only block on a child that has stopped reading; the timer ends it then.
        timer = threading.Timer(timeout, self._kill_for, (f"no answer within {timeout:.0f}s",))
        timer.daemon = True
        timer.start()
        try:
            self._send({"type": "window", "frames": len(samples), "sample_rate": sample_rate,
                        "speaking_level": self._levels()}, payload=samples.tobytes())
            message = self._receive(timeout, f"transcribing {seconds:.0f}s of audio")
        except WorkerLost:
            self.kill()
            raise
        finally:
            timer.cancel()
        kind = message.get("type")
        if kind == "failed":
            raise RuntimeError(message.get("message") or "transcription failed in the worker")
        if kind != "result":
            self.kill()
            raise WorkerLost(f"unexpected reply {kind!r} from the transcription worker")
        for name, increase in (message.get("counters") or {}).items():
            if name in COUNTERS:
                setattr(self, name, getattr(self, name) + int(increase))
        self._set_levels(message.get("speaking_level"))
        return message.get("segments") or []

    # -- internals --------------------------------------------------------------------------

    def _safe_available(self):
        try:
            return (self._available_ram or available_ram)()
        except Exception:
            return None  # can't read it (not Windows): the child's own RAM guard still applies

    def _spawn(self):
        import queue
        env = dict(os.environ)
        env.update(interpreter()[1])
        env.update(self.env or {})
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        log = self._open_log()
        try:
            self.process = subprocess.Popen(
                self.command or default_command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=log if log is not None else subprocess.DEVNULL, env=env,
                cwd=str(Path(__file__).resolve().parent),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        finally:
            if log is not None:
                log.close()  # the child has its own handle now
        with _children_lock:
            _children.append(self.process)
        self.spawns += 1
        self._lost_reason, self._lost_memory = None, False
        try:
            from gpu_formatter import _attach_windows_kill_job
            self._job = _attach_windows_kill_job(self.process)
        except Exception:
            self._job = None  # the stdin pipe still ends the child when the recorder goes
        self._lines = queue.Queue()
        process, lines = self.process, self._lines

        def read():
            try:
                for line in process.stdout:
                    lines.put(line)
            except (OSError, ValueError):
                pass
            lines.put(None)

        threading.Thread(target=read, daemon=True, name="transcribe-worker-reader").start()
        threading.Thread(target=self._watch, args=(process,), daemon=True,
                         name="transcribe-worker-ram-watchdog").start()

    def _open_log(self):
        if self.log_path is None:
            return None
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            if self.log_path.exists() and self.log_path.stat().st_size > LOG_MAX_BYTES:
                self.log_path.unlink()
            log = self.log_path.open("ab")
            log.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} transcription worker starting\n".encode())
            log.flush()
            return log
        except OSError:
            return None

    def _watch(self, process):
        """The RAM watchdog: stops the child if available RAM stays below the floor."""
        low_since = None
        while process.poll() is None:
            available = self._safe_available()
            now = time.monotonic()
            if available is not None and available < self.watchdog_floor:
                low_since = low_since if low_since is not None else now
                if now - low_since >= self.watchdog_seconds:
                    self._kill_for(f"available RAM stayed under {self.watchdog_floor / 2**30:.1f} GB "
                                   f"for {self.watchdog_seconds:.0f}s", process=process, memory=True)
                    return
            else:
                low_since = None
            time.sleep(WATCHDOG_POLL_SECONDS)

    def _kill_for(self, reason, process=None, memory=False):
        process = process or self.process
        if process is None or process.poll() is not None:
            return
        if process is self.process:
            self._lost_reason, self._lost_memory = reason, memory
        try:
            process.kill()
        except OSError:
            pass

    def _send(self, header, payload=b""):
        process = self.process
        if process is None or process.poll() is not None:
            raise WorkerLost(self._lost_reason or "the transcription worker has exited",
                             memory=self._lost_memory)
        try:
            process.stdin.write(json.dumps(header).encode("utf-8") + b"\n")
            if payload:
                process.stdin.write(payload)
            process.stdin.flush()
        except (OSError, ValueError) as error:
            raise WorkerLost(self._lost_reason or f"the transcription worker stopped reading ({error})",
                             memory=self._lost_memory) from None

    def _receive(self, timeout, doing) -> dict:
        import queue
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._kill_for(f"no answer within {timeout:.0f}s while {doing}")
                raise WorkerLost(self._lost_reason or f"timed out while {doing}")
            try:
                line = self._lines.get(timeout=min(remaining, 1.0))
            except queue.Empty:
                continue
            if line is None:
                code = self.process.poll() if self.process is not None else None
                raise WorkerLost(self._lost_reason or f"the transcription worker exited while {doing}"
                                 + (f" (exit code {code})" if code is not None else ""),
                                 memory=self._lost_memory)
            try:
                return json.loads(line)
            except ValueError:
                continue  # not a protocol line; the child keeps stdout clean, but never trust it

    def _reap(self):
        """Forgets a child that has exited. One that hasn't stays on the module's list."""
        process = self.process
        if process is None:
            return
        if process.poll() is not None:
            for stream in (process.stdin, process.stdout):
                try:
                    stream.close()
                except Exception:
                    pass
            try:
                from gpu_formatter import _close_windows_job
                _close_windows_job(self._job)
            except Exception:
                pass
            self._job = None
        self.process = None

    def _levels(self) -> list:
        level = self._speaking_level_object()
        return [float(value) for value in level.levels]

    def _set_levels(self, values):
        if values is None:
            return
        level = self._speaking_level_object()
        level.levels.clear()
        level.levels.extend(float(value) for value in values)

    def _speaking_level_object(self):
        if self._speaking_level is None:
            import transcribe
            return transcribe.speaking_level
        return self._speaking_level


def _performance_path():
    try:
        import performance
        return str(performance.PATH)
    except Exception:
        return None


# == the child ===============================================================================

def _protocol_output():
    """Keeps the real stdout for protocol lines and points everything else at stderr: Python's
    sys.stdout, the C runtime's file descriptor 1, and the Windows standard-output handle that
    native libraries write to directly."""
    protocol = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    if os.name == "nt":
        try:
            import ctypes
            import msvcrt
            ctypes.windll.kernel32.SetStdHandle(-11, msvcrt.get_osfhandle(2))  # STD_OUTPUT_HANDLE
        except Exception:
            pass
    return protocol


def _read_exact(handle, size) -> bytearray:
    data = bytearray()
    while len(data) < size:
        block = handle.read(size - len(data))
        if not block:
            raise EOFError("the recorder closed the pipe in the middle of a window")
        data.extend(block)
    return data


def _json_default(value):
    if hasattr(value, "item"):
        return value.item()  # numpy scalars
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def serve() -> int:
    """The child's main loop. Returns the exit code."""
    protocol = _protocol_output()
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    def emit(message):
        protocol.write(json.dumps(message, default=_json_default).encode("utf-8") + b"\n")

    stdin = sys.stdin.buffer
    line = stdin.readline()
    if not line:
        return 0
    start = json.loads(line)
    if start.get("performance_path"):
        import performance
        performance.PATH = Path(start["performance_path"])

    import numpy as np
    import transcribe
    began = time.monotonic()
    try:
        model = transcribe.get_model()
    except BaseException as error:
        cause = error.__cause__ if error.__cause__ is not None else error
        emit({"type": "error", "message": str(error),
              "memory": isinstance(error, MemoryError) or isinstance(cause, MemoryError)})
        return 1
    emit({"type": "ready", "backend": getattr(model, "name", "unknown"),
          "device": transcribe.device_info(), "load_seconds": round(time.monotonic() - began, 2)})

    while True:
        line = stdin.readline()
        if not line:
            return 0  # the recorder has gone
        message = json.loads(line)
        if message.get("type") == "exit":
            return 0
        if message.get("type") != "window":
            emit({"type": "failed", "message": f"unknown request {message.get('type')!r}"})
            continue
        frames = int(message["frames"])
        samples = np.frombuffer(_read_exact(stdin, frames * 4), dtype="<f4")
        level = transcribe.speaking_level
        level.levels.clear()
        level.levels.extend(float(value) for value in message.get("speaking_level") or [])
        before = {name: getattr(model, name, 0) or 0 for name in COUNTERS}
        began = time.monotonic()
        try:
            segments = transcribe.transcribe_chunk_segments(samples, int(message.get("sample_rate", 16000)))
        except Exception as error:
            emit({"type": "failed", "message": f"{type(error).__name__}: {error}"})
            continue
        counters = {name: max(0, (getattr(model, name, 0) or 0) - before[name]) for name in COUNTERS}
        emit({"type": "result", "segments": segments, "counters": counters,
              "speaking_level": [float(value) for value in level.levels],
              "seconds": round(time.monotonic() - began, 3)})


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        code = serve()
    except BaseException as error:  # anything unexpected: say why on stderr, the parent sees EOF
        try:
            print(f"transcription worker failed: {type(error).__name__}: {error}", file=sys.stderr)
        except Exception:
            pass
        code = 1
    try:
        sys.stderr.flush()
    except Exception:
        pass
    # Straight out: interpreter teardown with torch loaded can take seconds, and the GPU (and
    # its indicator light) only powers down once this process has gone.
    os._exit(code)


if __name__ == "__main__":
    main()
