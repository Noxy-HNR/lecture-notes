"""Audio capture: microphone or system-audio (WASAPI loopback) via the `soundcard` library."""
import os
import warnings
import threading
from contextlib import contextmanager

import numpy as np
import soundcard as sc

SAMPLE_RATE = 16000  # what Cohere Transcribe wants
# The shared-mode WASAPI buffer the recorder asks for: soundcard turns `blocksize` into the
# buffer's duration, so this is how long the capture thread can be held up before Windows
# drops audio. It was 4096 frames (256 ms); in BIOL 1440 on 2026-12-03 that lost audio 46
# times, mostly right after the NVIDIA GPU woke from D3 (battery batch loads, MSI
# Afterburner's hardware poll), which stalls the whole system for a moment. Windows grants
# 2 s for both the microphone and loopback (checked 2026-12-03). Latency doesn't matter
# here: blocks are still read every READ_SECONDS, the buffer only absorbs stalls.
BUFFER_SECONDS = 2.0
BLOCKSIZE = int(BUFFER_SECONDS * SAMPLE_RATE)
_capture_warnings = threading.local()


class _SoundcardWarnings:
    """Route just WASAPI's discontinuity warning to the current capture's counter.

    A catch_warnings context changes global filters on Python 3.13. This proxy is
    local to SoundCard's Windows backend and uses thread-local ownership instead.
    Other warnings, and captures without a counter, retain normal warning behavior.
    """
    def __init__(self, original, category):
        self.original, self.category = original, category

    def __getattr__(self, name):
        return getattr(self.original, name)

    def warn(self, message, category=None, stacklevel=1, source=None):
        counter = getattr(_capture_warnings, "counter", None)
        if (str(message) == "data discontinuity in recording"
                and category is self.category and counter is not None):
            counter()
            return
        self.original.warn(message, category, stacklevel=stacklevel + 1, source=source)


if hasattr(sc, "mediafoundation"):
    _wasapi = sc.mediafoundation
    if not isinstance(_wasapi.warnings, _SoundcardWarnings):
        _wasapi.warnings = _SoundcardWarnings(_wasapi.warnings, _wasapi.SoundcardRuntimeWarning)


@contextmanager
def count_discontinuities(counter):
    previous = getattr(_capture_warnings, "counter", None)
    _capture_warnings.counter = counter
    try:
        yield
    finally:
        _capture_warnings.counter = previous


def prioritize_capture_thread():
    """Asks Windows to run the calling thread (the capture thread) promptly. Returns
    (token for restore_capture_thread, what was done, for Diagnostics).

    - MMCSS "Audio": the scheduling class Windows gives its own audio threads, so a burst of
      other work (model loads, a Claude launch, driver activity) can't keep it off a core.
    - Power throttling off for this thread only: on battery Windows can put a console app's
      threads under EcoQoS (efficiency cores, slow clocks, coarse timers), which stretches
      every stall. Its battery cost hasn't been measured: the thread mostly sleeps, but
      soundcard polls about every 0.5 ms while it waits for a packet, and without EcoQoS that
      polling may run on a faster core. Drop this half if a battery check shows a cost.
    Both are best effort: if either is refused, capture runs exactly as before."""
    if os.name != "nt":
        return None, "normal (not Windows)"
    import ctypes
    from ctypes import wintypes
    done, task = [], None
    try:
        avrt = ctypes.WinDLL("avrt", use_last_error=True)
        avrt.AvSetMmThreadCharacteristicsW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD)]
        avrt.AvSetMmThreadCharacteristicsW.restype = wintypes.HANDLE
        index = wintypes.DWORD(0)
        task = avrt.AvSetMmThreadCharacteristicsW("Audio", ctypes.byref(index))
        done.append("audio priority (MMCSS)" if task else f"no audio priority (error {ctypes.get_last_error()})")
    except Exception as error:
        done.append(f"no audio priority ({error})")
    try:
        class _PowerThrottling(ctypes.Structure):
            _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG),
                        ("StateMask", wintypes.ULONG)]
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentThread.restype = wintypes.HANDLE
        kernel32.SetThreadInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel32.SetThreadInformation.restype = wintypes.BOOL
        # ThreadPowerThrottling = 3; EXECUTION_SPEED in ControlMask with StateMask 0 = opt out
        state = _PowerThrottling(1, 0x1, 0)
        ok = kernel32.SetThreadInformation(kernel32.GetCurrentThread(), 3, ctypes.byref(state),
                                           ctypes.sizeof(state))
        done.append("no power throttling" if ok else f"power throttling unchanged (error {ctypes.get_last_error()})")
    except Exception as error:
        done.append(f"power throttling unchanged ({error})")
    return task, ", ".join(done)


def restore_capture_thread(task):
    """Undoes the MMCSS registration from prioritize_capture_thread (a no-op for None)."""
    if not task or os.name != "nt":
        return
    try:
        import ctypes
        from ctypes import wintypes
        avrt = ctypes.WinDLL("avrt")
        avrt.AvRevertMmThreadCharacteristics.argtypes = [wintypes.HANDLE]
        avrt.AvRevertMmThreadCharacteristics(task)
    except Exception:
        pass  # the thread is ending anyway; Windows drops the registration with it


def pick_microphone():
    return sc.default_microphone()


def pick_loopback_speaker():
    """Default speaker, opened for loopback recording of whatever is playing."""
    return sc.default_speaker()


def get_recorder(source: str, *, channels: int = 1):
    """
    source: "mic" or "system"
    Returns an object with a `.record(numframes)` method via a context-manager-friendly wrapper.
    """
    if source == "mic":
        mic = pick_microphone()
        return mic.recorder(samplerate=SAMPLE_RATE, channels=channels, blocksize=BLOCKSIZE)
    elif source == "system":
        speaker = pick_loopback_speaker()
        loopback_mic = sc.get_microphone(id=str(speaker.name), include_loopback=True)
        return loopback_mic.recorder(samplerate=SAMPLE_RATE, channels=channels, blocksize=BLOCKSIZE)
    else:
        raise ValueError(f"Unknown audio source: {source}")


def record_chunk(recorder, seconds: float) -> np.ndarray:
    """Record `seconds` of mono float32 audio at SAMPLE_RATE, returns 1-D numpy array."""
    numframes = int(seconds * SAMPLE_RATE)
    data = recorder.record(numframes=numframes)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data.astype(np.float32)


SILENCE_RMS_THRESHOLD = 0.002  # below this, treat the chunk as silence, don't transcribe it


def is_silent(chunk_audio: np.ndarray, threshold: float = SILENCE_RMS_THRESHOLD) -> bool:
    """True if `chunk_audio` is at/near total silence (RMS amplitude below threshold).
    Speech models hallucinate filler or whole sentences when fed silence - this catches a muted mic, a suspended/disconnected audio device, or
    dead air on the "system audio" source before it ever reaches the model, rather than
    relying on VAD alone (which doesn't always fully suppress a whole silent chunk)."""
    if chunk_audio.size == 0:
        return True
    rms = float(np.sqrt(np.mean(np.square(chunk_audio, dtype=np.float64))))
    return rms < threshold
