"""Stand-in for the transcription worker process (src/transcribe_worker.py) in tests.

conftest.py points transcribe_worker.default_command here, so no test can start a worker that
loads the real model. It installs a fake backend from fake_asr.py and then runs the real
worker loop, transcribe_worker.main(), so the protocol, the stdout handling and the state
round-trip under test are the shipping code. Environment variables pick a behaviour:

    FAKE_CHILD_MODE        numbered (default) or decoder
    FAKE_CHILD_CALLS       numbered: append each window's length (s) to this file
    FAKE_CHILD_LOAD        memory | crash | hang | fail: what loading the model does
    FAKE_CHILD_CRASH_ON    N: the process dies on its Nth window
    FAKE_CHILD_CRASH_ONCE  a marker file: crash only if it doesn't exist yet (then create it)
    FAKE_CHILD_CRASH_SECONDS  S: the process dies on any window S seconds long
    FAKE_CHILD_HANG_ON     N: the Nth window never finishes
    FAKE_CHILD_FAIL_ON     N: the Nth window raises (the process carries on)
    FAKE_CHILD_NOISE       1: print to stdout (Python and file descriptor 1) while working
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import transcribe  # noqa: E402
import transcribe_worker  # noqa: E402
from fake_asr import DecoderModel, NumberedModel  # noqa: E402

env = os.environ.get
windows = {"n": 0}


def noise(what):
    if env("FAKE_CHILD_NOISE") == "1":
        print(f"stray print while {what}")
        os.write(1, f"stray native write while {what}\n".encode())


def load_backend():
    noise("loading")
    how = env("FAKE_CHILD_LOAD")
    if how == "memory":
        raise MemoryError("Insufficient RAM headroom after importing ASR dependencies")
    if how == "fail":
        raise FileNotFoundError("model files not found")
    if how == "crash":
        os._exit(4)
    if how == "hang":
        time.sleep(3600)
    model = DecoderModel() if env("FAKE_CHILD_MODE") == "decoder" else NumberedModel(env("FAKE_CHILD_CALLS"))
    original = model.transcribe

    def transcribe_window(samples, sample_rate):
        windows["n"] += 1
        n = windows["n"]
        noise(f"window {n}")
        if env("FAKE_CHILD_CRASH_ON") == str(n):
            os._exit(3)
        if env("FAKE_CHILD_CRASH_SECONDS") and float(env("FAKE_CHILD_CRASH_SECONDS")) == len(samples) / sample_rate:
            os._exit(3)
        marker = env("FAKE_CHILD_CRASH_ONCE")
        if marker and n == int(env("FAKE_CHILD_CRASH_ONCE_ON", "1")) and not os.path.exists(marker):
            Path(marker).write_text("crashed", encoding="utf-8")
            os._exit(3)
        if env("FAKE_CHILD_HANG_ON") == str(n):
            time.sleep(3600)
        if env("FAKE_CHILD_FAIL_ON") == str(n):
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        return original(samples, sample_rate)

    model.transcribe = transcribe_window
    return model


transcribe._load_backend = load_backend
transcribe_worker.main()
