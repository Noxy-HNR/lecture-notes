"""Fake transcription backends shared by the tests and by fake_transcribe_child.py, the stand-in
for the real transcription worker process. Neither imports torch or touches CUDA.

NumberedModel is test_shutdown_controls.FakeModel's twin: "window N" per call.
DecoderModel subclasses the real Cohere backend and replaces only the GPU decode, so the real
failure guards, transcribe.speaking_level and segment timing all run on it: the in-process
path and the worker path can be compared on exactly the code that ships."""
import numpy as np

import transcribe

PIECE_SECONDS = 4
SPEECH_RMS = 0.05  # louder than this decodes as speech, quieter as "Thank you."


class NumberedModel:
    name = "cohere-transcribe"
    device_desc = "fake/bf16"
    repaired_pieces = 0
    silent_pieces = 0

    def __init__(self, calls_path=None):
        self.calls = []
        self.generated_tokens = 0
        self.calls_path = calls_path

    def transcribe(self, samples, sample_rate):
        seconds = len(samples) / sample_rate
        self.calls.append(round(seconds, 2))
        if self.calls_path:
            with open(self.calls_path, "a", encoding="utf-8") as log:
                log.write(f"{round(seconds, 2)}\n")
        self.generated_tokens += 10
        return [{"text": f"window {len(self.calls)}", "start": 0.0, "end": seconds}]


class DecoderModel(transcribe._CohereBackend):
    """Speech pieces decode to text naming their level, quiet ones to "Thank you."."""
    name = "cohere-transcribe"

    def __init__(self):  # nothing to load
        self.device_desc = "fake/decoder"
        self.generated_tokens = 0
        self.repaired_pieces = 0
        self.silent_pieces = 0
        self.skipped_silent_pieces = 0

    def _piece_lengths(self, audio):
        step = PIECE_SECONDS * 16000
        return [min(step, len(audio) - i) for i in range(0, len(audio), step)]

    def _decode(self, audio, sample_rate, *, piece_samples=None):
        texts, cursor = [], 0
        for n in piece_samples or self._piece_lengths(audio):
            piece = audio[cursor:cursor + n]
            cursor += n
            level = float(np.sqrt(np.mean(np.square(piece, dtype=np.float64)))) if n else 0.0
            text = (f"the lecturer explains point {round(level * 1000)} of the topic"
                    if level >= SPEECH_RMS else "Thank you.")
            self.generated_tokens += len(text.split())
            texts.append(text)
        return texts
