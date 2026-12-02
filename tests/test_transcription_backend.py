"""Tests for the transcription model wiring and the vocabulary auto-learning shutoff.

No GPU, model files or network: the model is replaced with a fake, so these run in
milliseconds and test the wiring rather than a model.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pytest

import audio
import transcribe


class FakeBackend:
    def __init__(self, name="cohere-transcribe"):
        self.name = name
        self.device_desc = "fake/float16"
        self.calls = []

    def transcribe(self, samples, sample_rate):
        seconds = len(samples) / sample_rate
        self.calls.append(seconds)
        return [{"text": f"chunk {len(self.calls)}", "start": 0.0, "end": seconds}]


@pytest.fixture(autouse=True)
def reset_model():
    transcribe.unload_model()
    yield
    transcribe.unload_model()


def _speech(seconds):
    return np.full(int(seconds * audio.SAMPLE_RATE), 0.1, dtype=np.float32)


class TestModelLoading:
    def test_loads_cohere_once(self, monkeypatch):
        loads = []
        monkeypatch.setattr(transcribe, "_load_backend", lambda: loads.append(1) or FakeBackend())
        assert transcribe.backend_name() == "cohere-transcribe"
        transcribe.get_model()
        assert len(loads) == 1

    def test_clear_error_when_the_model_cannot_load(self, monkeypatch):
        """No fallback model any more: a missing or broken Cohere must say exactly why, so
        preflight blocks the recording instead of capturing audio nobody transcribes."""
        def broken():
            raise FileNotFoundError("model files not found")
        monkeypatch.setattr(transcribe, "_load_backend", broken)
        with pytest.raises(RuntimeError, match="could not load - FileNotFoundError: model files not found"):
            transcribe.get_model()
        assert transcribe.device_info() == "unknown"

    def test_windows_are_transcribed_back_to_back(self, monkeypatch):
        """Segments are whole pieces with no word timings, so there is no audio overlap to
        de-duplicate: each window goes to the model exactly as captured."""
        import main
        fake = FakeBackend()
        monkeypatch.setattr(transcribe, "_load_backend", lambda: fake)
        rolling = main.RollingTranscriber()
        rolling.process(_speech(20.0))
        rolling.process(_speech(20.0))
        assert fake.calls == [20.0, 20.0]


class TestLongWindows:
    def test_pieces_get_their_own_times(self):
        """A 120s window comes back as ~35s pieces; each needs its real place in the window,
        and an empty piece must still advance the clock."""
        sr = audio.SAMPLE_RATE
        segs = transcribe.segments_from_pieces(["one", "", "three"], [30 * sr, 35 * sr, 20 * sr], sr)
        assert [(s["text"], s["start"], s["end"]) for s in segs] == [
            ("one", 0.0, 30.0), ("three", 65.0, 85.0)]

    def test_chunk_defaults_to_the_tuned_window(self):
        import argparse
        import main
        assert main.resolve_chunk_seconds(argparse.Namespace(chunk=None)) == 120.0
        assert main.resolve_chunk_seconds(argparse.Namespace(chunk=15.0)) == 15.0

    def test_brief_speech_in_a_long_silent_window_is_still_transcribed(self, monkeypatch):
        """The whole-window RMS of 10s of speech in 120s of quiet falls under the silence
        threshold; the gate must look at slices, not the average."""
        import main
        monkeypatch.setattr(transcribe, "_load_backend", FakeBackend)
        window = np.zeros(120 * audio.SAMPLE_RATE, dtype=np.float32)
        window[50 * audio.SAMPLE_RATE:60 * audio.SAMPLE_RATE] = 0.005
        assert audio.is_silent(window)  # the old whole-window check would have skipped it
        rolling = main.RollingTranscriber()
        assert rolling.process(window) and rolling.consecutive_silent_chunks == 0
        assert rolling.process(np.zeros(120 * audio.SAMPLE_RATE, dtype=np.float32)) == []


def test_generated_token_count_excludes_only_batch_padding():
    ids = np.array([[1, 8, 9, 2], [1, 7, 0, 0]])
    assert transcribe.generated_token_count(ids, pad_token_id=0) == 6
    assert transcribe.generated_token_count(ids) == 8


class TestCohereFailureGuards:
    """Two failures from CHEM 1450 on 2026-09-14: invented sentences for digital silence, and
    a greedy-decoding loop on very quiet room audio. The normal decode is faked; the guard is real."""
    SR = audio.SAMPLE_RATE

    @pytest.fixture(autouse=True)
    def _fresh_speaking_level(self):
        transcribe.speaking_level.reset()  # one test's speech must not set another's threshold
        yield
        transcribe.speaking_level.reset()

    def _backend(self, window_texts, piece_seconds, repair_texts=()):
        backend = object.__new__(transcribe._CohereBackend)
        backend.decode_calls = []
        repairs = list(repair_texts)

        def decode(samples, sample_rate, **kwargs):
            backend.decode_calls.append(round(len(samples) / sample_rate, 2))
            return list(window_texts) if len(backend.decode_calls) == 1 else [repairs.pop(0)]

        backend._decode = decode
        backend._piece_lengths = lambda samples: [int(s * self.SR) for s in piece_seconds]
        return backend

    def test_digital_silence_gets_no_text_and_normal_pieces_are_untouched(self):
        window = np.concatenate([_speech(30.0), np.zeros(30 * self.SR, dtype=np.float32)])
        backend = self._backend(["Carbon tends to be black.",
                                 "The world is a very important part of the world. " * 6], [30, 30])
        segments = backend.transcribe(window, self.SR)
        assert [(s["text"], s["start"], s["end"]) for s in segments] == [("Carbon tends to be black.", 0.0, 30.0)]
        assert backend.decode_calls == [60.0]  # nothing re-decoded
        assert backend.silent_pieces == 1 and backend.repaired_pieces == 0

    def test_looping_piece_is_redecoded_in_sub_pieces(self):
        quiet_room = np.full(30 * self.SR, 0.01, dtype=np.float32)  # quiet, but above the silence gate
        window = np.concatenate([quiet_room, _speech(20.0)])
        backend = self._backend(["the other one is " * 190, "Nitrogen is blue."], [30, 20],
                                repair_texts=["Find this question.", "", "I'm going to go to the next one."])
        segments = backend.transcribe(window, self.SR)
        assert [(s["text"], s["start"], s["end"]) for s in segments] == [
            ("Find this question. I'm going to go to the next one.", 0.0, 30.0),
            ("Nitrogen is blue.", 30.0, 50.0)]
        assert backend.decode_calls == [50.0, 10.0, 10.0, 10.0]
        assert backend.repaired_pieces == 1

    def test_sub_piece_that_still_loops_is_dropped(self):
        backend = self._backend(["the other one is " * 190], [20],
                                repair_texts=["the other one is " * 12, "Okay."])
        segments = backend.transcribe(np.full(20 * self.SR, 0.01, dtype=np.float32), self.SR)
        assert [s["text"] for s in segments] == ["Okay."]

    @pytest.mark.parametrize("text, seconds, expected", [
        ("Thank you. Thank you. Thank you.", 5, False),      # TED's longest repeat: 3
        ("I'm going to go to the next slide. " * 3, 20, False),
        ("No, no, no, no, no. That's the wrong carbon.", 5, False),
        ("Step 1 is this, step 2 is this, step 3 is this, step 4 is this, step 5 is this.", 12, False),
        ("Carbon 1, carbon 2, carbon 3, carbon 4, carbon 5, carbon 6.", 8, False),
        ("the other one is " * 4, 20, True),
        ("I've never seen a film before. " * 4, 30, True),
        ("bang " * 10, 10, True),
        ("word " * 770, 33, True),                            # 23 words/second
        (" ".join(f"word{i % 97} and{i % 89}" for i in range(60)), 33, False),  # 120 words in 33s, no repeats
    ])
    def test_degenerate_thresholds(self, text, seconds, expected):
        assert transcribe.looks_degenerate(text, seconds) is expected

    def test_quiet_room_stock_phrase_is_dropped(self):
        # 2026-12-02: a quiet library (~0.004 RMS, above the 0.002 dead-mic gate) came back as
        # "Thank you." in piece after piece, with nothing said.
        library = np.full(30 * self.SR, 0.004, dtype=np.float32)
        window = np.concatenate([library, _speech(20.0)])
        backend = self._backend(["Thank you.", "Nitrogen is blue."], [30, 20])
        segments = backend.transcribe(window, self.SR)
        assert [(s["text"], s["start"], s["end"]) for s in segments] == [("Nitrogen is blue.", 30.0, 50.0)]
        assert backend.silent_pieces == 1 and backend.decode_calls == [50.0]

    def test_quiet_loop_repaired_into_a_stock_phrase_is_dropped(self):
        # 2026-12-02: the library's loops ("The world is a very important part of the world...")
        # were re-decoded by guard 2 and came back as "Thank you."
        backend = self._backend(["The world is a very important part of the world. " * 6], [30],
                                repair_texts=["Thank you.", "", "Thank you."])
        assert backend.transcribe(np.full(30 * self.SR, 0.0033, dtype=np.float32), self.SR) == []
        assert backend.repaired_pieces == 1 and backend.silent_pieces == 1

    def test_stock_phrase_said_over_speech_is_kept(self):
        backend = self._backend(["Thank you."], [20])
        assert [s["text"] for s in backend.transcribe(_speech(20.0), self.SR)] == ["Thank you."]
        assert backend.silent_pieces == 0

    def test_quiet_piece_with_real_words_is_kept(self):
        backend = self._backend(["Thank you, see you on Thursday."], [30])
        quiet = np.full(30 * self.SR, 0.004, dtype=np.float32)
        assert [s["text"] for s in backend.transcribe(quiet, self.SR)] == ["Thank you, see you on Thursday."]

    def test_one_bump_does_not_make_a_quiet_piece_loud(self):
        piece = np.full(30 * self.SR, 0.004, dtype=np.float32)
        piece[5 * self.SR:6 * self.SR] = 0.12  # a cough: 1 s of 30
        assert transcribe.is_quiet_audio(piece, self.SR)
        piece[5 * self.SR:15 * self.SR] = 0.05  # 10 s of talking
        assert not transcribe.is_quiet_audio(piece, self.SR)

    def test_unsplit_window_stock_phrase_is_dropped_when_quiet(self):
        backend = self._backend(["Thank you.", "you"], [30, 30])
        backend._piece_lengths = lambda samples: [len(samples)]  # count mismatch -> one segment
        assert backend.transcribe(np.full(60 * self.SR, 0.004, dtype=np.float32), self.SR) == []

    def test_threshold_follows_the_lecturer_once_speech_is_heard(self):
        level = transcribe.SpeakingLevel()
        assert level.quiet_threshold() == transcribe.QUIET_PIECE_RMS  # nothing heard yet
        speech = np.full(30 * self.SR, 0.1, dtype=np.float32)
        level.observe("Thank you.", speech, self.SR)  # too few words to count as speech
        for _ in range(3):
            level.observe("The cell membrane is a lipid bilayer.", speech, self.SR)
        assert level.quiet_threshold() == pytest.approx(0.04)  # 0.4 x 0.1
        loud = transcribe.SpeakingLevel()
        for _ in range(3):
            loud.observe("Organic chemistry starts with carbon today.", np.full(self.SR, 0.5, dtype=np.float32), self.SR)
        assert loud.quiet_threshold() == transcribe.QUIET_THRESHOLD_RANGE[1]  # capped
        level.reset()
        assert level.quiet_threshold() == transcribe.QUIET_PIECE_RMS

    def test_loud_hall_floor_is_quiet_relative_to_a_loud_lecturer(self, monkeypatch):
        # A hall whose floor (0.03) is above the fixed 0.025, with a lecturer at 0.1.
        level = transcribe.SpeakingLevel()
        for _ in range(3):
            level.observe("Electrons fill the lowest orbitals first.", _speech(30.0), self.SR)
        monkeypatch.setattr(transcribe, "speaking_level", level)
        backend = self._backend(["Thank you."], [30])
        assert backend.transcribe(np.full(30 * self.SR, 0.03, dtype=np.float32), self.SR) == []
        assert backend.silent_pieces == 1

    def test_soft_lecturer_saying_thank_you_is_kept(self, monkeypatch):
        level = transcribe.SpeakingLevel()  # lecturer at 0.03 -> threshold clamps to 0.012
        for _ in range(3):
            level.observe("Electrons fill the lowest orbitals first.", np.full(self.SR, 0.03, dtype=np.float32), self.SR)
        monkeypatch.setattr(transcribe, "speaking_level", level)
        backend = self._backend(["Thank you."], [10])
        said = np.full(10 * self.SR, 0.02, dtype=np.float32)  # under 0.025, but near the speaker
        assert [s["text"] for s in backend.transcribe(said, self.SR)] == ["Thank you."]

    @pytest.mark.parametrize("text, expected", [
        ("Thank you.", True), ("you", True), ("Thanks for watching!", True), ("Oh. Thank you.", True),
        ("Yeah. you", True), ("THANK YOU VERY MUCH", True), ("Okay.", False), ("Oh.", False),
        ("Thank you, see you Thursday.", False), ("I'm sorry.", False), ("", False),
        ("Good luck. Thank you.", False), ("Thank you. Thank you.", True), ("Oh. Okay.", False),
        ("Thank you. And so the cell divides.", False), ("42. Thank you.", False),
        ("Thank you, 42.", False), ("Thank you 2", False),
    ])
    def test_stock_phrase_matching(self, text, expected):
        assert transcribe.is_stock_phrase(text) is expected

    def test_silence_check_looks_at_slices(self):
        mostly_zero = np.zeros(30 * self.SR, dtype=np.float32)
        mostly_zero[10 * self.SR:12 * self.SR] = 0.1  # 2s of sound inside 30s of zeros
        assert transcribe.is_silent_audio(np.zeros(30 * self.SR, dtype=np.float32), self.SR)
        assert not transcribe.is_silent_audio(mostly_zero, self.SR)


class TestPredecodeSilence:
    def backend(self, total, texts=None):
        from types import SimpleNamespace
        backend = object.__new__(transcribe._CohereBackend)
        features = np.arange(total * 4).reshape(total, 4)
        backend._torch = None
        backend.processor = lambda *a, **kw: {"input_features": features, "audio_chunk_index": [0]}
        backend.selected = []
        def decode_rows(inputs, rows):
            assert inputs["input_features"] is features  # retain original feature padding
            backend.selected.append(list(rows))
            return [f"piece {i}" for i in rows] if texts is None else texts
        backend._decode_rows = decode_rows
        return backend

    def test_skips_quiet_middle_without_shifting_last_speech(self):
        sr = audio.SAMPLE_RATE
        samples = np.concatenate([_speech(5), np.zeros(5 * sr), _speech(5)])
        backend = self.backend(3)
        backend._piece_lengths = lambda _: [5 * sr] * 3
        segments = backend.transcribe(samples, sr)
        assert backend.selected == [[0, 2]]
        assert [(s["text"], s["start"], s["end"]) for s in segments] == [
            ("piece 0", 0, 5), ("piece 2", 10, 15)]
        assert backend.skipped_silent_pieces == 1
        assert backend.silent_pieces == 0

    def test_all_quiet_never_generates(self):
        backend = self.backend(2)
        assert backend._decode(np.zeros(10 * audio.SAMPLE_RATE), audio.SAMPLE_RATE,
                               piece_samples=[5 * audio.SAMPLE_RATE] * 2) == ["", ""]
        assert backend.selected == [[]]
        assert backend.skipped_silent_pieces == 2

    @pytest.mark.parametrize("lengths", [[5 * audio.SAMPLE_RATE], [1, 1], [0, 10 * audio.SAMPLE_RATE]])
    def test_uncertain_mapping_keeps_all_rows(self, lengths):
        backend = self.backend(2)
        assert backend._decode(np.zeros(10 * audio.SAMPLE_RATE), audio.SAMPLE_RATE,
                               piece_samples=lengths) == ["piece 0", "piece 1"]
        assert backend.selected == [[0, 1]]
        assert backend.skipped_silent_pieces == 0

    def test_unexpected_decoder_count_retries_all_rows(self):
        backend = self.backend(2, texts=["one", "two", "three"])
        samples = np.concatenate([_speech(5), np.zeros(5 * audio.SAMPLE_RATE)])
        assert backend._decode(samples, audio.SAMPLE_RATE,
                               piece_samples=[5 * audio.SAMPLE_RATE] * 2) == ["one", "two", "three"]
        assert backend.selected == [[0], [0, 1]]
        assert backend.skipped_silent_pieces == 0


class TestVocabAutoLearningOff:
    def test_proofreading_does_not_write_vocab(self, tmp_path, monkeypatch):
        """Auto-learned terms ("R-isomer", "antiemetic") leaked back into the prompt and
        were transcribed in place of words actually said. Proofreading must not grow
        vocab.json any more, even when its correction looks like a learnable term."""
        import notes
        import vocab
        vocab_file = tmp_path / "vocab.json"
        vocab_file.write_text('{"BIOL 1440": ["osmosis"]}\n', encoding="utf-8")
        monkeypatch.setattr(vocab, "VOCAB_PATH", vocab_file)
        monkeypatch.setattr(notes, "_try_claude_cli_format",
                            lambda prompt, timeout=None: "the mitochondria produce energy")
        monkeypatch.setattr(notes, "_try_claude_api_format", lambda prompt: None)

        before = vocab_file.read_text(encoding="utf-8")
        result = notes._proofread("Biology", "BIOL 1440", "the mitocondria produce energy")

        assert result == "the mitochondria produce energy"
        assert vocab_file.read_text(encoding="utf-8") == before
