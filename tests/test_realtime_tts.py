"""Skenario T-01..T-05: stabilizer temporal, fingerspelling, dan TTS async."""
import time

from sibi_hogsvm.inference.temporal_stabilizer import (
    FingerspellingBuffer,
    TemporalStabilizer,
)
from sibi_hogsvm.inference.tts_engine import AsyncTTSEngine


# T-01: huruf terkunci setelah dwell time stabil, dengan cooldown.
def test_t01_dwell_time_locks_confident_letter():
    stabilizer = TemporalStabilizer(
        buffer_size=5, dwell_time_sec=1.2, cooldown_sec=1.0
    )
    assert stabilizer.update("A", True, now=0.0)["locked"] is False
    early = stabilizer.update("A", True, now=1.1)
    assert early["locked"] is False
    assert early["progress"] < 1.0

    locked = stabilizer.update("A", True, now=1.2)
    assert locked["locked"] is True
    assert locked["letter"] == "A"

    repeated = stabilizer.update("A", True, now=1.3)
    assert repeated["locked"] is False
    assert stabilizer.update("A", True, now=2.4)["locked"] is True


# T-02: skor rendah atau huruf berubah mereset timer ke nol.
def test_t02_low_confidence_and_letter_change_reset_timer():
    stabilizer = TemporalStabilizer(
        buffer_size=3, dwell_time_sec=1.0, cooldown_sec=0.5
    )
    stabilizer.update("A", True, now=0.0)
    stabilizer.update("A", True, now=0.8)
    reset = stabilizer.update("A", False, now=0.9)
    assert reset["locked"] is False
    assert reset["progress"] == 0.0

    assert stabilizer.update("A", True, now=1.0)["locked"] is False
    assert stabilizer.update("A", True, now=1.9)["locked"] is False
    assert stabilizer.update("A", True, now=2.0)["locked"] is True

    changed = TemporalStabilizer(
        buffer_size=2, dwell_time_sec=1.0, cooldown_sec=0.5
    )
    changed.update("A", True, now=0.0)
    changed.update("A", True, now=0.9)
    switch = changed.update("B", True, now=1.0)
    assert switch["letter"] is None
    assert switch["progress"] == 0.0
    changed.update("B", True, now=1.1)
    assert changed.update("B", True, now=2.2)["locked"] is True


# T-03: deque meredam kedipan prediksi 1-2 frame.
def test_t03_deque_damps_single_frame_flicker():
    stabilizer = TemporalStabilizer(
        buffer_size=5, dwell_time_sec=1.0, cooldown_sec=0.5
    )
    assert stabilizer.buffer.maxlen == 5
    for moment in (0.0, 0.4, 0.8):
        stabilizer.update("A", True, now=moment)
    flicker = stabilizer.update("B", True, now=0.9)
    assert flicker["stable"] == "A"
    assert flicker["locked"] is False
    assert flicker["progress"] == 0.9

    locked = stabilizer.update("A", True, now=1.0)
    assert locked["locked"] is True
    assert locked["letter"] == "A"
    assert len(stabilizer.buffer) <= 5


# T-04: FingerspellingBuffer merangkai huruf menjadi kata/kalimat.
def test_t04_fingerspelling_buffer_builds_text():
    buffer = FingerspellingBuffer()
    for char in "HALO":
        buffer.append_char(char)
    assert buffer.text() == "HALO"
    assert buffer.add_space() == "HALO"
    assert buffer.add_space() == ""

    buffer.append_char("B")
    buffer.append_char("C")
    assert buffer.add_space() == "BC"
    assert buffer.text() == "HALO BC"

    assert buffer.backspace() == "HALO B"
    assert buffer.text() == "HALO B"

    buffer.clear()
    assert buffer.text() == ""
    assert buffer.add_space() == ""


# T-05: speak() non-blocking (<5 ms) dan tetap aman tanpa perangkat audio.
class _FakeEngine:
    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.spoken: list[str] = []
        self.properties: dict = {}

    def setProperty(self, key, value):
        self.properties[key] = value

    def say(self, text):
        self.spoken.append(text)

    def runAndWait(self):
        time.sleep(self.delay)


def test_t05_speak_does_not_block_frame_loop():
    engine = _FakeEngine(delay=0.05)
    tts = AsyncTTSEngine(rate=150, engine_factory=lambda: engine)
    try:
        assert tts.wait_ready(1.0)
        assert tts.available is True

        durations = []
        for _ in range(5):
            start = time.perf_counter()
            assert tts.speak("HALO", mode="sentence") is True
            durations.append(time.perf_counter() - start)
        assert min(durations) < 0.005
        assert max(durations) < 0.05

        assert tts.speak("A", mode="char", rate=200) is True
        assert tts.wait_idle(2.0)
        assert engine.spoken[:5] == ["HALO."] * 5
        assert engine.spoken[-1] == "A"
        assert engine.properties["rate"] == 200
    finally:
        tts.close()


def test_t05_missing_audio_device_is_safe():
    def broken_factory():
        raise RuntimeError("perangkat audio tidak tersedia")

    tts = AsyncTTSEngine(engine_factory=broken_factory)
    try:
        assert tts.wait_ready(1.0)
        assert tts.available is False
        assert tts.speak("HALO") is True
    finally:
        tts.close()
