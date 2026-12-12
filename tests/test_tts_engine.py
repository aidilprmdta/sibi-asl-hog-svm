"""AsyncTTSEngine: non-blocking, mute, fallback headless, voice, dan browser."""
import sys
import time

import pytest

from sibi_hogsvm.config import Config
from sibi_hogsvm.inference.tts_engine import (
    AsyncTTSEngine,
    pick_indonesian_voice,
    render_browser_tts_js,
)


class _Voice:
    def __init__(self, voice_id: str, name: str) -> None:
        self.id = voice_id
        self.name = name


class _FakeEngine:
    def __init__(self, delay: float = 0.0, voices=None) -> None:
        self.delay = delay
        self.voices = voices
        self.spoken: list[str] = []
        self.properties: dict = {}

    def setProperty(self, key, value):
        self.properties[key] = value

    def getProperty(self, key):
        return self.voices if key == "voices" else self.properties.get(key)

    def say(self, text):
        self.spoken.append(text)

    def runAndWait(self):
        time.sleep(self.delay)


def test_speak_returns_immediately_while_synthesis_sleeps():
    engine = _FakeEngine(delay=0.5)
    tts = AsyncTTSEngine(engine_factory=lambda: engine)
    try:
        assert tts.wait_ready(1.0)
        assert tts.available is True
        durations = []
        for _ in range(3):
            start = time.perf_counter()
            assert tts.speak("HALO", mode="word") is True
            durations.append(time.perf_counter() - start)
        assert max(durations) < 0.010
    finally:
        tts.stop()


def test_mute_blocks_audio_but_keeps_available():
    engine = _FakeEngine()
    tts = AsyncTTSEngine(engine_factory=lambda: engine)
    try:
        assert tts.wait_ready(1.0)
        assert tts.toggle_mute() is True
        assert tts.is_muted is True
        assert tts.speak("A") is False
        assert tts.wait_idle(0.5)
        assert engine.spoken == []
        assert tts.available is True

        assert tts.toggle_mute() is False
        assert tts.speak("A") is True
        assert tts.wait_idle(1.0)
        assert engine.spoken == ["A"]
        assert tts.available is True
    finally:
        tts.stop()


def test_missing_audio_driver_disables_engine_without_crash():
    def broken_factory():
        raise RuntimeError("tidak ada sound card")

    tts = AsyncTTSEngine(engine_factory=broken_factory)
    try:
        assert tts.wait_ready(1.0)
        assert tts.available is False
        assert tts.speak("HALO") is True  # no-op aman, tidak menumpuk antre
        assert tts.wait_idle(0.5)
    finally:
        tts.stop()


def test_clear_queue_discards_pending_utterances():
    engine = _FakeEngine(delay=0.2)
    tts = AsyncTTSEngine(engine_factory=lambda: engine)
    try:
        assert tts.wait_ready(1.0)
        for _ in range(6):
            assert tts.speak("A") is True
        tts.clear_queue()
        assert tts.wait_idle(1.0)
        assert len(engine.spoken) <= 1
    finally:
        tts.stop()


def test_stop_is_idempotent_and_rejects_new_speech():
    engine = _FakeEngine()
    tts = AsyncTTSEngine(engine_factory=lambda: engine)
    assert tts.wait_ready(1.0)
    tts.stop()
    tts.stop()
    assert tts.speak("A") is False
    assert tts._thread.is_alive() is False


def test_worker_selects_indonesian_voice_and_rate():
    voice = _Voice("id-id-damayanti", "Damayanti")
    engine = _FakeEngine(voices=[_Voice("en-us", "English"), voice])
    tts = AsyncTTSEngine(rate=170, engine_factory=lambda: engine)
    try:
        assert tts.wait_ready(1.0)
        assert engine.properties["rate"] == 170
        assert engine.properties["voice"] == "id-id-damayanti"
        assert tts.voice_id == "id-id-damayanti"
    finally:
        tts.stop()


def test_pick_indonesian_voice_matches_hints_and_falls_back_to_none():
    assert pick_indonesian_voice(None) is None
    assert pick_indonesian_voice([_Voice("en-us", "English")]) is None
    for hint in ("Indonesian", "id-ID", "id_id", "Damayanti", "Andika"):
        found = pick_indonesian_voice([_Voice(hint.lower(), hint)])
        assert found is not None


def test_edge_backend_falls_back_to_pyttsx3(monkeypatch):
    monkeypatch.setitem(sys.modules, "edge_tts", None)
    engine = _FakeEngine()
    tts = AsyncTTSEngine(engine_factory=lambda: engine, backend="edge-tts")
    try:
        assert tts.wait_ready(1.0)
        assert tts.speak("HALO", mode="sentence") is True
        assert tts.wait_idle(2.0)
        assert engine.spoken == ["HALO."]
    finally:
        tts.stop()


def test_rejects_unknown_backend():
    with pytest.raises(ValueError):
        AsyncTTSEngine(backend="tidak-ada")


def test_render_browser_tts_js_cancels_previous_speech():
    snippet = render_browser_tts_js('HALO "A"', lang="id-ID", rate=0.9)
    assert snippet.startswith("<script>") and snippet.endswith("</script>")
    assert "window.speechSynthesis.cancel()" in snippet
    assert '"HALO \\"A\\""' in snippet
    assert '"id-ID"' in snippet
    assert "utter.rate = 0.9" in snippet


def test_default_config_uses_pyttsx3_backend():
    assert Config().serve.tts_backend == "pyttsx3"
