"""TTS non-blocking: pyttsx3/edge-tts dijalankan di worker thread latar."""
from __future__ import annotations

import asyncio
import json
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Literal

Backend = Literal["pyttsx3", "edge-tts"]
DEFAULT_EDGE_VOICE = "id-ID-GadisNeural"
INDONESIAN_VOICE_HINTS = ("indonesian", "id-id", "id_id", "damayanti", "andika")


def _default_engine() -> object:
    import pyttsx3

    return pyttsx3.init()


def pick_indonesian_voice(voices) -> object | None:
    """Pilih voice Bahasa Indonesia pertama dari daftar pyttsx3, atau None."""
    for voice in voices or []:
        label = f"{getattr(voice, 'id', '')} {getattr(voice, 'name', '')}"
        if any(hint in label.lower() for hint in INDONESIAN_VOICE_HINTS):
            return voice
    return None


def render_browser_tts_js(text: str, lang: str = "id-ID",
                          rate: float = 1.0) -> str:
    """Snippet HTML/JS Web Speech API; batalkan ucapan lama sebelum yang baru."""
    return (
        "<script>"
        "if ('speechSynthesis' in window) {"
        "window.speechSynthesis.cancel();"
        f"const utter = new SpeechSynthesisUtterance({json.dumps(text)});"
        f"utter.lang = {json.dumps(lang)};"
        f"utter.rate = {float(rate)};"
        "window.speechSynthesis.speak(utter);"
        "}"
        "</script>"
    )


class AsyncTTSEngine:
    """Antrikan ucapan; ``speak()`` hanya menaruh pesan di Queue.

    Worker thread memilih voice Indonesia bila tersedia, lalu memutar item
    satu per satu. ``backend="edge-tts"`` mencoba neural voice dan otomatis
    kembali ke pyttsx3 bila paket, jaringan, atau pemutar audio gagal.
    """

    def __init__(self, rate: int = 150, engine_factory=None,
                 backend: Backend = "pyttsx3",
                 edge_voice: str = DEFAULT_EDGE_VOICE) -> None:
        if backend not in ("pyttsx3", "edge-tts"):
            raise ValueError(f"backend tidak dikenal: {backend}")
        self.rate = rate
        self.backend: Backend = backend
        self.edge_voice = edge_voice
        self._factory = engine_factory or _default_engine
        self._queue: queue.Queue = queue.Queue()
        self._ready = threading.Event()
        self._stopped = False
        self._muted = False
        self.available = False
        self.voice_id: str | None = None
        self._thread = threading.Thread(
            target=self._run, name="tts-worker", daemon=True
        )
        self._thread.start()

    @property
    def is_muted(self) -> bool:
        return self._muted

    def toggle_mute(self) -> bool:
        """Balik status mute; kembalikan status baru (True = bisu)."""
        self._muted = not self._muted
        return self._muted

    def _run(self) -> None:
        try:
            engine = self._factory()
            engine.setProperty("rate", self.rate)
        except Exception:  # headless/tanpa driver audio: no-op yang aman
            self.available = False
            self._ready.set()
            return
        self._select_voice(engine)
        self.available = True
        self._ready.set()
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                text, mode, rate = item
                if not text:
                    continue
                if self.backend == "edge-tts":
                    try:
                        self._speak_edge(text)
                        continue
                    except Exception:
                        pass  # offline/pemutar tidak ada: pakai pyttsx3
                self._speak_pyttsx3(engine, text, mode, rate)
            except Exception:
                self.available = False
            finally:
                self._queue.task_done()

    def _select_voice(self, engine) -> None:
        """Pasang voice Indonesia bila ada; abaikan kegagalan driver."""
        try:
            voice = pick_indonesian_voice(engine.getProperty("voices"))
            if voice is None:
                return
            engine.setProperty("voice", voice.id)
            self.voice_id = str(voice.id)
        except Exception:
            self.voice_id = None

    def _speak_pyttsx3(self, engine, text: str, mode: str,
                       rate: int | None) -> None:
        if rate is not None:
            engine.setProperty("rate", rate)
        engine.say(self._prepare(text, mode))
        engine.runAndWait()

    def _speak_edge(self, text: str) -> None:
        import edge_tts

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as fh:
            path = Path(fh.name)
        try:
            asyncio.run(
                edge_tts.Communicate(text, voice=self.edge_voice).save(str(path))
            )
            _play_audio_file(path)
        finally:
            path.unlink(missing_ok=True)

    @staticmethod
    def _prepare(text: str, mode: str) -> str:
        if mode == "sentence" and text and text[-1] not in ".!?":
            return f"{text}."
        return text

    def speak(self, text: str, mode: str = "word",
              rate: int | None = 150) -> bool:
        """Non-blocking: False bila bisu/dihentikan, True bila diterima."""
        if not text or self._stopped or self._muted:
            return False
        if self._ready.is_set() and not self.available:
            return True  # driver audio tidak ada: no-op, jangan menumpuk antre
        if not self._ready.is_set() and not self._thread.is_alive():
            return False
        self._queue.put((text, mode, rate))
        return True

    def clear_queue(self) -> None:
        """Buang semua ucapan tertunda (mis. gestur berubah cepat)."""
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return
            else:
                self._queue.task_done()

    def stop(self, timeout: float = 2.0) -> None:
        """Hentikan worker dan tunggu thread selesai; aman dipanggil berulang."""
        if not self._stopped:
            self._stopped = True
            self.clear_queue()
            self._queue.put(None)
        self._thread.join(timeout)

    def wait_ready(self, timeout: float = 1.0) -> bool:
        return self._ready.wait(timeout)

    def wait_idle(self, timeout: float = 2.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._queue.unfinished_tasks == 0:
                return True
            time.sleep(0.01)
        return False

    def close(self, timeout: float = 2.0) -> None:
        self.stop(timeout)


def _play_audio_file(path: Path) -> None:
    """Putar file audio lewat pemutar yang terpasang; raise bila tidak ada."""
    try:
        import pygame

        pygame.mixer.init()
        pygame.mixer.music.load(str(path))
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            time.sleep(0.05)
        pygame.mixer.quit()
        return
    except Exception:
        pass
    try:
        import playsound

        playsound.playsound(str(path))
        return
    except Exception:
        pass
    ffplay = shutil.which("ffplay")
    if ffplay:
        subprocess.run(
            [ffplay, "-nodisp", "-autoexit", "-loglevel", "quiet", str(path)],
            check=True,
        )
        return
    raise RuntimeError("tidak ada pemutar audio untuk edge-tts")
