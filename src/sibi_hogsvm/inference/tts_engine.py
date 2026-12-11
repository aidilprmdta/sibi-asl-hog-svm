"""TTS non-blocking: pyttsx3 dijalankan di worker thread latar belakang."""
from __future__ import annotations

import queue
import threading
import time


def _default_engine() -> object:
    import pyttsx3

    return pyttsx3.init()


class AsyncTTSEngine:
    """Antrikan ucapan; `speak()` hanya menaruh pesan di Queue."""

    def __init__(self, rate: int = 150, engine_factory=None) -> None:
        self.rate = rate
        self._factory = engine_factory or _default_engine
        self._queue: queue.Queue = queue.Queue()
        self._ready = threading.Event()
        self.available = False
        self._thread = threading.Thread(
            target=self._run, name="tts-worker", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        try:
            engine = self._factory()
            engine.setProperty("rate", self.rate)
        except Exception:
            self.available = False
            self._ready.set()
            return
        self.available = True
        self._ready.set()
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                text, mode, rate = item
                if rate is not None:
                    engine.setProperty("rate", rate)
                engine.say(self._prepare(text, mode))
                engine.runAndWait()
            except Exception:
                self.available = False
            finally:
                self._queue.task_done()

    @staticmethod
    def _prepare(text: str, mode: str) -> str:
        if mode == "sentence" and text and text[-1] not in ".!?":
            return f"{text}."
        return text

    def speak(self, text: str, mode: str = "sentence",
              rate: int | None = None) -> bool:
        """Non-blocking: kembalikan False bila TTS tidak tersedia."""
        if not self._ready.is_set() and not self._thread.is_alive():
            return False
        self._queue.put((text, mode, rate))
        return True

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
        self._queue.put(None)
        self._thread.join(timeout)
