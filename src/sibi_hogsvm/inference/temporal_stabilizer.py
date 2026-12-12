"""Stabilisasi temporal prediksi dan perangkaian huruf terkunci."""
from __future__ import annotations

import time
from collections import Counter, deque


class TemporalStabilizer:
    """Redam kedipan frame dan kunci huruf setelah dwell time stabil."""

    def __init__(
        self,
        buffer_size: int = 15,
        dwell_time_sec: float = 1.2,
        cooldown_sec: float = 1.0,
        clock=time.monotonic,
    ) -> None:
        if buffer_size < 1:
            raise ValueError("buffer_size minimal 1")
        if dwell_time_sec <= 0:
            raise ValueError("dwell_time_sec harus positif")
        self.buffer: deque[str | None] = deque(maxlen=buffer_size)
        self.dwell_time_sec = dwell_time_sec
        self.cooldown_sec = cooldown_sec
        self._clock = clock
        self._candidate: str | None = None
        self._since: float | None = None
        self._last_lock: float | None = None

    def _stable_label(self) -> str | None:
        counts = Counter(label for label in self.buffer if label)
        if not counts:
            return None
        label, count = counts.most_common(1)[0]
        return label if count * 2 > len(self.buffer) else None

    def update(self, label: str | None, is_confident: bool,
               now: float | None = None) -> dict:
        """Simpan satu frame; kembalikan status stabil/locked."""
        moment = self._clock() if now is None else now
        self.buffer.append(label if is_confident else None)
        stable = self._stable_label()

        if not is_confident or stable is None or stable != self._candidate:
            self._candidate = stable if is_confident else None
            self._since = moment

        elapsed = 0.0 if self._since is None else moment - self._since
        locked = False
        if (
            is_confident
            and stable is not None
            and stable == self._candidate
            and elapsed >= self.dwell_time_sec
            and (
                self._last_lock is None
                or moment - self._last_lock >= self.cooldown_sec
            )
        ):
            locked = True
            self._last_lock = moment
            self._since = moment

        return {
            "letter": stable if is_confident else None,
            "stable": stable,
            "locked": locked,
            "is_confident": is_confident,
            "progress": min(elapsed / self.dwell_time_sec, 1.0),
        }

    def reset(self, now: float | None = None) -> dict:
        """Kosongkan buffer dan timer, mis. saat tangan keluar dari frame."""
        self.buffer.clear()
        self._candidate = None
        self._since = self._clock() if now is None else now
        return {
            "letter": None,
            "stable": None,
            "locked": False,
            "is_confident": False,
            "progress": 0.0,
        }


class FingerspellingBuffer:
    """Rangkai huruf terkunci menjadi kata dan kalimat."""

    def __init__(self) -> None:
        self.words: list[str] = []
        self.word: list[str] = []

    def append_char(self, char: str) -> str:
        if not char:
            raise ValueError("karakter kosong tidak dapat ditambahkan")
        self.word.append(char)
        return self.text()

    def add_space(self) -> str:
        """Selesaikan kata berjalan; kembalikan kata yang siap diucapkan."""
        last_word = "".join(self.word)
        if not last_word:
            return ""
        self.words.append(last_word)
        self.word = []
        return last_word

    def backspace(self) -> str:
        """Hapus satu karakter terakhir (membuka kembali kata terakhir)."""
        if self.word:
            self.word.pop()
        elif self.words:
            self.word = list(self.words.pop())
            if self.word:
                self.word.pop()
        return self.text()

    def clear(self) -> None:
        self.words = []
        self.word = []

    def text(self) -> str:
        parts = list(self.words)
        if self.word:
            parts.append("".join(self.word))
        return " ".join(parts)
