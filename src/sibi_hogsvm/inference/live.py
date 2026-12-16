"""Pipeline demo live: deteksi tangan -> crop -> HOG-SVM -> stabilisasi -> TTS."""
from __future__ import annotations

from .temporal_stabilizer import FingerspellingBuffer, TemporalStabilizer

MODE_LETTER = "Huruf Langsung"
MODE_WORD = "Rangkai Kata"
WAITING_MESSAGE = "Menunggu tangan..."


class LiveSignPipeline:
    """Satu frame masuk, satu status keluar; dipakai OpenCV dan Streamlit."""

    def __init__(self, predictor, detector, config, tts=None,
                 mode: str = MODE_WORD, muted: bool = False) -> None:
        self.predictor = predictor
        self.detector = detector
        self.config = config
        self.tts = tts
        self.mode = mode
        self.muted = muted
        self.stabilizer = TemporalStabilizer(
            buffer_size=config.serve.buffer_size,
            dwell_time_sec=config.serve.dwell_time_sec,
            cooldown_sec=config.serve.dwell_time_sec,
        )
        self.buffer = FingerspellingBuffer()

    @property
    def dwell_time_sec(self) -> float:
        return self.stabilizer.dwell_time_sec

    def speak(self, text: str, mode: str = "sentence") -> bool:
        """Ucapkan lewat TTS bila tersedia dan tidak mute."""
        if self.muted or not text:
            return False
        engine = self.tts
        if engine is None or not getattr(engine, "available", False):
            return False
        return bool(engine.speak(text, mode=mode,
                                 rate=self.config.serve.tts_rate))

    def set_muted(self, muted: bool) -> None:
        self.muted = bool(muted)

    def _with_plain_background(self, frame):
        """Latar di belakang tangan jadi polos bila detector mendukung."""
        segment = getattr(self.detector, "segment", None)
        if not callable(segment):
            return frame
        segmented = segment(frame)
        if segmented is None or segmented.shape[:2] != frame.shape[:2]:
            return frame
        return segmented

    def _detect_box(self, frame):
        """Kotak tangan; pakai kotak persegi 1:1 bila detector mendukung.

        Persegi 1:1 + padding 20% membuat ROI live identik dengan ROI data
        kalibrasi (`scripts/record_calibration.py`), sehingga `pad_to_square`
        pada praproses tidak menambah pergeseran skala.
        """
        square = getattr(self.detector, "detect_square", None)
        if callable(square):
            return square(frame)
        return self.detector.detect(frame)

    def process(self, frame, now: float | None = None) -> dict:
        """Deteksi tangan tiap frame; tanpa tangan tidak memanggil SVM."""
        box = self._detect_box(frame)
        if box is None:
            status = self.stabilizer.reset(now=now)
            return {"box": None, "top": [], "status": status,
                    "message": WAITING_MESSAGE, "locked": None,
                    "roi": None, "preprocessed": None}

        x1, y1, x2, y2 = box
        raw_roi = frame[y1:y2, x1:x2]
        if raw_roi.size == 0:
            status = self.stabilizer.reset(now=now)
            return {"box": None, "top": [], "status": status,
                    "message": WAITING_MESSAGE, "locked": None,
                    "roi": None, "preprocessed": None}

        roi = self._with_plain_background(frame)[y1:y2, x1:x2]
        result = self.predictor.predict_image(roi, top_k=3)
        top = [(item["label"], item["score"]) for item in result["top_k"]]
        status = self.stabilizer.update(
            result["prediction"]["label"], result["is_confident"], now=now
        )
        locked = status["letter"] if status["locked"] else None
        if locked:
            self._lock(locked)
        return {"box": box, "top": top, "status": status,
                "message": None, "locked": locked,
                "roi": raw_roi,
                "preprocessed": result.get("preprocessed")}

    def _lock(self, letter: str) -> None:
        if self.mode != MODE_LETTER:
            self.buffer.append_char(letter)
        self.speak(letter, "char")
