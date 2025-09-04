import numpy as np
import simpleaudio as sa
from typing import Optional


class AudioAlerter:
    def __init__(self, frequency_hz: int = 880, duration_ms: int = 600):
        self.frequency_hz = frequency_hz
        self.duration_ms = duration_ms

    def _generate_tone(self) -> np.ndarray:
        sample_rate = 44100
        t = np.linspace(0, self.duration_ms / 1000.0, int(sample_rate * self.duration_ms / 1000.0), False)
        tone = 0.5 * np.sin(2 * np.pi * self.frequency_hz * t)
        audio = (tone * 32767).astype(np.int16)
        return audio

    def play(self) -> None:
        try:
            audio = self._generate_tone()
            play_obj = sa.play_buffer(audio, 1, 2, 44100)
            play_obj.wait_done()
        except Exception:
            pass
