"""Audio recording module using sounddevice."""

import io
import threading
import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wavfile


class Recorder:
    def __init__(self, sample_rate=16000, channels=1):
        self.sample_rate = sample_rate
        self.channels = channels
        self._frames = []
        self._recording = False
        self._lock = threading.Lock()
        self._stream = None

    @property
    def is_recording(self):
        return self._recording

    def start(self):
        """Start recording audio from the default microphone."""
        with self._lock:
            if self._recording:
                return
            self._frames = []
            self._recording = True
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="float32",
                callback=self._audio_callback,
            )
            self._stream.start()

    def stop(self):
        """Stop recording and return WAV bytes."""
        with self._lock:
            if not self._recording:
                return None
            self._recording = False
            if self._stream:
                self._stream.stop()
                self._stream.close()
                self._stream = None

        if not self._frames:
            return None

        audio = np.concatenate(self._frames, axis=0)
        # Convert float32 [-1, 1] to int16
        audio_int16 = (audio * 32767).astype(np.int16)

        buf = io.BytesIO()
        wavfile.write(buf, self.sample_rate, audio_int16)
        buf.seek(0)
        return buf.read()

    def _audio_callback(self, indata, frames, time_info, status):
        if self._recording:
            self._frames.append(indata.copy())
