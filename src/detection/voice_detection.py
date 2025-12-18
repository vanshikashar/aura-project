# src/detection/voice_detection.py

import threading
import time
import numpy as np
import sounddevice as sd

from utils.config import VOICE_RMS_CALM, VOICE_RMS_STRESS


class VoiceMonitor:
    """
    Continuously listens to microphone and calculates RMS.
    Uses thresholds to classify stress: calm / elevated / stressed.
    """

    def __init__(self, sample_rate=16000, block_duration=0.5):
        self.sample_rate = sample_rate
        self.block_size = int(sample_rate * block_duration)
        self.current_rms = 0.0
        self.stress_level = "unknown"
        self._stream = None
        self._lock = threading.Lock()

    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            print("Voice status:", status)
        mono = indata[:, 0]
        rms = float(np.sqrt(np.mean(mono**2)))

        with self._lock:
            self.current_rms = rms
            if rms < VOICE_RMS_CALM:
                self.stress_level = "calm"
            elif rms < VOICE_RMS_STRESS:
                self.stress_level = "elevated"
            else:
                self.stress_level = "stressed"

    def start(self):
        self._stream = sd.InputStream(
            channels=1,
            samplerate=self.sample_rate,
            blocksize=self.block_size,
            callback=self._audio_callback,
        )
        self._stream.start()

    def stop(self):
        if self._stream:
            self._stream.stop()
            self._stream.close()

    def get_status(self):
        with self._lock:
            return {
                "voice_rms": self.current_rms,
                "voice_stress": self.stress_level,
            }


def main():
    """Simple console tester for VoiceMonitor."""
    vm = VoiceMonitor()
    vm.start()
    print("Voice detection started. Speak into the mic. Ctrl+C to stop.")
    try:
        while True:
            status = vm.get_status()
            print(f"RMS: {status['voice_rms']:.4f}, Stress: {status['voice_stress']}")
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        vm.stop()


if __name__ == "__main__":
    main()
