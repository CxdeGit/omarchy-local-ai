"""The Danish Whisper Small INT8 runtime."""

from pathlib import Path
import threading

import numpy as np
from faster_whisper import WhisperModel


class DanishWhisperSTTEngine:
  def __init__(self, directory: Path, threads: int) -> None:
    self.files = sorted(str(path) for path in directory.iterdir() if path.is_file())
    self._model = WhisperModel(
      str(directory), device="cpu", compute_type="int8", cpu_threads=min(threads, 4),
      local_files_only=True,
    )
    self._lock = threading.Lock()

  def transcribe(self, samples: np.ndarray, sample_rate: int) -> tuple[str, str]:
    if not samples.size:
      return "", ""
    if sample_rate != 16000:
      from scipy.signal import resample_poly
      from math import gcd

      divisor = gcd(sample_rate, 16000)
      samples = resample_poly(samples, 16000 // divisor, sample_rate // divisor)
    with self._lock:
      segments, _ = self._model.transcribe(
        samples, language="da", beam_size=1, condition_on_previous_text=False,
      )
      text = " ".join(segment.text.strip() for segment in segments).strip()
    return text, "da" if text else ""
