"""Local GPU speech models for Voice, loaded only when selected by the recipe."""

from contextlib import nullcontext
from pathlib import Path
import threading

import numpy as np
import torch


def require_gpu():
  if not torch.cuda.is_available():
    raise RuntimeError("Danish GPU Voice requires a CUDA or ROCm device")


class EddaSTTEngine:
  def __init__(self, directory: Path) -> None:
    from transformers import pipeline

    require_gpu()
    self.files = sorted(str(path) for path in directory.iterdir() if path.is_file())
    self._pipeline = pipeline(
      "automatic-speech-recognition", model=str(directory), device="cuda",
      dtype=torch.float16, chunk_length_s=30, trust_remote_code=False,
      model_kwargs={"use_safetensors": True, "local_files_only": True},
    )
    self._lock = threading.Lock()

  def transcribe(self, samples: np.ndarray, sample_rate: int) -> tuple[str, str]:
    if not samples.size:
      return "", ""
    with self._lock, torch.inference_mode():
      result = self._pipeline(
        {"raw": samples, "sampling_rate": sample_rate},
        generate_kwargs={"language": "da", "task": "transcribe", "num_beams": 5},
      )
    text = str(result["text"]).strip()
    return text, "da" if text else ""


class ChatterboxTTSEngine:
  languages = frozenset({"da"})
  voice_names = ["woman"]

  def __init__(self, directory: Path, precision: str) -> None:
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    require_gpu()
    self.files = sorted(str(path) for path in directory.iterdir() if path.is_file())
    self._model = ChatterboxMultilingualTTS.from_local(directory, device="cuda")
    self.sample_rate = self._model.sr
    self._precision = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    self._lock = threading.Lock()
    self.synthesize("Hej, jeg er klar til at hjælpe.", "woman", 1.08, "da")

  def synthesize(self, text: str, voice: str, speed: float, language: str) -> bytes:
    if not text:
      return b""
    if voice not in self.voice_names:
      raise ValueError(f"unsupported voice: {voice}")
    precision = (torch.autocast(device_type="cuda", dtype=self._precision)
                 if self._precision is not None else nullcontext())
    with self._lock, torch.inference_mode(), precision:
      samples = self._model.generate(text, language_id=language).float().cpu().numpy().reshape(-1)
    speed = max(0.5, min(2.0, speed))
    if speed != 1.0:
      from librosa.effects import time_stretch

      samples = time_stretch(samples, rate=speed)
    return (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
