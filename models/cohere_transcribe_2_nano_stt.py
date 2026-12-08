import io

import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from models.base import STTModel


class CohereTranscribe2NanoSTT(STTModel):
    """Cohere Transcribe 2 Nano (450M) — multilingual ASR with word timestamps.

    Requires transformers >= 5.27 (``cohere_asr_v2`` architecture).
    """

    model_id = "CohereLabs/cohere-transcribe-2.0-nano"

    def __init__(self):
        print(f"Loading STT model {self.model_id}...")
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_id, device_map="auto"
        )
        self._model.eval()
        print("Cohere Transcribe 2 Nano STT model ready.")

    def transcribe(self, audio_bytes: bytes, language: str = "en") -> str:
        audio_array, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32")

        if audio_array.ndim > 1:
            audio_array = audio_array.mean(axis=1)
        if sample_rate != 16000:
            import resampy

            audio_array = resampy.resample(audio_array, sample_rate, 16000)

        # Audio longer than 35 s is split automatically at quiet points and
        # rejoined via `audio_chunk_index`; `language=None` enables detection.
        inputs = self._processor.apply_transcription_request(
            audio_array, language=language or None
        ).to(self._model.device, self._model.dtype)

        with torch.no_grad():
            outputs = self._model.generate(**inputs)

        text = self._processor.decode(
            outputs,
            skip_special_tokens=True,
            audio_chunk_index=inputs["audio_chunk_index"],
        )
        if isinstance(text, list):
            text = text[0] if len(text) == 1 else " ".join(text)
        return text.strip()
