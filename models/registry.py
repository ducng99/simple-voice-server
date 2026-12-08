from typing import Dict, Optional, Type

from models.cohere_stt import CohereSTT
from models.cohere_transcribe_2_nano_stt import CohereTranscribe2NanoSTT
from models.fluid_speech_stt import FluidSpeechSTT
from models.kokoro_tts import KokoroTTS
from models.qwen3_asr_stt import Qwen3ASRSTT
from models.underdog_bark_stt import UnderdogBarkSTT
from models.underdog_woof_tts import UnderdogWoofTTS

from models.base import STTModel, TTSModel

_stt_registry: Dict[str, Type[STTModel]] = {}
_tts_registry: Dict[str, Type[TTSModel]] = {}

_stt_instances: Dict[str, STTModel] = {}
_tts_instances: Dict[str, TTSModel] = {}


def register_stt(model_id: str, cls: Type[STTModel]):
    _stt_registry[model_id] = cls


def register_tts(model_id: str, cls: Type[TTSModel]):
    _tts_registry[model_id] = cls


def get_stt_model(model_id: str) -> Optional[STTModel]:
    if model_id in _stt_instances:
        return _stt_instances[model_id]
    if model_id not in _stt_registry:
        return None
    instance = _stt_registry[model_id]()
    _stt_instances[model_id] = instance
    return instance


def get_tts_model(model_id: str) -> Optional[TTSModel]:
    if model_id in _tts_instances:
        return _tts_instances[model_id]
    if model_id not in _tts_registry:
        return None
    instance = _tts_registry[model_id]()
    _tts_instances[model_id] = instance
    return instance


def list_stt_models() -> list[str]:
    return list(_stt_registry.keys())


def list_tts_models() -> list[str]:
    return list(_tts_registry.keys())


register_stt(CohereSTT.model_id, CohereSTT)
register_stt(CohereTranscribe2NanoSTT.model_id, CohereTranscribe2NanoSTT)
register_stt(FluidSpeechSTT.model_id, FluidSpeechSTT)
register_stt(Qwen3ASRSTT.model_id, Qwen3ASRSTT)
register_stt(UnderdogBarkSTT.model_id, UnderdogBarkSTT)
register_tts(KokoroTTS.model_id, KokoroTTS)
register_tts(UnderdogWoofTTS.model_id, UnderdogWoofTTS)
