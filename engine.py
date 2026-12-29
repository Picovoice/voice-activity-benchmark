from enum import Enum
from typing import (
    Dict,
    Hashable,
    NamedTuple,
    Optional
)

import numpy as np
import pvcobra
import torch
import webrtcvad
from silero_vad import load_silero_vad

from mixer import (
    DEFAULT_FRAME_LEN,
    DEFAULT_SAMPLERATE
)


class Engines(Enum):
    COBRA = 'Cobra'
    SILERO = 'Silero'
    WEBRTC = 'WebRTC'


class ThresholdInfo(NamedTuple):
    min: float
    max: float
    step: float


class Engine(object):
    def process(self, pcm: np.ndarray, frame_key: Hashable) -> bool:
        raise NotImplementedError()

    def frame_length(self) -> int:
        raise NotImplementedError()

    def release(self) -> None:
        raise NotImplementedError()

    def __str__(self) -> str:
        raise NotImplementedError()

    @staticmethod
    def threshold_info(engine_type: Engines) -> ThresholdInfo:
        if engine_type is Engines.COBRA:
            return ThresholdInfo(0.0, 1.0, 0.005)
        elif engine_type is Engines.SILERO:
            return ThresholdInfo(0.0, 1.0, 0.005)
        elif engine_type is Engines.WEBRTC:
            return ThresholdInfo(0, 3, 1)
        else:
            raise ValueError('no threshold range for `%s`' % engine_type)

    @staticmethod
    def create(engine_type: Engines, threshold: float, pv_access_key: Optional[str] = None) -> 'Engine':
        if engine_type is Engines.COBRA:
            if pv_access_key is None:
                raise ValueError('`pv_access_key` is required for %s' % engine_type.value)
            return CobraEngine(threshold, pv_access_key)
        elif engine_type is Engines.SILERO:
            return SileroEngine(threshold)
        elif engine_type is Engines.WEBRTC:
            return WebRTCEngine(threshold)
        else:
            raise ValueError('cannot create engine of type `%s`' % engine_type)


class CobraEngine(Engine):
    _DEVICE = 'cpu:1'
    _cache: Dict[Hashable, float] = dict()

    def __init__(self, threshold: float, pv_access_key: str) -> None:
        self._cobra = pvcobra.create(access_key=pv_access_key, device=self._DEVICE)
        self._threshold = threshold

    def process(self, pcm: np.ndarray, frame_key: Hashable) -> bool:
        assert pcm.dtype == np.int16

        if frame_key not in self._cache:
            self._cache[frame_key] = self._cobra.process(pcm)

        return self._cache[frame_key] >= self._threshold

    def frame_length(self) -> int:
        return self._cobra.frame_length

    def release(self) -> None:
        self._cobra.delete()

    def __str__(self) -> str:
        return Engines.COBRA.value


class SileroEngine(Engine):
    _cache: Dict[Hashable, float] = dict()

    def __init__(self, threshold: float) -> None:
        self._model = load_silero_vad(onnx=True)
        self._threshold = threshold

    def process(self, pcm: np.ndarray, frame_key: Hashable) -> bool:
        assert pcm.dtype == np.int16

        if frame_key not in self._cache:
            pcm_float = pcm.astype(np.float32) / 32767.0
            self._cache[frame_key] = self._model(torch.from_numpy(pcm_float), DEFAULT_SAMPLERATE).item()

        return self._cache[frame_key] >= self._threshold

    def frame_length(self) -> int:
        assert DEFAULT_SAMPLERATE == 16000
        return DEFAULT_FRAME_LEN

    def release(self) -> None:
        del self._model

    def __str__(self) -> str:
        return Engines.SILERO.value


class WebRTCEngine(Engine):
    _FRAME_SEC = 0.03

    def __init__(self, threshold: float) -> None:
        self._vad = webrtcvad.Vad(int(threshold))

    def process(self, pcm: np.ndarray, frame_key: Hashable) -> bool:
        assert pcm.dtype == np.int16

        return self._vad.is_speech(pcm.tobytes(), DEFAULT_SAMPLERATE)

    def frame_length(self) -> int:
        return int(DEFAULT_SAMPLERATE * self._FRAME_SEC)

    def release(self) -> None:
        pass

    def __str__(self) -> str:
        return Engines.WEBRTC.value
