from enum import Enum
from typing import (
    List,
    Sequence,
    Tuple
)

import numpy as np
import soundfile

from dataset import Dataset

DEFAULT_SAMPLERATE = Dataset.sample_rate()
DEFAULT_FRAME_LEN = 512
SILENCE_SEC = 20
SILENCE_FRAMES = (SILENCE_SEC * DEFAULT_SAMPLERATE) // DEFAULT_FRAME_LEN
SILENCE_SAMPLES = SILENCE_FRAMES * DEFAULT_FRAME_LEN


class AudioLabels(Enum):
    SILENCE = 0
    UNKNOWN = 1
    VOICE = 2


def _frame_energies(pcm: np.ndarray) -> np.ndarray:
    num_frames = pcm.size // DEFAULT_FRAME_LEN
    frames = pcm[:(num_frames * DEFAULT_FRAME_LEN)].reshape((num_frames, DEFAULT_FRAME_LEN))

    return (frames ** 2).sum(axis=1)


def _speech_scale(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> float:
    assert speech.shape[0] == noise.shape[0]

    speech_energy = _frame_energies(speech).max()
    if speech_energy == 0:
        return 0

    noise_energy = _frame_energies(noise).max()

    return np.sqrt((noise_energy * (10 ** (snr_db / 10))) / speech_energy)


def _max_abs(x: np.ndarray) -> float:
    return max(np.max(x), np.abs(np.min(x)))


def _mix_noise(speech_parts: Sequence[np.ndarray], noise_dataset: Dataset, snr_db: float) -> np.ndarray:
    speech_length = sum(len(x) for x in speech_parts)

    noise_parts = list()
    noise_length = 0
    while noise_length < speech_length:
        noise = noise_dataset.random(dtype=np.float32)
        noise_parts.append(noise / _max_abs(noise))
        noise_length += noise.size

    res = np.concatenate(noise_parts)[:speech_length]

    start_index = 0
    for speech_part in speech_parts:
        end_index = start_index + len(speech_part)
        speech_scale = _speech_scale(speech_part, res[start_index:end_index], snr_db)
        res[start_index:end_index] += speech_part * speech_scale
        start_index = end_index

    return res


def _label_frames(
        pcm: np.ndarray,
        voice_threshold: float = 1e-2,
        silence_threshold: float = 5e-4,
        radius: int = 5) -> np.ndarray:
    pcm = np.copy(pcm)
    pcm[0] = 0
    pcm[1:] = pcm[1:] - 0.97 * pcm[:-1]

    energies = _frame_energies(pcm[DEFAULT_FRAME_LEN:].astype(np.float64))
    energies /= energies.max()

    labels = np.full(len(energies), AudioLabels.UNKNOWN.value, dtype=np.int16)
    labels[energies >= voice_threshold] = AudioLabels.VOICE.value
    labels[energies <= silence_threshold] = AudioLabels.SILENCE.value

    for i in np.flatnonzero(labels == AudioLabels.VOICE.value):
        neighbours = labels[max(i - radius + 1, 0):(i + radius)]
        neighbours[neighbours != AudioLabels.VOICE.value] = AudioLabels.UNKNOWN.value

    return labels


def _assemble_speech(speech_dataset: Dataset) -> Tuple[List[np.ndarray], np.ndarray]:
    speech_parts = list()
    label_parts = list()

    silence_pcm = np.zeros(SILENCE_SAMPLES)
    silence_labels = np.full(SILENCE_FRAMES, AudioLabels.SILENCE.value, dtype=np.int16)

    for i in range(speech_dataset.size()):
        pcm = speech_dataset.get(i, dtype=np.float32)
        pcm = pcm[:(len(pcm) // DEFAULT_FRAME_LEN) * DEFAULT_FRAME_LEN]

        labels = _label_frames(pcm)
        pcm = pcm[DEFAULT_FRAME_LEN:]
        assert len(pcm) == (len(labels) * DEFAULT_FRAME_LEN)

        speech_parts.extend([pcm, silence_pcm])
        label_parts.extend([labels, silence_labels])

    return speech_parts, np.concatenate(label_parts)


def create_test_files(
        speech_path: str,
        label_path: str,
        speech_dataset: Dataset,
        noise_dataset: Dataset,
        snr_db: float = 0) -> None:
    speech_parts, labels = _assemble_speech(speech_dataset)

    speech = _mix_noise(speech_parts, noise_dataset, snr_db)
    speech /= _max_abs(speech)

    soundfile.write(speech_path, speech, samplerate=DEFAULT_SAMPLERATE)

    with open(label_path, 'w') as f:
        for label in labels:
            f.write('%d\n' % label)
