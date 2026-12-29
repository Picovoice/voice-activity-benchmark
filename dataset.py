import glob
import os
from enum import Enum
from typing import Sequence

import numpy as np
import soundfile
from numpy.typing import DTypeLike


class Datasets(Enum):
    DEMAND = 'DEMAND'
    LIBRI_SPEECH = 'LibriSpeech'


class Dataset(object):
    def __init__(self, paths: Sequence[str]) -> None:
        if len(paths) == 0:
            raise ValueError('no audio files found for %s, check the dataset path' % self)

        self._paths = sorted(paths)
        self._random = np.random.RandomState(seed=778)

    def get(self, index: int, dtype: DTypeLike = np.int16) -> np.ndarray:
        path = self._paths[index]
        pcm, sample_rate = soundfile.read(path, dtype=dtype)
        if sample_rate != self.sample_rate():
            raise ValueError(
                'expected a sample rate of %d but got %d for `%s`' % (self.sample_rate(), sample_rate, path))

        return pcm

    def random(self, dtype: DTypeLike = np.int16) -> np.ndarray:
        return self.get(self._random.randint(low=0, high=self.size()), dtype=dtype)

    def size(self) -> int:
        return len(self._paths)

    def __str__(self) -> str:
        raise NotImplementedError()

    @staticmethod
    def sample_rate() -> int:
        return 16000

    @classmethod
    def create(cls, dataset: Datasets, path: str) -> 'Dataset':
        if dataset is Datasets.DEMAND:
            return DEMANDDataset(path)
        elif dataset is Datasets.LIBRI_SPEECH:
            return LibriSpeechDataset(path)
        else:
            raise ValueError('cannot create dataset of type `%s`' % dataset)


class DEMANDDataset(Dataset):
    BLOCKLIST = {
        'DLIVING',
        'OMEETING',
        'PCAFETER',
        'PRESTO',
        'SCAFE',
        'SPSQUARE',
        'TBUS',
        'TMETRO',
    }

    def __init__(self, path: str) -> None:
        paths = glob.glob(os.path.join(glob.escape(path), '*', '*.wav'))
        super().__init__([x for x in paths if os.path.basename(os.path.dirname(x)) not in self.BLOCKLIST])

    def __str__(self) -> str:
        return Datasets.DEMAND.value


class LibriSpeechDataset(Dataset):
    def __init__(self, path: str) -> None:
        super().__init__(glob.glob(os.path.join(glob.escape(path), '*', '*', '*.flac')))

    def __str__(self) -> str:
        return Datasets.LIBRI_SPEECH.value
