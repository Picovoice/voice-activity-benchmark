import argparse
import csv
import logging
import os
from typing import (
    List,
    Optional,
    Sequence,
    Tuple
)

import numpy as np
import soundfile

from dataset import (
    Dataset,
    Datasets
)
from engine import (
    Engine,
    Engines
)
from mixer import (
    DEFAULT_FRAME_LEN,
    AudioLabels,
    create_test_files
)

logging.basicConfig(format='%(asctime)s:%(levelname)s:%(message)s', level=logging.INFO)

ROOT_FOLDER = os.path.dirname(os.path.abspath(__file__))
RESULTS_FOLDER = os.path.join(ROOT_FOLDER, 'results')
SPEECH_PATH = os.path.join(ROOT_FOLDER, 'benchmark_speech.wav')
LABEL_PATH = os.path.join(ROOT_FOLDER, 'benchmark_labels.txt')


def run_threshold(
        pcm: np.ndarray,
        labels: Sequence[int],
        engine_type: Engines,
        threshold: float,
        pv_access_key: Optional[str]) -> Tuple[float, float]:
    detector = Engine.create(engine_type, threshold=threshold, pv_access_key=pv_access_key)

    frame_length = detector.frame_length()
    num_frames = pcm.size // frame_length

    num_voice_frames = 0
    num_silence_frames = 0
    num_true_positives = 0
    num_false_positives = 0

    for i in range(num_frames):
        frame = pcm[(i * frame_length):((i + 1) * frame_length)]
        label = labels[round((i * frame_length) / DEFAULT_FRAME_LEN)]

        is_speech = detector.process(frame, '%d-%d' % (i, frame_length))

        if label == AudioLabels.VOICE.value:
            num_voice_frames += 1
            if is_speech:
                num_true_positives += 1
        elif label == AudioLabels.SILENCE.value:
            num_silence_frames += 1
            if is_speech:
                num_false_positives += 1

    detector.release()

    true_positive_rate = num_true_positives / num_voice_frames
    false_positive_rate = num_false_positives / num_silence_frames

    logging.info(
        '[%s - %.4f] TPR: %f FPR: %f' % (engine_type.value, threshold, true_positive_rate, false_positive_rate)
    )

    return true_positive_rate, false_positive_rate


def run(
        engine_type: Engines,
        speech_path: str,
        label_path: str,
        pv_access_key: Optional[str]
) -> List[Tuple[float, float, float]]:
    pcm, sample_rate = soundfile.read(speech_path, dtype=np.int16)
    assert sample_rate == Dataset.sample_rate()

    with open(label_path, 'r') as f:
        labels = [int(x) for x in f.read().split()]

    info = Engine.threshold_info(engine_type)
    num_thresholds = round((info.max - info.min) / info.step) + 1

    results = list()
    for threshold in np.linspace(info.min, info.max, num_thresholds).tolist():
        true_positive_rate, false_positive_rate = run_threshold(pcm, labels, engine_type, threshold, pv_access_key)
        results.append((threshold, true_positive_rate, false_positive_rate))

    return results


def save(engine_type: Engines, results: Sequence[Tuple[float, float, float]]) -> None:
    os.makedirs(RESULTS_FOLDER, exist_ok=True)

    path = os.path.join(RESULTS_FOLDER, '%s.csv' % engine_type.value)
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['threshold', 'true_positive_rate', 'false_positive_rate'])
        for threshold, true_positive_rate, false_positive_rate in results:
            writer.writerow(['%.4f' % threshold, true_positive_rate, false_positive_rate])

    logging.info('saved results to %s' % path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--librispeech-dataset-path', required=True)
    parser.add_argument('--demand-dataset-path', required=True)
    parser.add_argument('--engine', choices=[x.value for x in Engines], required=True)
    parser.add_argument('--pv-access-key', default=None, help='Picovoice AccessKey, only required for Cobra')
    args = parser.parse_args()

    engine_type = Engines(args.engine)
    if engine_type is Engines.COBRA and args.pv_access_key is None:
        parser.error('`--pv-access-key` is required for %s' % engine_type.value)

    if not os.path.exists(SPEECH_PATH) or not os.path.exists(LABEL_PATH):
        speech_dataset = Dataset.create(Datasets.LIBRI_SPEECH, args.librispeech_dataset_path)
        logging.info('loaded librispeech dataset with %d examples' % speech_dataset.size())

        noise_dataset = Dataset.create(Datasets.DEMAND, args.demand_dataset_path)
        logging.info('loaded demand dataset with %d examples' % noise_dataset.size())

        create_test_files(
            speech_path=SPEECH_PATH,
            label_path=LABEL_PATH,
            speech_dataset=speech_dataset,
            noise_dataset=noise_dataset
        )
    else:
        logging.info('using existing test files `%s` and `%s`' % (SPEECH_PATH, LABEL_PATH))

    results = run(
        engine_type=engine_type,
        speech_path=SPEECH_PATH,
        label_path=LABEL_PATH,
        pv_access_key=args.pv_access_key
    )

    save(engine_type, results)


if __name__ == '__main__':
    main()
