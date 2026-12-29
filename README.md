# Voice Activity Benchmark

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://github.com/Picovoice/voice-activity-benchmark/blob/master/LICENSE)

Made in Vancouver, Canada by [Picovoice](https://picovoice.ai)

This repo is a framework for benchmarking voice activity detection (VAD) engines in terms of accuracy and runtime.

## Table of Contents

- [Data](#data)
- [Metrics](#metrics)
- [Engines](#engines)
- [Usage](#usage)
- [Results](#results)

## Data

- [LibriSpeech](http://www.openslr.org/12/) `test-clean` is used as the voice dataset. It can be downloaded from
  [OpenSLR](http://www.openslr.org/resources/12/test-clean.tar.gz).
- [DEMAND](https://pubs.aip.org/asa/poma/article/19/1/035081/838946/The-Diverse-Environments-Multi-channel-Acoustic) is
  used as the noise dataset. It has noise recordings from 18 different environments (e.g. kitchen, office, traffic). The
  16 kHz version can be downloaded from [Kaggle](https://www.kaggle.com/datasets/aanhari/demand-dataset).

To simulate real-world situations, the voice data is mixed with noise at a signal-to-noise ratio (SNR) of 0 dB. Noise
environments containing distinct voice data are filtered out.

## Metrics

### True Positive Rate

True positive rate (TPR) is the number of voice frames detected as voice over the total number of voice frames.

### False Positive Rate

False positive rate (FPR) is the number of non-voice frames detected as voice over the total number of non-voice frames.

### Receiver Operating Characteristic Curve

The receiver operating characteristic (ROC) curve plots TPR against FPR over a range of detection thresholds. It can be
used to characterize performance differences between engines.

### Real-Time Factor

Real-time factor (RTF) is the ratio of processing time to audio length. An engine with a lower RTF is more
computationally efficient.

## Engines

- [Picovoice Cobra](https://github.com/Picovoice/cobra)
- [Silero VAD](https://github.com/snakers4/silero-vad)
- [WebRTC VAD](https://github.com/wiseman/py-webrtcvad)

The version of each engine is listed in [requirements.txt](requirements.txt).

## Usage

This benchmark has been developed and tested on `Ubuntu 22.04` using `Python 3.12`.

1. Download the [LibriSpeech](http://www.openslr.org/resources/12/test-clean.tar.gz) and
   [DEMAND](https://www.kaggle.com/datasets/aanhari/demand-dataset) datasets.
2. Install the requirements:

```console
pip3 install -r requirements.txt
```

### Accuracy Benchmark Usage

In the commands below, replace `${LIBRISPEECH_DATASET_PATH}` and `${DEMAND_DATASET_PATH}` with the paths to the
datasets. The results are saved to the [results](results) folder.

The first run creates the mixed audio (`benchmark_speech.wav`) and its labels (`benchmark_labels.txt`), which are reused
by later runs. Delete both files to create them again.

#### Picovoice Cobra Instructions

Replace `${PICOVOICE_ACCESS_KEY}` with your AccessKey from the [Picovoice Console](https://console.picovoice.ai/).

```console
python3 benchmark.py \
--librispeech-dataset-path ${LIBRISPEECH_DATASET_PATH} \
--demand-dataset-path ${DEMAND_DATASET_PATH} \
--engine Cobra \
--pv-access-key ${PICOVOICE_ACCESS_KEY}
```

#### Silero VAD Instructions

```console
python3 benchmark.py \
--librispeech-dataset-path ${LIBRISPEECH_DATASET_PATH} \
--demand-dataset-path ${DEMAND_DATASET_PATH} \
--engine Silero
```

#### WebRTC VAD Instructions

```console
python3 benchmark.py \
--librispeech-dataset-path ${LIBRISPEECH_DATASET_PATH} \
--demand-dataset-path ${DEMAND_DATASET_PATH} \
--engine WebRTC
```

#### Plotting the Results

After running all three engines, use the following command to save the ROC curves to `results/plots` and print the
results table:

```console
python3 plot.py
```

### Runtime Benchmark Usage

In the commands below, replace `${WAV_PATH}` with the path to a 16 kHz WAV file.

#### Python

Replace `${ENGINE}` with `Cobra`, `Silero`, or `WebRTC`. `--pv-access-key` is only required for Cobra, which runs on a
single CPU thread.

```console
python3 -m runtime.runtime_test \
--wav-path ${WAV_PATH} \
--engine ${ENGINE} \
--pv-access-key ${PICOVOICE_ACCESS_KEY}
```

#### C

The C runtime benchmark only supports Cobra. Replace `${COBRA_LIBRARY_PATH}` with the path to the Cobra library for your
platform.

```console
git clone --recursive https://github.com/Picovoice/cobra.git runtime/cobra
cmake -S runtime -B runtime/build && cmake --build runtime/build
./runtime/build/cobra_runtime -l ${COBRA_LIBRARY_PATH} -a ${PICOVOICE_ACCESS_KEY} -w ${WAV_PATH}
```

## Results

### Accuracy

The results below were generated at an SNR of 0 dB, computed from the peak frame energy of the voice and noise.

#### ROC Curve

![](results/plots/roc.png)

#### ROC Curve (TPR above 50% and FPR below 5%)

![](results/plots/roc_zoomed.png)

#### True Positive Rate at Fixed False Positive Rates

| Engine | TPR at 1% FPR | TPR at 5% FPR |
|:------:|:-------------:|:-------------:|
| Cobra  |     95.6%     |     99.2%     |
| Silero |     95.8%     |     99.1%     |
| WebRTC |     35.9%     |     49.2%     |

WebRTC VAD only has four operating points, so its values are linearly interpolated.

### Runtime

#### Engine Comparison

Measured on an Ubuntu 22.04 machine with an AMD CPU (`AMD Ryzen 9 5900X (12) @ 3.70GHz`).

| Engine | Language |   RTF    |
|:------:|:--------:|:--------:|
| Cobra  |    C     | 0.000234 |
| Cobra  |  Python  | 0.00217  |
| Silero |  Python  | 0.00357  |

#### Cobra Real-Time Factor

|               Device                |  RTF   |
|:-----------------------------------:|:------:|
|          Raspberry Pi Zero          | 0.037  |
| Laptop (Intel® Core™ Ultra 7 155H)  | 0.0002 |