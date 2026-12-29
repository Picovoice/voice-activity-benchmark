#
# Copyright 2024-2026 Picovoice Inc.
#
# You may not use this file except in compliance with the license.
# A copy of the license is located in the "LICENSE" file accompanying this source.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.
#

import argparse
import time

import numpy as np
import soundfile

from engine import (
    Engine,
    Engines
)
from mixer import DEFAULT_SAMPLERATE


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--wav-path', required=True)
    parser.add_argument('--engine', choices=[x.value for x in Engines], required=True)
    parser.add_argument('--pv-access-key', default=None, help='Picovoice AccessKey, only required for Cobra')
    args = parser.parse_args()

    engine_type = Engines(args.engine)
    if engine_type is Engines.COBRA and args.pv_access_key is None:
        parser.error('`--pv-access-key` is required for %s' % engine_type.value)

    pcm, sample_rate = soundfile.read(args.wav_path, dtype=np.int16)
    if sample_rate != DEFAULT_SAMPLERATE:
        parser.error('expected a sample rate of %d but got %d' % (DEFAULT_SAMPLERATE, sample_rate))
    if pcm.ndim != 1:
        parser.error('expected single-channel audio')

    engine = Engine.create(engine_type, threshold=0, pv_access_key=args.pv_access_key)

    frame_length = engine.frame_length()
    num_frames = pcm.size // frame_length
    if num_frames == 0:
        parser.error('audio is shorter than one frame')

    processing_sec = 0.0
    for i in range(num_frames):
        frame = pcm[(i * frame_length):((i + 1) * frame_length)]

        start_sec = time.perf_counter()
        engine.process(frame, i)
        processing_sec += time.perf_counter() - start_sec

    engine.release()

    audio_sec = (num_frames * frame_length) / DEFAULT_SAMPLERATE
    print('%s real-time factor: %.6f' % (engine_type.value, processing_sec / audio_sec))


if __name__ == '__main__':
    main()
