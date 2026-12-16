"""Record a short mono clip from the microphone at the model's sample rate.

    python record.py my_voice.wav --seconds 3
"""

import argparse

import sounddevice as sd
import soundfile as sf

from siamese import SAMPLE_RATE


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", help="where to save the .wav")
    parser.add_argument("--seconds", type=float, default=3.0)
    args = parser.parse_args()

    print(f"Recording for {args.seconds:g} seconds...")
    audio = sd.rec(int(args.seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1)
    sd.wait()
    sf.write(args.output, audio, SAMPLE_RATE)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
