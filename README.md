# Voice Biometric Verification (Siamese CNN)

Speaker verification from short voice clips: given two recordings, the model
outputs the probability that they were spoken by the same person. Includes a
Streamlit demo for trying it in the browser.

![Score distribution on held-out speakers](assets/score_distribution.png)

## How it works

1. **Features.** Each clip is resampled to 16 kHz and converted to 13 MFCCs,
   cropped or padded to 100 frames (~3 s), giving a 13×100 "image" per clip.
2. **Embedding network.** A small CNN (two conv → batch-norm → ReLU → max-pool
   blocks, then a dense layer) maps each MFCC image to a 128-d voice embedding.
3. **Siamese head.** Both clips go through the *same* embedding network. The
   absolute difference of the two embeddings is passed through a linear layer
   and a sigmoid to produce a same-speaker score in [0, 1].
4. **Training.** Binary cross-entropy on balanced same/different-speaker
   pairs built from LibriSpeech, split by speaker so validation voices are
   never seen during training.

## Results

Evaluated on **LibriSpeech test-clean**: 40 speakers the model never heard
during training, 4,000 balanced pairs.

| Metric | Value |
| --- | --- |
| Accuracy (threshold 0.5) | 75.8% |
| Equal error rate | 25.2% |

Reproduce with `python evaluate.py --speakers data/LibriSpeech/test-clean`.

## Quick start

```bash
pip install -r requirements.txt

# Browser demo: upload two clips (try the ones in samples/)
streamlit run voice_demo.py

# Command line
python evaluate.py samples/speaker_a_1.wav samples/speaker_a_2.wav --plot
#   Score 0.9892 -> SAME speaker
python evaluate.py samples/speaker_a_1.wav samples/speaker_b_1.wav
#   Score 0.0000 -> DIFFERENT speakers

# Record your own 3-second clip
python record.py me.wav
```

The clips in `samples/` were generated with macOS text-to-speech voices, so
they can be shared freely.

## Training from scratch

Download [LibriSpeech](https://www.openslr.org/12) `dev-clean` (training) and
`test-clean` (evaluation) into `data/LibriSpeech/`, then:

```bash
python train.py --speakers data/LibriSpeech/dev-clean --epochs 20
python evaluate.py --speakers data/LibriSpeech/test-clean --plot
```

## Project layout

| File | Purpose |
| --- | --- |
| `siamese.py` | MFCC extraction, embedding CNN, Siamese network, pair dataset |
| `train.py` | Builds speaker-disjoint pairs and trains the model |
| `evaluate.py` | Accuracy / EER on held-out speakers, or compare two clips |
| `voice_demo.py` | Streamlit web demo |
| `record.py` | Record a clip from the microphone |
| `siamese_model.pth` | Trained weights (~2.5 MB) |

## Limitations and next steps

- Uses only ~3 s of audio and a compact CNN, so it is a prototype rather than a
  production authenticator. Longer clips, more training speakers
  (e.g. LibriSpeech `train-clean-100`), and a metric-learning loss
  (contrastive / triplet) would be the next improvements.
- No anti-spoofing: a recording or a good voice clone of the target speaker
  would be accepted.
