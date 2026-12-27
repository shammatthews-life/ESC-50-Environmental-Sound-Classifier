# Action 7: Predict a sound label

## Why

Training should produce reusable checkpoints that can classify an audio clip
outside the training/evaluation loop.

## How

`predict` loads the selected fold checkpoint and applies that model's matching
preprocessing. Audio is decoded, converted to mono, resampled to 22.05 kHz for
the MFCC/CNN or 32 kHz for PANNs, then padded or trimmed to five seconds.
Neural models return a softmax probability for the predicted class; the SVM
prints its decision score.

## Use

First train the model and fold you plan to use:

```powershell
.\.venv\Scripts\python.exe -m esc50 train --model panns --fold 1 --epochs 25 --batch-size 2 --noise-aug
```

Then predict:

```powershell
.\.venv\Scripts\python.exe -m esc50 predict --model panns --fold 1 --audio "C:\audio\doorbell.wav" --noise-aug
```

The `--model`, `--fold`, `--noise-aug`, and `--noise-snr-db` settings must
match the checkpoint filename from training. The default SNR is 10 dB. Set
`--output-dir` to the same output directory if training used a custom one.

