# Action 4: Log-mel CNN from scratch

## Why

This experiment tests whether a compact convolutional network can learn useful
sound features from ESC-50 alone. It contrasts learned spectro-temporal
patterns with the MFCC baseline without using an image-pretrained network.

## How

The model converts mono 22.05 kHz waveforms to 128-bin log-mel features and
normalizes each example. Four convolutional blocks feed a global pooled
classifier. Training uses AdamW, validation-fold checkpoint selection,
early stopping, optional CUDA mixed precision, and optional waveform noise
augmentation.

## Use

```powershell
.\.venv\Scripts\python.exe -m esc50 train --model cnn --epochs 25 --noise-aug
.\.venv\Scripts\python.exe -m esc50 train --model cnn --fold 1 --epochs 3 --batch-size 16
```

GPU is selected automatically when available. Model checkpoints are stored at
`outputs\cnn_fold_N.pt`. Use a smaller `--batch-size` if GPU memory is
insufficient.
