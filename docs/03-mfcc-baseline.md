# Action 3: MFCC + SVM baseline

## Why

The classic baseline trains quickly and gives the neural models a useful
reference point. MFCC summaries intentionally trade temporal detail for a small
feature vector.

## How

For each five-second clip, the pipeline calculates 40 MFCCs and their
first-order deltas, then summarizes each stream by its mean and standard
deviation. A `StandardScaler` and class-balanced RBF SVM are fit using the
training folds. Optionally, a noisy second copy of the training features is
included.

## Use

```powershell
.\.venv\Scripts\python.exe -m esc50 train --model mfcc
.\.venv\Scripts\python.exe -m esc50 train --model mfcc --fold 1 --noise-aug --noise-snr-db 10
```

Metrics are saved in `outputs\metrics.csv`; serialized fold models use
`outputs\mfcc_fold_N.joblib`. The implementation is CPU-based by design.
