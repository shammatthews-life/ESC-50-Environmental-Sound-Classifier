# Action 6: Noise robustness and results

## Why

The clean-versus-noisy comparison asks a testable question beyond reproducing a
published benchmark: how much does performance fall under background noise,
and does noise augmentation reduce that fall?

## How

At evaluation, the same held-out clips are tested clean and with reproducible
additive white noise at a selected signal-to-noise ratio. `--noise-aug` adds
random-SNR noise to neural training batches and adds a second noisy feature
copy for the MFCC SVM. Each official fold is a distinct held-out test fold;
validation data is drawn only from the other four folds.

`--noise-type real` replaces white noise with a deterministic, reproducible
mix of the target clip and another ESC-50 recording. It tests more realistic
time-varying and spectral content than white noise, but it is still a synthetic
mix. Clip selection is reproducible with `--seed`.

## Use

Run comparable experiments with and without augmentation, ideally over all
five folds:

```powershell
.\.venv\Scripts\python.exe -m esc50 train --model cnn --noise-snr-db 10
.\.venv\Scripts\python.exe -m esc50 train --model cnn --noise-snr-db 10 --noise-aug
.\.venv\Scripts\python.exe -m esc50 report
```

To choose a different test difficulty, use the same `--noise-snr-db` in both
training commands. Lower dB means stronger noise. `report` reads
`outputs\metrics.csv` and writes `outputs\report.md`, grouping results by model,
augmentation, and SNR.

