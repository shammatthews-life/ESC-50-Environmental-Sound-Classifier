# Action Log

This log records each project action, why it was chosen, how it is implemented,
and how to use it. The focused guides contain extra details.

## 1. Create a reproducible Python environment

- **Why:** Keep project dependencies isolated and install a GPU-capable PyTorch
  build rather than relying on whatever is globally installed.
- **How:** `setup.ps1` creates `.venv`, installs PyTorch from the CUDA 12.8
  wheel index, installs `requirements.txt`, and prints CUDA/GPU detection.
- **Use:** Run `.\setup.ps1`; activate with
  `.\.venv\Scripts\Activate.ps1`, or call
  `.\.venv\Scripts\python.exe` directly.
- **Guide:** [Environment setup](01-environment.md)

## 2. Acquire and validate ESC-50

- **Why:** The comparison needs the same public 2,000-clip, 50-class data and
  must respect its official five-fold split.
- **How:** `esc50 download` fetches the upstream archive, checks extraction
  paths, reads metadata, and verifies each referenced clip.
- **Use:** `.\.venv\Scripts\python.exe -m esc50 download`
- **Guide:** [Dataset handling](02-dataset.md)

## 3. Build the MFCC + SVM baseline

- **Why:** Establish a fast, interpretable CPU reference before spending GPU
  time on neural networks.
- **How:** Extracts mean and standard deviation of 40 MFCCs and their deltas;
  scales features and fits an RBF SVM on each four-fold training split.
- **Use:** `.\.venv\Scripts\python.exe -m esc50 train --model mfcc`
- **Guide:** [MFCC baseline](03-mfcc-baseline.md)

## 4. Train a log-mel CNN from scratch

- **Why:** Compare a small learned representation against handcrafted
  features, while keeping capacity suitable for a small dataset.
- **How:** Computes normalized 128-bin log-mel spectrograms and trains four
  convolutional blocks with AdamW, early stopping, optional AMP, and the
  selected GPU.
- **Use:** `.\.venv\Scripts\python.exe -m esc50 train --model cnn --epochs 25`
- **Guide:** [Scratch CNN](04-scratch-cnn.md)

## 5. Fine-tune pretrained PANNs CNN14

- **Why:** Reuse AudioSet audio representations rather than ImageNet visual
  features, matching the strongest recommended approach.
- **How:** Loads the published 32 kHz CNN14 checkpoint, trains a new 50-class
  head, then fine-tunes the audio backbone with a smaller learning rate.
- **Use:** `.\.venv\Scripts\python.exe -m esc50 train --model panns --batch-size 2`
- **Guide:** [PANNs transfer learning](05-panns.md)

## 6. Measure robustness to background noise

- **Why:** Test a concrete extension question: how much does accuracy change
  under noise, and does noisy training help?
- **How:** Reports clean and fixed-SNR additive-white-noise test accuracy for
  every held-out fold. `--noise-aug` adds random-SNR noise to neural training
  batches and extra noisy MFCC training samples.
- **Use:** Compare runs with/without `--noise-aug`; adjust
  `--noise-snr-db 10`; then run `python -m esc50 report`.
- **Guide:** [Noise experiment and reporting](06-noise-and-results.md)

## 7. Add AST as an optional transformer comparison

- **Why:** AST is a direct strong-transformer comparison for ESC-50.
- **How:** Loads an AudioSet-pretrained Hugging Face AST, uses its 16 kHz
  feature extractor, trains the classifier head first, then fine-tunes the
  backbone with a low learning rate.
- **Use:** `python -m esc50 train --model ast --fold 1 --epochs 3 --batch-size 1`
- **Guide:** [PANNs and AST](05-panns.md)

## 7. Save fold checkpoints and provide inference

- **Why:** Make results reusable and let the trained model name a new clip.
- **How:** Saves one best-validation checkpoint per model/fold and exposes a
  `predict` command with the model's matching preprocessing.
- **Use:** `.\.venv\Scripts\python.exe -m esc50 predict --model cnn --fold 1 --audio "C:\audio\clip.wav"`
- **Guide:** [Inference](07-inference.md)

