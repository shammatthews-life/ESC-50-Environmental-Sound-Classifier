# ESC-50 Environmental Sound Classifier

Train and compare three approaches to naming one of the 50 environmental sounds
in a five-second ESC-50 recording:

1. **MFCC + SVM** — lightweight, CPU-friendly reference.
2. **Log-mel CNN** — a compact convolutional model trained from scratch.
3. **PANNs CNN14** — an AudioSet-pretrained audio model, first with a new
   classifier head and then fine-tuned end-to-end.
4. **AST** — an optional Hugging Face Audio Spectrogram Transformer pretrained
   on AudioSet, fine-tuned with a classifier-head-first stage.

Each training run uses the official five ESC-50 folds: four folds for training
and internal validation, and the remaining fold for held-out testing. It records
both clean accuracy and accuracy after adding white noise at the chosen SNR.
No experiment results are pre-filled; run the experiments on your machine to
generate them.

## Current measured benchmark

The following are measured five-fold ESC-50 results from this machine. The
confidence interval is a bootstrap over official-fold accuracies.

| Model | Noise augmentation | Clean accuracy | 10 dB white noise | 95% fold CI |
|---|:---:|---:|---:|---:|
| MFCC + SVM | No | 47.6% | 21.4% | 44.4–52.2% |
| Scratch log-mel CNN | Yes | 26.1% | 47.2% | 24.9–26.8% |
| PANNs CNN14 | Yes | 87.6% | 86.4% | 85.6–89.3% |

PANNs fold 1 also measured 87.25% with white noise and 67.5% when mixed with
another real ESC-50 recording at 10 dB. This is a recording-mixture diagnostic,
not a claim of microphone-recording realism.

AST implementation is included, but its pretrained weight download remained
blocked by Hugging Face CDN/DNS retries. The exact evidence is in
[experiment-evidence.md](docs/experiment-evidence.md).

## Browser ONNX demo

PANNs fold 1 was exported with the spectrogram frontend included:

- ONNX size: 308.44 MiB
- Fold 1 PyTorch accuracy: 86.25%
- Fold 1 ONNX accuracy: 86.25%
- Prediction agreement: 100.00%
- Maximum absolute logit difference: `0.000052`

The static browser demo is in [web/](web/). It requests the top three ESC-50
classes through ONNX Runtime Web and prefers WebGPU with a WASM fallback.

R2 and Cloudflare Pages deployment are prepared but not completed because no
Cloudflare account credentials or Wrangler login are available in this
environment. Uploading the model to R2 and setting `MODEL_URL` are the remaining
authenticated steps. Details and exact verification commands are in
[panns-onnx-cloudflare.md](docs/panns-onnx-cloudflare.md).

## Requirements and GPU

- Windows 10/11, Python 3.10–3.12, PowerShell, and an NVIDIA GPU with a current
  driver for CUDA acceleration. CPU-only runs are supported.
- The setup script installs CUDA 12.8 PyTorch wheels. The installed driver must
  support CUDA 12.8; if it does not, update the NVIDIA driver or edit the
  PyTorch wheel index in `setup.ps1` to a CUDA version supported by that driver.
- PANNs CNN14 weights are downloaded on the first PANNs run (about 300 MB).
- ESC-50 is downloaded to `data\` on first use.

## Setup (PowerShell)

From this directory:

```powershell
.\setup.ps1
```

If the current PowerShell execution policy blocks scripts, run it once in a
process-scoped bypass (this does not change the machine or user policy):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

The script creates `.venv`, installs CUDA-enabled PyTorch and project
dependencies, and prints whether PyTorch can see the GPU. Activate the
environment for interactive use:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use the venv interpreter directly in every
command instead:

```powershell
.\.venv\Scripts\python.exe -m esc50 --help
```

## Download and verify data

```powershell
.\.venv\Scripts\python.exe -m esc50 download
```

This fetches the ESC-50 archive from its public project repository and checks
that its metadata and referenced audio clips are present.

## GPU, parallelism, and safety

The machine exposes one NVIDIA GPU (RTX 4050, 6 GB) and an AMD Radeon iGPU.
PyTorch CUDA uses the NVIDIA GPU only; the AMD GPU is not part of this PyTorch
training. Do not launch two neural training processes at once on the 6 GB GPU:
PANNs and AST are memory intensive. Run one NVIDIA model at a time, while CPU
MFCC extraction may run concurrently.

## Train models

Train all five folds (recommended for the final comparison):

```powershell
.\.venv\Scripts\python.exe -m esc50 train --model mfcc
.\.venv\Scripts\python.exe -m esc50 train --model cnn --epochs 25 --noise-aug
.\.venv\Scripts\python.exe -m esc50 train --model panns --epochs 25 --noise-aug --batch-size 2
.\.venv\Scripts\python.exe -m esc50 train --model ast --epochs 20 --noise-aug --batch-size 1
```

The MFCC model uses CPU scikit-learn. The CNN and PANNs models select CUDA
automatically when it is available; mixed precision is enabled on CUDA.
`--noise-aug` adds random-SNR white noise to training audio. Use `--device cpu`
to force CPU, or `--device cuda` to require and verify CUDA.

Use `--noise-type white` or `--noise-type real` to select synthetic or
real-recording ESC-50 background evaluation. Real background clips are randomly
selected deterministically from different ESC-50 recordings and mixed at the
requested SNR. This is a controlled robustness test, not a claim about
microphone-noise realism.

For a quick one-fold check, add `--fold 1` (or 2–5). For faster preliminary
neural experiments, lower `--epochs`; for PANNs on a 6 GB GPU, start at
`--batch-size 2`. The full five-fold PANNs run is substantially slower than the
MFCC baseline.

Default evaluation adds noise at 10 dB SNR. Change it with, for example,
`--noise-snr-db 5` for a harder noise condition. `--noise-aug` enables noisy
training. Metrics and checkpoints retain both the SNR and augmentation
condition, so runs with and without augmentation can share an output directory.
Metrics go to `outputs\metrics.csv`; fold checkpoints go to `outputs\`.

## Verify the helpers

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

## Summarize and predict

```powershell
.\.venv\Scripts\python.exe -m esc50 report
.\.venv\Scripts\python.exe -m esc50 predict --model cnn --fold 1 --audio "C:\audio\clip.wav"
```

`predict` needs a checkpoint created by the matching training command. Use the
same model, fold, augmentation option, and test SNR used for training. Input
audio is converted to mono, resampled, and trimmed/padded to five seconds. The
reported neural score is the predicted softmax probability; the SVM reports its
decision score.

## Reproducibility and interpretation

- The official held-out fold is never used for training or validation-based
  checkpoint selection.
- Data split and noisy-test seeds default to 42; set `--seed` to change them.
- White noise is a controlled robustness probe, not a substitute for real
  background recordings. State the SNR when comparing results.
- ESC-50 is small; use the mean across all five held-out folds rather than a
  single fold as the headline result.

## Live browser demo

Start the local web demo:

```powershell
.\run_demo.ps1
```

Then open `http://127.0.0.1:8000/`. You can upload a WAV, MP3, FLAC, OGG,
M4A, or AAC file and select PANNs, CNN, or MFCC.

For public deployment, use the included Dockerfile and `render.yaml`.
GitHub Pages cannot run this server. See [the complete beginner guide](docs/complete-project-guide.md)
for architecture, data, categories, training, results, limitations, and cloud
deployment choices.

Temporary public link created during verification:
**https://event-limousines-graphs-knowledge.trycloudflare.com**

This is an account-less Cloudflare quick Tunnel. It can stop when this computer,
the tunnel process, or internet connection closes. It is suitable for a demo;
it is not a permanent or uptime-guaranteed deployment.

See [the action-by-action notes](docs/action-log.md) and each linked guide for
the rationale, implementation, and exact usage of the project actions.

## References

- [ESC-50 dataset and metadata](https://github.com/karolpiczak/ESC-50)
- Kong et al., [PANNs: Large-Scale Pretrained Audio Neural Networks for Audio
  Pattern Recognition](https://arxiv.org/abs/1912.10211)
- [PANNs inference implementation and pretrained checkpoint source](https://github.com/qiuqiangkong/panns_inference)
