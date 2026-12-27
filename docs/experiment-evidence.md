# Experiment Evidence and Operational Log

## Hardware

- NVIDIA GeForce RTX 4050 Laptop GPU
- 6 GB dedicated VRAM
- PyTorch CUDA 12.8
- AMD Radeon 740M iGPU exposed by Windows, but not used by the PyTorch/CUDA
  training pipeline

Only one NVIDIA CUDA device was visible to PyTorch. Neural runs therefore ran
serially on the RTX 4050; two neural training processes were not launched
simultaneously. The AMD iGPU could not provide a second PyTorch CUDA device.

## Completed measurements

All three core models completed five official ESC-50 folds. The reported noise
evaluation used additive white noise at 10 dB SNR. A 95% fold-bootstrap
interval was calculated over the five fold accuracies.

| Model | Noise augmentation | Clean | 95% CI | 10 dB white noise | Accuracy drop |
|---|:---:|---:|---:|---:|---:|
| MFCC + SVM | No | 47.6% | 44.4–52.2% | 21.4% | 26.2 points |
| Scratch log-mel CNN | Yes | 26.1% | 24.9–26.8% | 47.2% | -21.1 points |
| PANNs CNN14 | Yes | 87.6% | 85.6–89.3% | 86.4% | 1.1 points |

The PANNs values are from the corrected finite-loss run.

## PANNs NaN incident and correction

The first PANNs five-fold run produced `NaN` training and validation losses
after entering CUDA mixed precision. The torchlibrosa spectrogram frontend was
the failing numerical boundary: it used FP16 in the STFT/log-mel path. The
evidence was:

1. The PANNs loss was `NaN` on every displayed fold, while the head-stage
   training accuracy briefly appeared normal.
2. Validation accuracy collapsed to 2%, and held-out results were internally
   inconsistent with the later finite run.
3. A PANNs AMP regression test showed non-finite logits/loss before correction.

The fix disables autocast around PANNs `Cnn14` feature extraction and performs
that frontend in FP32. The backbone and classifier still use the surrounding
training system, and AMP is guarded by a finite regression test.

A corrected PANNs one-fold smoke test then produced:

- Finite training loss: `1.4318`
- Finite validation loss: `0.4712`
- Validation accuracy: `89.3%`
- Clean held-out accuracy: `84.75%`
- Noisy held-out accuracy: `84.25%`

The corrected five-fold run completed successfully.

## Scratch-CNN noisy-result investigation

The scratch CNN consistently measured clean accuracy around 26% and 10 dB
white-noisy accuracy around 42–54% under noise augmentation. A direct fold 1
evaluation confirmed that labels and predictions remained aligned; it was not
caused by shuffled labels or a mismatched dataset index.

The result is retained as measured, but it is not used as a clean/noisy success
claim. The 47.2% noisy mean is likely connected to the selected checkpoint,
class distribution, and training augmentation, not evidence that white noise
improves the underlying sound content. A no-augmentation CNN control and
multiple seeds should be run before interpreting the sign of this difference.

## Real-recording noise diagnostic

PANNs fold 1 was evaluated with both synthetic and real-recording backgrounds:

- White noise at 10 dB: `87.25%`
- Another real ESC-50 recording as background at 10 dB: `67.5%`

The real mix was a controlled ESC-50 clip mixture, not a real microphone
recording in a physical room. It is reported as a deterministic recording
mixture diagnostic. This result supports the conclusion that real spectral
background content is harder than the same-SNR white-noise condition.

## AST status

AST implementation and dependencies were added with the Hugging Face
`MIT/ast-finetuned-audioset-10-10-0.4593` checkpoint and batch size 1.

Training could not start because:

1. Hugging Face CDN/model download timed out.
2. Repeated DNS/CDN retries failed.
3. The Hugging Face cache contained only metadata/config blobs.
4. The model safetensors blob remained a zero-length incomplete file.
5. The Hugging Face web endpoint itself remained reachable over HTTPS.

This is recorded as an external model-weight download blocker, not as an AST
architecture or CUDA failure. The AST code remains available for a later run
once the weight CDN/cache completes.
