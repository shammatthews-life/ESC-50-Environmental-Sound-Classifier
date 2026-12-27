# ESC-50 Environmental Sound Classifier: Complete Guide

## 1. What this project does

The project listens to a five-second sound and chooses one of 50 types of
environmental sound. It is not a human ear and cannot understand meaning. It
looks for patterns in numbers calculated from the recording.

An example:

1. A microphone or uploaded file supplies sound.
2. The computer converts the sound into numbers.
3. A trained model compares those numbers with patterns learned from examples.
4. The model prints a category and a probability.

This is a **classification** project. It names the whole clip. It does not
separate a doorbell from traffic in a mixture or locate a sound in a room.

## 2. The dataset

ESC-50 means "Environmental Sound Classification, 50 classes."

- 2,000 short recordings
- 50 categories
- 40 recordings per category
- Five-second clip length
- Five official data folds
- 400 recordings in each official fold

The audio was collected from the public ESC-50 dataset repository. The project
stores it locally under:

```text
data/ESC-50-master/
  audio/
  meta/esc50.csv
```

The metadata table records the file name, category, and fold. The project
does not redistribute the audio through GitHub; `data/` is ignored by Git.

## 3. The 50 categories

### Animals

dog, rooster, pig, cow, frog, cat, hen, insects, sheep, crow

### Natural and water sounds

rain, sea waves, crackling fire, crickets, chirping birds, water drops,
wind, pouring water, toilet flush, thunderstorm

### Human sounds

crying baby, sneezing, clapping, breathing, coughing, footsteps,
laughing, brushing teeth, snoring, drinking or sipping

### Interior and domestic sounds

door wood knock, mouse click, keyboard typing, door wood creaks,
can opening, washing machine, vacuum cleaner, clock alarm, clock tick,
glass breaking

### Exterior and machine sounds

helicopter, chainsaw, siren, car horn, engine, train, church bells,
airplane, fireworks, hand saw

## 4. Why the five-fold split matters

The ESC-50 metadata provides five balanced folds. For fold 1:

- Fold 1 has 400 held-out test clips.
- Folds 2–5 provide the training pool.
- A small validation part is taken from that pool.
- Fold 1 is never used for checkpoint selection.

The process repeats with folds 2, 3, 4, and 5 as the held-out test set.
This is stronger than selecting one random train/test split, because every
recording is tested exactly once across the five reported folds.

## 5. Data collection and preparation

The project uses `ensure_dataset()` to:

1. Download the public ESC-50 ZIP from GitHub.
2. Extract it into `data/`.
3. Verify ZIP paths to prevent unsafe extraction.
4. Read `meta/esc50.csv`.
5. Confirm that each listed WAV file exists.

For a clip, `read_wave()`:

1. Reads it with `soundfile`.
2. Converts stereo to mono.
3. Resamples it to the model's sample rate.
4. Pads clips shorter than five seconds.
5. Trims clips longer than five seconds.

This makes one clip a fixed-length array before a model sees it.

## 6. The three models

### A. MFCC + SVM

MFCC means Mel-Frequency Cepstral Coefficient. It compresses the short-time
frequency content of audio into 40 feature streams. The project also adds
MFCC deltas and mean/standard-deviation summaries.

The SVM learns a boundary between the 50 categories. It is the quickest,
most understandable baseline.

Strength:
- Fast and easy to explain

Weakness:
- Time detail is mostly summarized away
- It has no large learned audio background

### B. Scratch log-mel CNN

The custom CNN:

1. Converts audio to a 128-bin log-mel spectrogram.
2. Normalizes each spectrogram.
3. Sends it through four convolution blocks.
4. Pools the result to a compact representation.
5. Predicts one of 50 classes.

It learns directly from ESC-50 but does not inherit knowledge from millions
of other audio clips. It is therefore at risk of overfitting.

### C. PANNs CNN14

PANNs means Large-Scale Pretrained Audio Neural Networks. CNN14 was trained on
AudioSet, a very large collection of audio. The project:

1. Downloads the published Cnn14 checkpoint.
2. Loads its 527 AudioSet output representation.
3. Freezes the backbone.
4. Trains a 50-class ESC-50 head.
5. Unfreezes the backbone.
6. Fine-tunes it with a small learning rate.

PANNs is the strongest measured model.

## 7. How training works

Every neural run repeats these steps:

1. Set a random seed.
2. Read the current fold metadata.
3. Create training, validation, and test datasets.
4. Move batches to the GPU.
5. Compute logits.
6. Compute cross-entropy loss.
7. Back-propagate gradients.
8. Update weights.
9. Measure validation accuracy.
10. Save the best validation checkpoint.
11. Test the saved checkpoint on the untouched held-out fold.

The PANNs run first trains only the new head. This keeps the pretrained audio
features stable. It then fine-tunes the whole network with a small learning
rate.

## 8. What was measured

Measured five-fold results:

| Model | Clean | 10 dB white noise | 95% fold interval |
|---|---:|---:|---:|
| MFCC + SVM | 47.6% | 21.4% | 44.4–52.2% |
| Scratch CNN | 26.1% | 47.2% | 24.9–26.8% |
| PANNs CNN14 | 87.6% | 86.4% | 85.6–89.3% |

PANNs was the best measured model. It lost only about 1.1 percentage points
under additive 10 dB white noise.

The PANNs result is not the same as ESP-50's published training because this
project includes the exact local implementation, checkpoints, augmentation,
GPU environment, and observed validations. Published results are references,
not guaranteed project results.

## 9. Why the scratch CNN result needs caution

The scratch CNN's noisy mean was higher than its clean mean. This was not a
claim that noise improved the sound. A direct fold test confirmed label and
prediction alignment, so the result was not caused by shuffled labels.

Still, it can be misleading because:

- The model has relatively little training data.
- Noise augmentation changes the model's training distribution.
- The checkpoint selection and validation distribution may favor noise.
- One 400-clip held-out fold is a small sample.

Before interpreting this result as a benefit, run a CNN without noise
augmentation and compare multiple seeds. That is future work, not a published
conclusion.

## 10. Noise experiments

The project uses two noise modes.

### White noise

White noise adds equal random energy across frequencies. It is controlled and
reproducible. Lower SNR means more noise relative to the signal.

### Real-recording mixture

Real mode mixes the target clip with a randomly selected second ESC-50
recording at 10 dB SNR. It contains real sound spectra, but it is still a
digital mix. It is not proof of performance in a real room or with a phone
microphone.

PANNs fold 1 measured:

- 87.25% with white noise
- 67.5% with another ESC-50 recording mixture

This evidence suggests the spectrally structured mixture is harder.

## 11. The PANNs NaN error

The first PANNs run reached NaN losses. That means one or more tensors became
“not a number” during mixed precision.

Evidence:

- PANNs training/validation losses became NaN.
- Validation accuracy collapsed.
- A direct PANNs AMP test reproduced the numerical problem.

Cause found:
- The PANNs torchlibrosa frontend used FP16 in the STFT/log-mel path.

Fix:
- The spectrogram frontend now runs in FP32.
- CUDA mixed precision remains around other operations.
- A finite-loss regression test checks the result.

The corrected PANNs run was finite and reached 87.6% clean mean accuracy.

## 12. How a live demo works

The browser app is a FastAPI service:

1. A user uploads an audio file.
2. FastAPI writes it to a temporary file.
3. The app reads and resamples it.
4. It loads a chosen checkpoint once.
5. The model predicts all 50 classes.
6. The top class and probabilities are returned as JSON.
7. JavaScript shows the result in the browser.

The page is available at `http://127.0.0.1:8000/`.

Start it with:

```powershell
.\run_demo.ps1
```

Or:

```powershell
.\.venv\Scripts\python.exe app.py
```

### Temporary public sharing

A public temporary link was verified with Cloudflare Tunnel:

**https://event-limousines-graphs-knowledge.trycloudflare.com**

The tunnel exposes the local FastAPI server over HTTPS. It was checked through:

- `/health`: HTTP 200
- `/`: HTTP 200
- `/predict` with an uploaded ESC-50 WAV and MFCC model

This link depends on the local computer remaining on, the app server remaining
running, and the tunnel process remaining running. It has no uptime guarantee.
Stop it by stopping the `cloudflared` process. Do not expose private files or
credentials through a quick tunnel.

## 13. Make it live on the internet

GitHub Pages is not suitable for this app because it only serves static files
and cannot run the audio upload/PyTorch backend.

Recommended options:

### Render

Render can build the included Dockerfile. It is a normal web service and does
not require GitHub Codespaces. The free tier may sleep, and cold starts are slow.
The fine-tuned PANNs checkpoint must be reachable to the container.

### Railway

Railway can build the Dockerfile and provide a public URL. It is usually
easier than infrastructure-heavy cloud platforms, but it may require usage
credits.

### Azure App Service or AWS

Both can host the container, but they require more account, networking, and
cost configuration. They are better for a serious production deployment.

### Cloudflare Tunnel

Cloudflare Tunnel can expose the local server temporarily without opening
router ports. This is useful for interviews and demos. It does not make the
app permanently available after the computer/server closes.

Before public deployment, host the fine-tuned model files outside Git or use
Git LFS. Git ignores the 327 MB PANNs fold files. Do not commit raw audio or
the virtual environment.

## 14. Safety and limitations

- Uploaded audio is stored only temporarily during prediction.
- The app returns class probabilities, not medical or emergency decisions.
- The model can make confident wrong predictions.
- It was trained on ESC-50, not every real-world sound.
- It can be biased toward the recording conditions in ESC-50.
- The live demo is a portfolio showcase, not a safety alarm.

## 15. Project file map

```text
app.py                 Browser and API server
esc50/data.py          Download, split, noise, and dataset loading
esc50/models.py        CNN and PANNs model definitions
esc50/training.py      Training and metric functions
esc50/cli.py           Command-line interface
tests/                 Regression and data tests
docs/                  Beginner and evidence explanations
outputs/               Fold checkpoints and metrics
data/                  ESC-50 dataset and PANNs downloads
Dockerfile             Container build
render.yaml            Render service settings
run_demo.ps1           Local Windows demo start
```