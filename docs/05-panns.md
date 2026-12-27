# Action 5: PANNs CNN14 transfer learning

## Why

CNN14 is pretrained for audio tagging on AudioSet, so its learned audio
features are a more relevant transfer-learning starting point than
ImageNet-pretrained image features.

## How

The project uses the public `panns-inference` CNN14 architecture and its
published AudioSet checkpoint. The first stage freezes the backbone and learns
a new 50-class head. The second stage unfreezes the audio backbone and fine
tunes at a lower learning rate. PANNs input is resampled to its required
32 kHz, and CUDA mixed precision is used when available.

On the first PANNs run, the AudioSet label index and official pretrained weights
(approximately 300 MB) are downloaded; model weights are stored under
`data\checkpoints\`. If a 6 GB GPU reports out-of-memory, retry with batch size 1:

```powershell
.\.venv\Scripts\python.exe -m esc50 train --model panns --epochs 25 --batch-size 2 --noise-aug
.\.venv\Scripts\python.exe -m esc50 train --model panns --fold 1 --epochs 3 --batch-size 1
```

The default batch size is 4; start at 2 on a 6 GB GPU. Full five-fold
fine-tuning takes significantly longer than the other approaches. PANNs
checkpoints for each fold include the noise augmentation and test-SNR condition
in their filename under `outputs\`.

## Optional AST comparison

AST uses the Hugging Face
`MIT/ast-finetuned-audioset-10-10-0.4593` checkpoint and 16 kHz input. Its
feature extractor and pretrained weights are downloaded on first use. Start with
one fold and batch size 1:

```powershell
.\.venv\Scripts\python.exe -m esc50 train --model ast --fold 1 --epochs 3 --batch-size 1
```

AST should not run concurrently with PANNs fine-tuning on the 6 GB GPU. Once
the one-fold memory and throughput check passes, run all folds with 25 epochs
or a lower epoch count selected from validation curves.

