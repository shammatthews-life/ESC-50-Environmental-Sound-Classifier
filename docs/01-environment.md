# Action 1: Environment setup

## Why

An isolated environment prevents these dependencies from altering system
Python. Installing PyTorch from its CUDA wheel index lets compatible NVIDIA
drivers run the neural models on the GPU; the MFCC baseline remains usable on
CPU.

## How

`setup.ps1` creates `.venv` if needed, updates pip, installs CUDA 12.8
PyTorch/torchvision/torchaudio, installs the remaining packages, then prints
the PyTorch version and GPU detection result. `requirements.txt` pins NumPy
below 2 to avoid compatibility problems in audio dependencies.

## Use

```powershell
.\setup.ps1
.\.venv\Scripts\Activate.ps1
python -m esc50 --help
```

If execution of `setup.ps1` is blocked by local policy, run
`powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1`; this applies
only to that PowerShell process and does not change the persistent policy. If
activation is restricted, skip activation and call
`.\.venv\Scripts\python.exe` directly. For a CUDA installation check:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

If CUDA is unavailable, update the NVIDIA driver first. `setup.ps1` intentionally
fails instead of silently claiming GPU acceleration when dependency
installation fails.
