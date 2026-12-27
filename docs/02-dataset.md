# Action 2: Dataset download and validation

## Why

The project needs the canonical ESC-50 metadata and clips. Keeping the dataset
under one ignored `data\` directory avoids committing audio and allows the
scripts to use the metadata's predefined folds.

## How

`python -m esc50 download` retrieves the upstream ESC-50 ZIP over HTTPS,
validates extracted paths, extracts it to `data\ESC-50-master`, and verifies
the metadata and every referenced audio file. Training calls the same
validation automatically, so a separate download step is optional.

## Use

```powershell
.\.venv\Scripts\python.exe -m esc50 download
```

To store the dataset elsewhere:

```powershell
.\.venv\Scripts\python.exe -m esc50 download --data-dir "D:\datasets\esc50"
```

Then pass the same `--data-dir` to each `train` command. The first download
requires an internet connection.
