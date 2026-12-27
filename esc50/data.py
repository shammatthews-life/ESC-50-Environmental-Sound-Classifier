from __future__ import annotations

import csv
import random
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset


DATASET_URL = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"
PANN_SAMPLE_RATE = 32_000
CNN_SAMPLE_RATE = 22_050
CLIP_SECONDS = 5


def ensure_dataset(data_dir: Path) -> Path:
    dataset_root = data_dir / "ESC-50-master"
    metadata = dataset_root / "meta" / "esc50.csv"
    if metadata.is_file():
        return dataset_root

    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading ESC-50 to {data_dir.resolve()} ...")
    request = urllib.request.Request(
        DATASET_URL, headers={"User-Agent": "esc50-audio-classifier/1.0"}
    )
    temporary_archive: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="esc50-", suffix=".zip", dir=data_dir, delete=False
        ) as temporary_file:
            temporary_archive = Path(temporary_file.name)
            with urllib.request.urlopen(request, timeout=60) as response:
                shutil.copyfileobj(response, temporary_file)

        data_dir_resolved = data_dir.resolve()
        with zipfile.ZipFile(temporary_archive) as archive:
            for member in archive.infolist():
                destination = (data_dir_resolved / member.filename).resolve()
                if not destination.is_relative_to(data_dir_resolved):
                    raise ValueError(f"Unsafe path in dataset archive: {member.filename}")
            archive.extractall(data_dir_resolved)
    finally:
        if temporary_archive is not None:
            temporary_archive.unlink(missing_ok=True)

    if not metadata.is_file():
        raise FileNotFoundError(
            f"Downloaded archive did not contain expected metadata: {metadata}"
        )
    return dataset_root


def read_metadata(dataset_root: Path) -> tuple[list[dict[str, str]], list[str]]:
    metadata_path = dataset_root / "meta" / "esc50.csv"
    with metadata_path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"No records found in {metadata_path}")

    classes = sorted({row["category"] for row in rows})
    for row in rows:
        audio_path = dataset_root / "audio" / row["filename"]
        if not audio_path.is_file():
            raise FileNotFoundError(f"Missing ESC-50 audio file: {audio_path}")
    return rows, classes


def read_wave(path: Path, sample_rate: int) -> np.ndarray:
    waveform, source_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = waveform.mean(axis=1)
    if source_rate != sample_rate:
        mono = librosa.resample(
            mono, orig_sr=source_rate, target_sr=sample_rate, res_type="soxr_hq"
        )

    expected_samples = sample_rate * CLIP_SECONDS
    if mono.size < expected_samples:
        mono = np.pad(mono, (0, expected_samples - mono.size))
    else:
        mono = mono[:expected_samples]
    return np.asarray(mono, dtype=np.float32)


def add_white_noise(
    waveform: np.ndarray, snr_db: float, rng: np.random.Generator
) -> np.ndarray:
    signal_rms = float(np.sqrt(np.mean(np.square(waveform), dtype=np.float64)))
    if signal_rms < 1e-8:
        return waveform.copy()
    noise = rng.normal(0.0, 1.0, size=waveform.shape).astype(np.float32)
    noise_rms = float(np.sqrt(np.mean(np.square(noise), dtype=np.float64)))
    target_noise_rms = signal_rms / (10.0 ** (snr_db / 20.0))
    return waveform + noise * (target_noise_rms / max(noise_rms, 1e-8))


def mix_at_snr(
    waveform: np.ndarray,
    background: np.ndarray,
    snr_db: float,
) -> np.ndarray:
    signal_rms = float(np.sqrt(np.mean(np.square(waveform), dtype=np.float64)))
    noise_rms = float(np.sqrt(np.mean(np.square(background), dtype=np.float64)))
    if signal_rms < 1e-8 or noise_rms < 1e-8:
        return waveform.copy()
    target_noise_rms = signal_rms / (10.0 ** (snr_db / 20.0))
    noisy = waveform + background * (target_noise_rms / noise_rms)
    peak = float(np.max(np.abs(noisy)))
    if peak > 0.995:
        noisy = noisy * (0.995 / peak)
    return np.asarray(noisy, dtype=np.float32)


class ESC50AudioDataset(Dataset):
    def __init__(
        self,
        dataset_root: Path,
        rows: list[dict[str, str]],
        classes: list[str],
        sample_rate: int,
        noise_snr_db: float | None = None,
        seed: int = 0,
        noise_type: str = "white",
        noise_dataset_root: Path | None = None,
        all_rows: list[dict[str, str]] | None = None,
    ) -> None:
        self.dataset_root = dataset_root
        self.rows = rows
        self.class_to_index = {name: index for index, name in enumerate(classes)}
        self.sample_rate = sample_rate
        self.noise_snr_db = noise_snr_db
        self.seed = seed
        self.noise_type = noise_type
        self.noise_dataset_root = noise_dataset_root or dataset_root
        self.all_rows = all_rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        path = self.dataset_root / "audio" / row["filename"]
        waveform = read_wave(path, self.sample_rate)
        if self.noise_snr_db is not None:
            rng = np.random.default_rng(self.seed + index)
            if self.noise_type == "real":
                if not self.all_rows:
                    raise ValueError("Real-noise evaluation requires all_rows.")
                candidates = [
                    candidate
                    for candidate in self.all_rows
                    if candidate["filename"] != row["filename"]
                ]
                noise_index = rng.integers(0, len(candidates))
                noise_row = candidates[int(noise_index)]
                noise_path = self.noise_dataset_root / "audio" / noise_row["filename"]
                noise = read_wave(noise_path, self.sample_rate)
                waveform = mix_at_snr(waveform, noise, self.noise_snr_db)
            else:
                waveform = add_white_noise(waveform, self.noise_snr_db, rng)
        return torch.from_numpy(waveform), self.class_to_index[row["category"]]


def split_rows(
    rows: list[dict[str, str]], test_fold: int, seed: int
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    test_rows = [row for row in rows if int(row["fold"]) == test_fold]
    remaining = [row for row in rows if int(row["fold"]) != test_fold]
    rng = random.Random(seed + test_fold)
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in remaining:
        grouped.setdefault(row["category"], []).append(row)

    train_rows: list[dict[str, str]] = []
    validation_rows: list[dict[str, str]] = []
    for class_rows in grouped.values():
        rng.shuffle(class_rows)
        validation_count = max(1, round(len(class_rows) * 0.1))
        validation_rows.extend(class_rows[:validation_count])
        train_rows.extend(class_rows[validation_count:])

    return train_rows, validation_rows, test_rows
