from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Iterable

import joblib
import librosa
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from esc50.data import (
    CNN_SAMPLE_RATE,
    PANN_SAMPLE_RATE,
    ESC50AudioDataset,
    add_white_noise,
    read_wave,
    split_rows,
)
from esc50.models import AstClassifier, PannsClassifier, create_model


def choose_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but PyTorch cannot access an NVIDIA GPU. "
                "Run setup.ps1 and check the CUDA-enabled PyTorch install."
            )
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


def make_loader(
    dataset: ESC50AudioDataset,
    batch_size: int,
    shuffle: bool,
    workers: int,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )


def extract_mfcc(
    dataset_root: Path,
    rows: list[dict[str, str]],
    class_to_index: dict[str, int],
    noise_snr_db: float | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    vectors: list[np.ndarray] = []
    labels: list[int] = []
    rng = np.random.default_rng(seed)
    for row in tqdm(rows, desc="MFCC features", leave=False):
        waveform = read_wave(dataset_root / "audio" / row["filename"], CNN_SAMPLE_RATE)
        if noise_snr_db is not None:
            waveform = add_white_noise(waveform, noise_snr_db, rng)
        vectors.append(mfcc_vector(waveform))
        labels.append(class_to_index[row["category"]])
    return np.stack(vectors), np.asarray(labels, dtype=np.int64)


def mfcc_vector(waveform: np.ndarray) -> np.ndarray:
    mfcc = librosa.feature.mfcc(
        y=waveform,
        sr=CNN_SAMPLE_RATE,
        n_mfcc=40,
        n_fft=2048,
        hop_length=512,
    )
    delta = librosa.feature.delta(mfcc)
    return np.concatenate(
        [mfcc.mean(axis=1), mfcc.std(axis=1), delta.mean(axis=1), delta.std(axis=1)]
    ).astype(np.float32)


def train_mfcc(
    dataset_root: Path,
    rows: list[dict[str, str]],
    classes: list[str],
    fold: int,
    output_dir: Path,
    seed: int,
    noise_snr_db: float,
    noise_aug: bool,
) -> dict[str, float | int | str | bool]:
    train_rows, validation_rows, test_rows = split_rows(rows, fold, seed)
    train_rows = train_rows + validation_rows
    class_to_index = {name: index for index, name in enumerate(classes)}
    train_x, train_y = extract_mfcc(
        dataset_root,
        train_rows,
        class_to_index,
        seed=seed + fold,
    )
    if noise_aug:
        noisy_x, noisy_y = extract_mfcc(
            dataset_root,
            train_rows,
            class_to_index,
            noise_snr_db,
            seed + fold + 1000,
        )
        train_x = np.concatenate([train_x, noisy_x])
        train_y = np.concatenate([train_y, noisy_y])

    test_x, test_y = extract_mfcc(dataset_root, test_rows, class_to_index)
    noisy_test_x, _ = extract_mfcc(
        dataset_root, test_rows, class_to_index, noise_snr_db, seed + fold
    )
    classifier = make_pipeline(
        StandardScaler(), SVC(C=10.0, kernel="rbf", class_weight="balanced")
    )
    classifier.fit(train_x, train_y)
    clean_accuracy = accuracy_score(test_y, classifier.predict(test_x))
    noisy_accuracy = accuracy_score(test_y, classifier.predict(noisy_test_x))

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_tag = "aug" if noise_aug else "clean"
    joblib.dump(
        {"model": classifier, "classes": classes},
        output_dir / f"mfcc_{checkpoint_tag}_snr{noise_snr_db:g}_fold_{fold}.joblib",
    )
    print(
        classification_report(
            test_y,
            classifier.predict(test_x),
            labels=np.arange(len(classes)),
            target_names=classes,
            zero_division=0,
        )
    )
    return {
        "model": "mfcc",
        "fold": fold,
        "clean_accuracy": clean_accuracy,
        "noisy_accuracy": noisy_accuracy,
        "noise_snr_db": noise_snr_db,
        "noise_aug": noise_aug,
    }


def augment_waveforms(
    waveforms: torch.Tensor, snr_low: float, snr_high: float
) -> torch.Tensor:
    signal_rms = waveforms.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-8)
    noise = torch.randn_like(waveforms)
    noise_rms = noise.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-8)
    snr_db = torch.empty(
        (waveforms.shape[0], 1), device=waveforms.device
    ).uniform_(snr_low, snr_high)
    scale = signal_rms / (10.0 ** (snr_db / 20.0) * noise_rms)
    return waveforms + noise * scale


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    criterion: nn.Module,
    device: torch.device,
    amp_enabled: bool,
    scaler: torch.amp.GradScaler,
    noise_aug: bool = False,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    if isinstance(model, (PannsClassifier, AstClassifier)):
        model.backbone.train(training and any(
            parameter.requires_grad for parameter in model.backbone.parameters()
        ))
        if isinstance(model, PannsClassifier):
            model.classifier.train(training)

    total_loss = 0.0
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []

    for waveforms, labels in loader:
        waveforms = waveforms.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training and noise_aug:
            waveforms = augment_waveforms(waveforms, 5.0, 20.0)

        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp_enabled
            ):
                logits = model(waveforms)
                loss = criterion(logits, labels)
            if optimizer is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        total_loss += float(loss.detach()) * labels.size(0)
        predictions.append(logits.detach().argmax(dim=1).cpu().numpy())
        targets.append(labels.detach().cpu().numpy())

    all_predictions = np.concatenate(predictions)
    all_targets = np.concatenate(targets)
    return (
        total_loss / len(loader.dataset),
        float(accuracy_score(all_targets, all_predictions)),
    )


def train_neural_fold(
    model_name: str,
    dataset_root: Path,
    rows: list[dict[str, str]],
    classes: list[str],
    fold: int,
    output_dir: Path,
    panns_checkpoint: Path,
    seed: int,
    epochs: int,
    batch_size: int,
    workers: int,
    device: torch.device,
    noise_snr_db: float,
    noise_aug: bool,
    noise_type: str = "white",
) -> dict[str, float | int | str | bool]:
    train_rows, validation_rows, test_rows = split_rows(rows, fold, seed)
    if model_name == "panns":
        sample_rate = PANN_SAMPLE_RATE
    elif model_name == "ast":
        sample_rate = 16_000
    else:
        sample_rate = CNN_SAMPLE_RATE
    train_loader = make_loader(
        ESC50AudioDataset(dataset_root, train_rows, classes, sample_rate),
        batch_size,
        True,
        workers,
    )
    validation_loader = make_loader(
        ESC50AudioDataset(dataset_root, validation_rows, classes, sample_rate),
        batch_size,
        False,
        workers,
    )
    test_loader = make_loader(
        ESC50AudioDataset(dataset_root, test_rows, classes, sample_rate),
        batch_size,
        False,
        workers,
    )
    noisy_test_loader = make_loader(
        ESC50AudioDataset(
            dataset_root,
            test_rows,
            classes,
            sample_rate,
            noise_snr_db=noise_snr_db,
            seed=seed + fold,
            noise_type=noise_type,
            all_rows=rows,
        ),
        batch_size,
        False,
        workers,
    )

    model = create_model(model_name, len(classes), device, panns_checkpoint)
    criterion = nn.CrossEntropyLoss()
    amp_enabled = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_tag = "aug" if noise_aug else "clean"
    checkpoint_path = (
        output_dir
        / f"{model_name}_{checkpoint_tag}_{noise_type}_snr{noise_snr_db:g}_fold_{fold}.pt"
    )
    best_validation_accuracy = -1.0
    patience = 6
    stale_epochs = 0

    if isinstance(model, (PannsClassifier, AstClassifier)):
        model.set_backbone_finetuning(False)
        if isinstance(model, PannsClassifier):
            head_parameters = model.classifier.parameters()
        else:
            head_parameters = model.backbone.classifier.parameters()
        optimizer = torch.optim.AdamW(head_parameters, lr=1e-3)
        head_epochs = min(epochs, 5)
        for epoch in range(head_epochs):
            train_loss, train_accuracy = run_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                device,
                amp_enabled,
                scaler,
                noise_aug,
            )
            validation_loss, validation_accuracy = run_epoch(
                model, validation_loader, None, criterion, device, amp_enabled, scaler
            )
            print(
                f"fold={fold} stage=head epoch={epoch + 1}/{head_epochs} "
                f"loss={train_loss:.4f} acc={train_accuracy:.3f} "
                f"val_loss={validation_loss:.4f} val_acc={validation_accuracy:.3f}"
            )
            if validation_accuracy > best_validation_accuracy:
                best_validation_accuracy = validation_accuracy
                torch.save(
                    {"state_dict": model.state_dict(), "classes": classes},
                    checkpoint_path,
                )
                stale_epochs = 0
            else:
                stale_epochs += 1
        model.load_state_dict(
            torch.load(checkpoint_path, map_location=device, weights_only=True)[
                "state_dict"
            ]
        )
        model.set_backbone_finetuning(True)
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=1e-5, weight_decay=1e-4)
        fine_tune_epochs = max(0, epochs - head_epochs)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        fine_tune_epochs = epochs

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )
    for epoch in range(fine_tune_epochs):
        train_loss, train_accuracy = run_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            amp_enabled,
            scaler,
            noise_aug,
        )
        validation_loss, validation_accuracy = run_epoch(
            model, validation_loader, None, criterion, device, amp_enabled, scaler
        )
        scheduler.step(validation_accuracy)
        print(
            f"fold={fold} epoch={epoch + 1}/{fine_tune_epochs} "
            f"loss={train_loss:.4f} acc={train_accuracy:.3f} "
            f"val_loss={validation_loss:.4f} val_acc={validation_accuracy:.3f}"
        )
        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            torch.save(
                {"state_dict": model.state_dict(), "classes": classes},
                checkpoint_path,
            )
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                print("Early stopping: validation score did not improve.")
                break

    saved_checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=True
    )
    model.load_state_dict(saved_checkpoint["state_dict"])
    clean_loss, clean_accuracy = run_epoch(
        model, test_loader, None, criterion, device, amp_enabled, scaler
    )
    noisy_loss, noisy_accuracy = run_epoch(
        model, noisy_test_loader, None, criterion, device, amp_enabled, scaler
    )
    print(
        f"fold={fold} held-out clean_acc={clean_accuracy:.3f} "
        f"noisy_acc={noisy_accuracy:.3f} (noise={noise_snr_db:g} dB)"
    )
    return {
        "model": model_name,
        "fold": fold,
        "clean_accuracy": clean_accuracy,
        "noisy_accuracy": noisy_accuracy,
        "noise_snr_db": noise_snr_db,
        "noise_aug": noise_aug,
        "noise_type": noise_type,
    }


def write_metrics(
    metrics: Iterable[dict[str, float | int | str | bool]], output_dir: Path
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "metrics.csv"
    existing: list[dict[str, str]] = []
    if destination.exists():
        with destination.open("r", newline="", encoding="utf-8") as file:
            existing = list(csv.DictReader(file))
    additions = list(metrics)
    by_key = {
        (
            row["model"],
            str(row["fold"]),
            row.get("noise_snr_db", "10.0"),
            row.get("noise_aug", "False"),
            row.get("noise_type", "white"),
        ): row
        for row in existing
    }
    for row in additions:
        key = (
            str(row["model"]),
            str(row["fold"]),
            str(row["noise_snr_db"]),
            str(row["noise_aug"]),
            str(row.get("noise_type", "white")),
        )
        by_key[key] = {
            key: str(value) for key, value in row.items()
        }
    with destination.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "model",
                "fold",
                "noise_aug",
                "noise_type",
                "noise_snr_db",
                "clean_accuracy",
                "noisy_accuracy",
            ],
        )
        writer.writeheader()
        for key in sorted(by_key):
            row = by_key[key]
            row.setdefault("noise_aug", "False")
            row.setdefault("noise_type", "white")
            row.setdefault("noise_snr_db", "10.0")
            writer.writerow(row)
