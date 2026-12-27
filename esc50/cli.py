from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from esc50.data import (
    CNN_SAMPLE_RATE,
    PANN_SAMPLE_RATE,
    ensure_dataset,
    read_metadata,
    read_wave,
)
from esc50.models import create_model
from esc50.training import (
    choose_device,
    mfcc_vector,
    set_seed,
    train_mfcc,
    train_neural_fold,
    write_metrics,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return parsed


def add_common_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m esc50",
        description="Train and evaluate ESC-50 environmental sound classifiers.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="Download and verify ESC-50.")
    add_common_paths(download)

    train = commands.add_parser(
        "train", help="Train one model on one or all five official folds."
    )
    train.add_argument("--model", choices=["mfcc", "cnn", "panns", "ast"], required=True)
    train.add_argument("--fold", type=int, choices=range(1, 6), default=None)
    train.add_argument("--epochs", type=positive_int, default=25)
    train.add_argument("--batch-size", type=positive_int, default=None)
    train.add_argument("--workers", type=nonnegative_int, default=0)
    train.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    train.add_argument("--noise-snr-db", type=float, default=10.0)
    train.add_argument("--noise-type", choices=["white", "real"], default="white")
    train.add_argument("--noise-aug", action="store_true")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument(
        "--panns-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "data" / "checkpoints" / "Cnn14_mAP_0.431.pth",
    )
    add_common_paths(train)

    predict = commands.add_parser(
        "predict", help="Predict the ESC-50 class for one local audio file."
    )
    predict.add_argument("--model", choices=["mfcc", "cnn", "panns", "ast"], required=True)
    predict.add_argument("--fold", type=int, choices=range(1, 6), required=True)
    predict.add_argument("--audio", type=Path, required=True)
    predict.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    predict.add_argument("--noise-snr-db", type=float, default=10.0)
    predict.add_argument("--noise-type", choices=["white", "real"], default="white")
    predict.add_argument("--noise-aug", action="store_true")
    predict.add_argument(
        "--panns-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "data" / "checkpoints" / "Cnn14_mAP_0.431.pth",
    )
    add_common_paths(predict)

    report = commands.add_parser(
        "report", help="Summarize clean and noisy accuracy across available folds."
    )
    add_common_paths(report)
    return parser


def execute_download(args: argparse.Namespace) -> None:
    root = ensure_dataset(args.data_dir)
    rows, classes = read_metadata(root)
    print(f"Dataset ready: {len(rows)} clips, {len(classes)} classes at {root}")


def execute_train(args: argparse.Namespace) -> None:
    dataset_root = ensure_dataset(args.data_dir)
    rows, classes = read_metadata(dataset_root)
    set_seed(args.seed)
    device = (
        torch.device("cpu")
        if args.model == "mfcc"
        else choose_device(args.device)
    )
    print(f"Model: {args.model} | device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")

    folds = [args.fold] if args.fold else [1, 2, 3, 4, 5]
    metrics = []
    for fold in folds:
        if args.model == "mfcc":
            result = train_mfcc(
                dataset_root,
                rows,
                classes,
                fold,
                args.output_dir,
                args.seed,
                args.noise_snr_db,
                args.noise_aug,
            )
        else:
            if args.model == "panns":
                default_batch_size = 2
            elif args.model == "ast":
                default_batch_size = 1
            else:
                default_batch_size = 32
            result = train_neural_fold(
                args.model,
                dataset_root,
                rows,
                classes,
                fold,
                args.output_dir,
                args.panns_checkpoint,
                args.seed,
                args.epochs,
                args.batch_size or default_batch_size,
                args.workers,
                device,
                args.noise_snr_db,
                args.noise_aug,
                args.noise_type,
            )
        metrics.append(result)
        write_metrics(metrics, args.output_dir)
    print(f"Saved fold metrics to {args.output_dir / 'metrics.csv'}")


def execute_predict(args: argparse.Namespace) -> None:
    if not args.audio.is_file():
        raise FileNotFoundError(f"Audio file does not exist: {args.audio}")
    checkpoint_tag = "aug" if args.noise_aug else "clean"
    checkpoint_path = (
        args.output_dir
        / f"{args.model}_{checkpoint_tag}_{args.noise_type}_snr{args.noise_snr_db:g}_fold_{args.fold}"
    )
    if args.model == "mfcc":
        bundle = joblib.load(checkpoint_path.with_suffix(".joblib"))
        classes = bundle["classes"]
        waveform = read_wave(args.audio, CNN_SAMPLE_RATE)
        features = mfcc_vector(waveform).reshape(1, -1)
        predicted_index = int(bundle["model"].predict(features)[0])
        scores = bundle["model"].decision_function(features)[0]
        confidence = float(np.max(scores))
    else:
        device = choose_device(args.device)
        if args.model == "panns":
            sample_rate = PANN_SAMPLE_RATE
        elif args.model == "ast":
            sample_rate = 16_000
        else:
            sample_rate = CNN_SAMPLE_RATE
        waveform = torch.from_numpy(read_wave(args.audio, sample_rate)).unsqueeze(0)
        checkpoint = torch.load(
            checkpoint_path.with_suffix(".pt"), map_location=device, weights_only=True
        )
        classes = checkpoint["classes"]
        model = create_model(
            args.model,
            len(classes),
            device,
            args.panns_checkpoint,
            initialize_panns=False,
        )
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        with torch.inference_mode():
            logits = model(waveform.to(device))
            probabilities = logits.softmax(dim=1)[0]
        predicted_index = int(probabilities.argmax())
        confidence = float(probabilities[predicted_index])

    print(
        f"{classes[predicted_index]} "
        f"(model={args.model}, fold={args.fold}, score={confidence:.3f})"
    )


def execute_report(args: argparse.Namespace) -> None:
    metrics_path = args.output_dir / "metrics.csv"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"No metrics found at {metrics_path}; train a model first.")
    metrics = pd.read_csv(metrics_path)
    if "noise_aug" not in metrics:
        metrics["noise_aug"] = False
    if "noise_snr_db" not in metrics:
        metrics["noise_snr_db"] = 10.0
    if "noise_type" not in metrics:
        metrics["noise_type"] = "white"
    summary = (
        metrics.groupby(
            ["model", "noise_aug", "noise_type", "noise_snr_db"],
            as_index=False,
            dropna=False,
        )
        .agg(
            folds=("fold", "nunique"),
            clean_accuracy=("clean_accuracy", "mean"),
            noisy_accuracy=("noisy_accuracy", "mean"),
        )
        .sort_values(["model", "noise_aug", "noise_type", "noise_snr_db"])
    )
    summary["accuracy_drop"] = summary["clean_accuracy"] - summary["noisy_accuracy"]
    confidence_intervals: dict[tuple[str, bool, str, float], str] = {}
    rng = np.random.default_rng(42)
    for row in summary.itertuples(index=False):
        matching = metrics[
            (metrics["model"] == row.model)
            & (metrics["noise_aug"].fillna(False).astype(bool) == row.noise_aug)
            & (metrics["noise_type"].fillna("white").astype(str) == row.noise_type)
            & (metrics["noise_snr_db"].fillna(10.0) == row.noise_snr_db)
        ]
        accuracies = matching["clean_accuracy"].to_numpy(dtype=float)
        if accuracies.size < 2:
            confidence_intervals[(row.model, bool(row.noise_aug), row.noise_type, row.noise_snr_db)] = (
                f"{accuracies[0]:.3f}-{accuracies[0]:.3f}"
                if accuracies.size
                else "n/a"
            )
        else:
            boot_means = rng.choice(
                accuracies, size=(20_000, accuracies.size), replace=True
            ).mean(axis=1)
            low, high = np.quantile(boot_means, [0.025, 0.975])
            confidence_intervals[(row.model, bool(row.noise_aug), row.noise_type, row.noise_snr_db)] = (
                f"{low:.3f}-{high:.3f}"
            )
    lines = [
        "# ESC-50 Results",
        "",
        "Mean held-out accuracy across the available official folds. "
        "Training condition and additive-white-noise test SNR are shown per row.",
        "",
        "| Model | Noise augmentation | Noise type | Test SNR (dB) | Folds | Clean accuracy | Noisy accuracy | 95% CI | Accuracy drop |",
        "|---|:---:|:---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        ci_key = (row.model, bool(row.noise_aug), row.noise_type, row.noise_snr_db)
        lines.append(
            f"| {row.model} | {'yes' if row.noise_aug else 'no'} | "
            f"{row.noise_type} | {row.noise_snr_db:g} | {row.folds} | "
            f"{row.clean_accuracy:.3f} | {row.noisy_accuracy:.3f} | "
            f"{confidence_intervals[ci_key]} | {row.accuracy_drop:.3f} |"
        )
    report_path = args.output_dir / "report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {report_path}\n\n" + "\n".join(lines[4:]))


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "download":
        execute_download(args)
    elif args.command == "train":
        execute_train(args)
    elif args.command == "predict":
        execute_predict(args)
    elif args.command == "report":
        execute_report(args)


if __name__ == "__main__":
    main()
