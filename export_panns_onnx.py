from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from esc50.data import ensure_dataset, read_metadata, split_rows
from esc50.models import PannsClassifier


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export PANNs fold 1 with spectrogram frontend to ONNX."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT
        / "outputs"
        / "panns_aug_white_snr10_fold_1.pt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "web" / "models" / "panns-fold1.onnx",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
    )
    return parser.parse_args()


def load_fold_test_rows() -> tuple[Path, list[dict[str, str]], list[str], list[dict[str, str]]]:
    dataset_root = ensure_dataset(PROJECT_ROOT / "data")
    rows, classes = read_metadata(dataset_root)
    _, _, test_rows = split_rows(rows, test_fold=1, seed=42)
    return dataset_root, rows, classes, test_rows


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    dataset_root, all_rows, classes, test_rows = load_fold_test_rows()
    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    model = PannsClassifier(
        class_count=len(classes),
        checkpoint_path=None,
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    sample = torch.zeros((1, 32_000 * 5), dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (sample,),
            str(args.output),
            dynamo=False,
            export_params=True,
            opset_version=args.opset,
            do_constant_folding=True,
            input_names=["waveform"],
            output_names=["logits"],
            dynamic_axes={
                "waveform": {0: "batch"},
                "logits": {0: "batch"},
            },
        )

    labels_path = args.output.with_suffix(".json")
    labels_path.write_text(
        json.dumps(
            {
                "classes": classes,
                "sample_rate": 32_000,
                "clip_seconds": 5,
                "checkpoint": str(args.checkpoint),
                "opset": args.opset,
                "dynamic_batch": True,
                "spectrogram_included": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Exported ONNX model: {args.output}")
    print(f"Model size: {args.output.stat().st_size / (1024 * 1024):.2f} MiB")
    print(f"Labels: {labels_path}")


if __name__ == "__main__":
    main()
