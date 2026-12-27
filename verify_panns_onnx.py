from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from sklearn.metrics import accuracy_score

from esc50.data import (
    PANN_SAMPLE_RATE,
    ensure_dataset,
    read_metadata,
    read_wave,
    split_rows,
)
from esc50.models import PannsClassifier


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare PANNs PyTorch and ONNX on fold 1 test clips."
    )
    parser.add_argument(
        "--onnx",
        type=Path,
        default=PROJECT_ROOT / "web" / "models" / "panns-fold1.onnx",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "panns_aug_white_snr10_fold_1.pt",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=400,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.onnx.is_file():
        raise FileNotFoundError(f"Missing ONNX model: {args.onnx}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Missing PyTorch checkpoint: {args.checkpoint}")

    dataset_root = ensure_dataset(PROJECT_ROOT / "data")
    rows, classes = read_metadata(dataset_root)
    _, _, test_rows = split_rows(rows, test_fold=1, seed=42)
    test_rows = test_rows[: args.limit]
    class_to_index = {name: index for index, name in enumerate(classes)}

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True,
    )
    pytorch_model = PannsClassifier(
        class_count=len(classes),
        checkpoint_path=None,
    )
    pytorch_model.load_state_dict(checkpoint["state_dict"], strict=True)
    pytorch_model.eval()

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = max(1, __import__("os").cpu_count() or 1)
    ort_session = ort.InferenceSession(
        str(args.onnx),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )

    pytorch_predictions: list[int] = []
    onnx_predictions: list[int] = []
    targets: list[int] = []
    max_logit_difference = 0.0

    for row in test_rows:
        waveform = read_wave(
            dataset_root / "audio" / row["filename"],
            PANN_SAMPLE_RATE,
        )
        target = class_to_index[row["category"]]
        targets.append(target)

        waveform_tensor = torch.from_numpy(waveform).unsqueeze(0)
        with torch.no_grad():
            pytorch_logits = pytorch_model(waveform_tensor)
            if pytorch_logits.ndim == 1:
                pytorch_logits = pytorch_logits.unsqueeze(0)

        onnx_logits = ort_session.run(
            ["logits"],
            {"waveform": waveform_tensor.numpy()},
        )[0]

        pytorch_prediction = int(pytorch_logits.argmax(dim=1).item())
        onnx_prediction = int(np.argmax(onnx_logits, axis=1)[0])
        pytorch_predictions.append(pytorch_prediction)
        onnx_predictions.append(onnx_prediction)
        max_logit_difference = max(
            max_logit_difference,
            float(np.max(np.abs(pytorch_logits.numpy() - onnx_logits))),
        )

    pytorch_accuracy = accuracy_score(targets, pytorch_predictions)
    onnx_accuracy = accuracy_score(targets, onnx_predictions)
    prediction_agreement = float(
        np.mean(np.asarray(pytorch_predictions) == np.asarray(onnx_predictions))
    )
    matching_with_targets = int(
        sum(
            pytorch_prediction == onnx_prediction == target
            for pytorch_prediction, onnx_prediction, target in zip(
                pytorch_predictions,
                onnx_predictions,
                targets,
            )
        )
    )

    print(f"Clips checked: {len(test_rows)}")
    print(f"PyTorch accuracy: {pytorch_accuracy:.4f}")
    print(f"ONNX accuracy: {onnx_accuracy:.4f}")
    print(f"Prediction agreement: {prediction_agreement:.4f}")
    print(f"Max absolute logits difference: {max_logit_difference:.6f}")
    print(
        f"Matched target by both: "
        f"{matching_with_targets}/{len(test_rows)}"
    )


if __name__ == "__main__":
    main()
