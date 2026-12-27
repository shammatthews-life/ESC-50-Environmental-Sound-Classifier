from __future__ import annotations

import shutil
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torchaudio
from tqdm import tqdm

from esc50.data import CNN_SAMPLE_RATE, PANN_SAMPLE_RATE


class LogMelCNN(nn.Module):
    def __init__(self, class_count: int) -> None:
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=CNN_SAMPLE_RATE,
            n_fft=1024,
            win_length=1024,
            hop_length=256,
            n_mels=128,
            f_min=20,
            f_max=11_025,
            power=2.0,
        )
        channels = (1, 32, 64, 128, 192)
        blocks: list[nn.Module] = []
        for in_channels, out_channels in zip(channels, channels[1:]):
            blocks.extend(
                [
                    nn.Conv2d(
                        in_channels,
                        out_channels,
                        kernel_size=3,
                        padding=1,
                        bias=False,
                    ),
                    nn.BatchNorm2d(out_channels),
                    nn.GELU(),
                    nn.MaxPool2d(2),
                    nn.Dropout2d(0.15),
                ]
            )
        self.encoder = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d((1, 1)))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(channels[-1], class_count),
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=waveform.device.type, enabled=False):
            mel = self.mel(waveform.float())
            log_mel = torch.log(mel.clamp_min(1e-8))
            mean = log_mel.mean(dim=(1, 2), keepdim=True)
            std = log_mel.std(dim=(1, 2), keepdim=True).clamp_min(1e-4)
            features = ((log_mel - mean) / std).unsqueeze(1)
        return self.classifier(self.encoder(features))


class PannsClassifier(nn.Module):
    def __init__(self, class_count: int, checkpoint_path: Path | None = None) -> None:
        super().__init__()
        ensure_panns_labels()
        try:
            from panns_inference.models import Cnn14
        except ImportError as error:
            raise RuntimeError(
                "PANNs requires panns-inference; run .\\.venv\\Scripts\\python.exe "
                "-m pip install -r requirements.txt"
            ) from error

        self.backbone = Cnn14(
            sample_rate=PANN_SAMPLE_RATE,
            window_size=1024,
            hop_size=320,
            mel_bins=64,
            fmin=50,
            fmax=14_000,
            classes_num=527,
        )
        if checkpoint_path is not None:
            load_panns_checkpoint(self.backbone, checkpoint_path)
        self.classifier = nn.Linear(2048, class_count)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=waveform.device.type, enabled=False):
            embedding = self.backbone(waveform.float(), None)["embedding"]
        return self.classifier(embedding)

    def set_backbone_finetuning(self, enabled: bool) -> None:
        for name, parameter in self.backbone.named_parameters():
            parameter.requires_grad = enabled and not name.startswith("fc_audioset.")
        self.backbone.train(enabled)
        self.classifier.train()


class AstClassifier(nn.Module):
    def __init__(self, class_count: int) -> None:
        super().__init__()
        try:
            from transformers import ASTFeatureExtractor, ASTForAudioClassification
        except ImportError as error:
            raise RuntimeError(
                "AST requires transformers; run setup.ps1 or pip install transformers"
            ) from error

        model_name = "MIT/ast-finetuned-audioset-10-10-0.4593"
        self.feature_extractor = ASTFeatureExtractor.from_pretrained(model_name)
        self.backbone = ASTForAudioClassification.from_pretrained(
            model_name,
            num_labels=class_count,
            ignore_mismatched_sizes=True,
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            inputs = self.feature_extractor(
                waveform.detach().float().cpu().numpy(),
                sampling_rate=16_000,
                return_tensors="pt",
            )
        input_values = inputs["input_values"].to(waveform.device)
        return self.backbone(input_values=input_values).logits

    def set_backbone_finetuning(self, enabled: bool) -> None:
        for name, parameter in self.backbone.named_parameters():
            parameter.requires_grad = enabled or name.startswith("classifier")
        self.backbone.train(enabled)


def load_panns_checkpoint(backbone: nn.Module, checkpoint_path: Path) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    if not checkpoint_path.is_file() or checkpoint_path.stat().st_size < 300_000_000:
        url = (
            "https://zenodo.org/record/3987831/files/"
            "Cnn14_mAP%3D0.431.pth?download=1"
        )
        print(f"Downloading pretrained PANNs CNN14 weights to {checkpoint_path} ...")
        download_url_atomic(
            url, checkpoint_path, minimum_size=300_000_000, description="PANNs weights"
        )
    checkpoint: dict[str, Any] = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    backbone.load_state_dict(checkpoint["model"], strict=True)


def ensure_panns_labels() -> None:
    labels_path = Path.home() / "panns_data" / "class_labels_indices.csv"
    if labels_path.is_file() and labels_path.stat().st_size > 0:
        return

    labels_path.parent.mkdir(parents=True, exist_ok=True)
    download_url_atomic(
        "https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv",
        labels_path,
        minimum_size=1,
        description="AudioSet labels",
    )


def download_url_atomic(
    url: str, destination: Path, minimum_size: int, description: str
) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f"{destination.stem}-",
            suffix=".download",
            dir=destination.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            request = urllib.request.Request(
                url, headers={"User-Agent": "esc50-audio-classifier/1.0"}
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                total_size = int(response.headers.get("Content-Length", "0"))
                with tqdm(
                    total=total_size or None,
                    desc=description,
                    unit="B",
                    unit_scale=True,
                ) as progress:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        temporary_file.write(chunk)
                        progress.update(len(chunk))

        if temporary_path.stat().st_size < minimum_size:
            raise ValueError(
                f"Downloaded {description} is smaller than the required "
                f"{minimum_size} bytes."
            )
        temporary_path.replace(destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def create_model(
    model_name: str,
    class_count: int,
    device: torch.device,
    panns_checkpoint: Path,
    initialize_panns: bool = True,
) -> nn.Module:
    if model_name == "cnn":
        model: nn.Module = LogMelCNN(class_count)
    elif model_name == "panns":
        model = PannsClassifier(
            class_count, panns_checkpoint if initialize_panns else None
        )
    elif model_name == "ast":
        model = AstClassifier(class_count)
    else:
        raise ValueError(f"Neural model not supported: {model_name}")
    return model.to(device)
