import unittest

import torch
import torch.nn.functional as F

from esc50.models import PannsClassifier


class PannsAmpTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_panns_spectrogram_frontend_is_finite_in_amp(self) -> None:
        device = torch.device("cuda")
        model = PannsClassifier(
            class_count=5,
            checkpoint_path=None,
        ).to(device).train()
        waveforms = torch.randn(2, 32_000 * 5, device=device)
        labels = torch.tensor([1, 3], device=device)

        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(waveforms)
            loss = F.cross_entropy(logits, labels)

        self.assertTrue(torch.isfinite(logits).all().item())
        self.assertTrue(torch.isfinite(loss).item())


if __name__ == "__main__":
    unittest.main()
