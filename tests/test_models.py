import unittest

import torch
import torch.nn.functional as F

from esc50.models import LogMelCNN


class LogMelCNNAmpTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_mixed_precision_has_finite_loss_and_gradients(self) -> None:
        device = torch.device("cuda")
        model = LogMelCNN(class_count=5).to(device).train()
        waveforms = torch.randn(2, 22_050 * 5, device=device)
        labels = torch.tensor([1, 3], device=device)

        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(waveforms)
            loss = F.cross_entropy(logits, labels)
        loss.backward()

        self.assertTrue(torch.isfinite(logits).all().item())
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(
            all(
                parameter.grad is None
                or torch.isfinite(parameter.grad).all().item()
                for parameter in model.parameters()
            )
        )


if __name__ == "__main__":
    unittest.main()
