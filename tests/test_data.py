import unittest

import numpy as np

from esc50.data import add_white_noise, mix_at_snr, split_rows


class DataHelpersTests(unittest.TestCase):
    def test_fold_split_keeps_held_out_fold_separate(self) -> None:
        rows = [
            {"fold": str(fold), "category": category, "filename": f"{category}-{fold}-{i}.wav"}
            for fold in range(1, 6)
            for category in ("rain", "dog", "clock")
            for i in range(2)
        ]

        train, validation, test = split_rows(rows, test_fold=3, seed=7)
        held_out_names = {row["filename"] for row in test}
        train_names = {row["filename"] for row in train}
        validation_names = {row["filename"] for row in validation}

        self.assertEqual({row["fold"] for row in test}, {"3"})
        self.assertFalse(held_out_names & train_names)
        self.assertFalse(held_out_names & validation_names)
        self.assertFalse(train_names & validation_names)

    def test_white_noise_uses_requested_signal_to_noise_ratio(self) -> None:
        signal = np.full(20_000, 0.1, dtype=np.float32)
        noisy = add_white_noise(signal, 10.0, np.random.default_rng(42))
        noise = noisy - signal
        measured_snr = 10 * np.log10(
            np.mean(np.square(signal)) / np.mean(np.square(noise))
        )

        self.assertAlmostEqual(float(measured_snr), 10.0, places=4)

    def test_real_recording_mix_has_requested_level_and_is_bounded(self) -> None:
        signal = np.full(20_000, 0.2, dtype=np.float32)
        recording = np.sin(np.linspace(0, 20_000, 20_000)).astype(np.float32)
        noisy = mix_at_snr(signal, recording, 10.0)
        signal_rms = np.sqrt(np.mean(np.square(signal)))
        residual = noisy - signal
        residual_rms = np.sqrt(np.mean(np.square(residual)))
        measured_snr = 20 * np.log10(float(signal_rms / residual_rms))

        self.assertGreater(float(measured_snr), 9.5)
        self.assertLess(float(measured_snr), 10.5)
        self.assertLessEqual(float(np.max(np.abs(noisy))), 1.0)


if __name__ == "__main__":
    unittest.main()
