"""Behavioral checks: python scripts/check_probe_training.py (small CPU jobs)."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.eval.probe_training import Readout, train_readout  # noqa: E402


class ProbeTrainingChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def train(self, x, y, xv, yv, hidden_dims=(), classification=False, steps=500):
        return train_readout(
            x,
            y,
            xv,
            yv,
            hidden_dims=hidden_dims,
            classification=classification,
            num_classes=2,
            config={
                "steps": steps,
                "batch_size": 128,
                "log_every": 100,
                "lr": 0.01,
                "weight_decay": 0.001,
                "final_lr_ratio": 0.1,
            },
            device=torch.device("cpu"),
            seed=42,
        )

    def test_last_step_and_validation_cannot_change_weights(self):
        rng = np.random.default_rng(12)
        x, xv = rng.normal(size=(256, 4)), rng.normal(size=(128, 4))
        w = rng.normal(size=(4, 4))
        y, yv = x @ w + 3, xv @ w + 3
        model, meta = self.train(x, y, xv, yv)
        # A deliberately conflicting validation target must not change updates
        # or cause selection of an earlier checkpoint.
        other, other_meta = self.train(x, y, xv, -yv)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, other.state_dict()[key], rtol=0, atol=0)
        self.assertEqual(meta["steps_completed"], 500)
        self.assertEqual(meta["checkpoint_step"], 500)
        self.assertEqual(meta["history"][-1]["step"], 500)
        self.assertGreater(
            other_meta["history"][-1]["val_loss"], other_meta["history"][0]["val_loss"]
        )
        self.assertLess(np.mean((model.predict(xv) - yv) ** 2), 0.02)
        np.testing.assert_allclose(model.x_mean.numpy(), x.mean(0), atol=1e-6)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "last.pt"
            torch.save(model.state_dict(), path)
            restored = Readout(4, 4, [])
            restored.load_state_dict(torch.load(path, weights_only=True))
            np.testing.assert_array_equal(model.predict(xv), restored.predict(xv))

    def test_mult_object_nonlinear_readout(self):
        rng = np.random.default_rng(91)
        x, xv = rng.uniform(-1, 1, size=(1024, 4)), rng.uniform(-1, 1, size=(512, 4))

        def labels(values):
            # Two objects: first class is XOR, second is linearly readable.
            ids = np.stack(
                (values[:, 0] * values[:, 1] > 0, values[:, 2] > 0), axis=1
            ).astype(int)
            return np.eye(2)[ids].reshape(len(values), 4)

        y, yv = labels(x), labels(xv)
        linear, _ = self.train(x, y, xv, yv, classification=True, steps=800)
        mlp, _ = self.train(
            x, y, xv, yv, hidden_dims=[32], classification=True, steps=800
        )
        truth = yv.reshape(-1, 2).argmax(-1)
        linear_accuracy = np.mean(linear.predict(xv).reshape(-1, 2).argmax(-1) == truth)
        mlp_accuracy = np.mean(mlp.predict(xv).reshape(-1, 2).argmax(-1) == truth)
        self.assertGreater(mlp_accuracy, 0.93)
        self.assertGreater(mlp_accuracy - linear_accuracy, 0.15)


if __name__ == "__main__":
    unittest.main(verbosity=2)
