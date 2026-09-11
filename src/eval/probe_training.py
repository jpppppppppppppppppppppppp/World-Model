"""Frozen-feature readouts trained for an exact number of optimizer updates."""

import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Readout(nn.Module):
    """Train-only affine normalization followed by Linear or a small GELU MLP."""

    def __init__(self, input_dim, output_dim, hidden_dims):
        super().__init__()
        self.register_buffer("x_mean", torch.zeros(input_dim))
        self.register_buffer("x_scale", torch.ones(input_dim))
        self.register_buffer("y_mean", torch.zeros(output_dim))
        self.register_buffer("y_scale", torch.ones(output_dim))
        layers = []
        dims = [input_dim, *hidden_dims, output_dim]
        for i, (din, dout) in enumerate(zip(dims, dims[1:])):
            layers.append(nn.Linear(din, dout))
            if i < len(dims) - 2:
                layers.append(nn.GELU())
        self.head = nn.Sequential(*layers)

    def forward(self, x):
        return self.head((x - self.x_mean) / self.x_scale)

    @torch.no_grad()
    def predict(self, x):
        self.eval()
        values = torch.as_tensor(x, dtype=torch.float32, device=self.x_mean.device)
        return (self(values) * self.y_scale + self.y_mean).cpu().numpy()


def train_readout(
    x_train,
    y_train,
    x_val,
    y_val,
    *,
    hidden_dims,
    classification,
    num_classes,
    config,
    device,
    seed,
):
    """Return the LAST step, with validation used only for logging.

    Test data is deliberately absent from this API. Every model gets exactly
    config.steps minibatch AdamW updates; there is no fitting solver, validation
    selection, early stopping, or validation-dependent learning-rate schedule.
    Minibatches sample train videos with replacement, keeping all their objects.
    """
    steps, batch_size = int(config["steps"]), int(config["batch_size"])
    log_every = int(config["log_every"])
    lr, final_ratio = float(config["lr"]), float(config["final_lr_ratio"])
    if steps < 1 or batch_size < 1 or log_every < 1:
        raise ValueError("steps, batch_size and log_every must be positive")
    if lr <= 0 or not 0 <= final_ratio <= 1 or float(config["weight_decay"]) < 0:
        raise ValueError("Invalid optimizer settings")
    if any(int(d) < 1 for d in hidden_dims):
        raise ValueError("Hidden dimensions must be positive")
    arrays = [np.asarray(a, dtype=np.float32) for a in (x_train, y_train, x_val, y_val)]
    if any(a.ndim != 2 or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Features and labels must be finite 2D arrays")
    if len(x_train) != len(y_train) or len(x_val) != len(y_val):
        raise ValueError("Feature/label row counts must agree")
    torch.manual_seed(seed)
    model = Readout(arrays[0].shape[1], arrays[1].shape[1], hidden_dims).to(device)
    xt, yt, xv, yv = [torch.as_tensor(a, device=device) for a in arrays]
    with torch.no_grad():
        model.x_mean.copy_(xt.mean(0))
        scale = xt.std(0, correction=0)
        model.x_scale.copy_(torch.where(scale < 1e-8, 1.0, scale))
        if classification:
            if yt.shape[1] % num_classes:
                raise ValueError(
                    "Shape logits must contain one class vector per object"
                )
            yt = yt.reshape(len(yt), -1, num_classes).argmax(-1)
            yv = yv.reshape(len(yv), -1, num_classes).argmax(-1)
        else:
            model.y_mean.copy_(yt.mean(0))
            scale = yt.std(0, correction=0)
            model.y_scale.copy_(torch.where(scale < 1e-8, 1.0, scale))
            yt = (yt - model.y_mean) / model.y_scale
            yv = (yv - model.y_mean) / model.y_scale

    def objective(prediction, target):
        if classification:
            return F.cross_entropy(
                prediction.reshape(-1, num_classes), target.reshape(-1)
            )
        return F.mse_loss(prediction, target)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=float(config["weight_decay"])
    )
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    history = []
    start = time.monotonic()

    def record(step, current_lr):
        model.eval()
        with torch.no_grad():
            history.append(
                {
                    "step": step,
                    "lr": current_lr,
                    "train_loss": float(objective(model(xt), yt)),
                    "val_loss": float(objective(model(xv), yv)),
                }
            )

    record(0, lr)
    for step in range(1, steps + 1):
        # Predefined cosine schedule; independent of all observed metrics.
        progress = (step - 1) / max(steps - 1, 1)
        current_lr = lr * (
            final_ratio + (1 - final_ratio) * (1 + math.cos(math.pi * progress)) / 2
        )
        for group in optimizer.param_groups:
            group["lr"] = current_lr
        model.train()
        indices = torch.randint(
            len(xt), (batch_size,), generator=generator, device=device
        )
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model(xt[indices]), yt[indices])
        loss.backward()
        optimizer.step()
        if step % log_every == 0 or step == steps:
            record(step, current_lr)
    model.eval()
    if not all(
        np.isfinite(row["train_loss"]) and np.isfinite(row["val_loss"])
        for row in history
    ):
        raise RuntimeError("Nonfinite training/validation loss")
    metadata = {
        "steps_completed": steps,
        "checkpoint_step": steps,
        "checkpoint_selection": "last_step",
        "validation_use": "logging_only",
        "seed": seed,
        "input_dim": arrays[0].shape[1],
        "output_dim": arrays[1].shape[1],
        "hidden_dims": list(hidden_dims),
        "classification": bool(classification),
        "num_classes": num_classes if classification else None,
        "parameters": sum(p.numel() for p in model.parameters()),
        "optimizer": "AdamW",
        "training_config": dict(config),
        "loss": "cross_entropy" if classification else "train_scaled_mse",
        "seconds": time.monotonic() - start,
        "history": history,
    }
    return model, metadata
