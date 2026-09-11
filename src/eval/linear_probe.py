"""Metrics for trained frozen-feature probes; no probe optimization here."""

import numpy as np


def balanced_accuracy(labels: np.ndarray, predicted: np.ndarray) -> float:
    labels = np.asarray(labels).reshape(-1)
    predicted = np.asarray(predicted).reshape(-1)
    return float(
        np.mean([np.mean(predicted[labels == cls] == cls) for cls in np.unique(labels)])
    )


def regression_metrics(y, predicted, prior):
    """R² is undefined for constant targets; keep it null instead of faking 0/1."""
    y, predicted = np.asarray(y), np.asarray(predicted)
    error = predicted - y
    mse_dim = np.mean(error**2, axis=0)
    variance = np.var(y, axis=0)
    varying = variance > 1e-10
    r2_dim = [
        float(1 - mse_dim[i] / variance[i]) if varying[i] else None
        for i in range(y.shape[1])
    ]
    mse = float(np.mean(error**2))
    prior_mse = float(np.mean((y - prior) ** 2))
    return {
        "mse": mse,
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(mse)),
        "r2": (
            float(np.mean([v for v in r2_dim if v is not None]))
            if varying.any()
            else None
        ),
        "r2_per_dimension": r2_dim,
        "constant_dimensions": np.flatnonzero(~varying).tolist(),
        "skill_over_train_mean": (
            float(1 - mse / prior_mse) if prior_mse > 1e-10 else None
        ),
    }


def classification_metrics(y, scores, num_classes):
    labels = y.reshape(-1, num_classes).argmax(-1)
    predicted = scores.reshape(-1, num_classes).argmax(-1)
    confusion = np.zeros((num_classes, num_classes), dtype=int)
    np.add.at(confusion, (labels, predicted), 1)
    return {
        "accuracy": float(np.mean(predicted == labels)),
        "balanced_accuracy": balanced_accuracy(labels, predicted),
        "confusion_matrix": confusion.tolist(),
    }


def cluster_interval(
    y,
    predicted,
    groups,
    prior,
    *,
    classification=False,
    num_classes=None,
    repetitions=200,
    seed=0,
):
    """Bootstrap whole videos; objects within a scene stay together."""
    if repetitions <= 0:
        return None
    unique = np.unique(groups)
    if len(unique) < 2:
        return None
    indices = [np.flatnonzero(groups == g) for g in unique]
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(repetitions):
        rows = np.concatenate(
            [indices[i] for i in rng.integers(len(unique), size=len(unique))]
        )
        if classification:
            classes = num_classes or y.shape[-1]
            value = classification_metrics(y[rows], predicted[rows], classes)[
                "balanced_accuracy"
            ]
        else:
            value = regression_metrics(y[rows], predicted[rows], prior)["r2"]
        if value is not None and np.isfinite(value):
            samples.append(value)
    return np.quantile(samples, [0.025, 0.975]).tolist() if samples else None
