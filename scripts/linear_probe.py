"""Single-GPU, frozen action-token probes configured in configs/config.yaml.

Run: python scripts/linear_probe.py probe.output_dir=tmp/action-probe
"""

# ruff: noqa: E402

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

# Limit CPU library threads in this process and spawned image-loading workers.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from omegaconf import OmegaConf
import torch

from src.eval.linear_probe import (
    classification_metrics,
    cluster_interval,
    regression_metrics,
)
from src.eval.probe_data import TASKS, read_video, select_splits, validate_frame_indices
from src.eval.probe_training import train_readout
from src.models.model import WorldModel
from src.utils import load_config


def resolve_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def dataset_shape_classes(dataset_dir, fallback):
    """Labels belong to the probe dataset, including when using an old encoder."""
    schemas = []
    for split in ("train", "test"):
        path = dataset_dir / split / "manifest.json"
        meta = json.loads(path.read_text()) if path.exists() else {}
        classes = meta.get("shape_classes", list(fallback))
        if not classes or len(set(classes)) != len(classes):
            raise ValueError(f"Invalid shape class schema in {path}")
        schemas.append(classes)
    if schemas[0] != schemas[1]:
        raise ValueError("Probe train/test shape class schemas differ")
    return schemas[0]


def make_signature(cfg, model_cfg, checkpoint, selected, shape_classes):
    p = cfg.probe
    code_files = sorted((ROOT / "src/models").rglob("*.py")) + [
        ROOT / "src/eval/probe_data.py",
        Path(__file__).resolve(),
    ]
    # Fingerprint the selected metadata contents and image size/mtime. PNG
    # contents are assumed immutable when size and nanosecond mtime are equal.
    dataset_hash = hashlib.sha256()
    for split, videos in selected.items():
        for video in videos:
            metadata = (video / "meta.json").read_bytes()
            dataset_hash.update(str(video).encode())
            dataset_hash.update(metadata)
            meta = json.loads(metadata)
            for index in p.frame_indices:
                info = meta["frames"][index]
                name = info if isinstance(info, str) else info["file_path"]
                stat = (video / name).stat()
                dataset_hash.update(
                    f"{split}/{name}:{stat.st_size}:{stat.st_mtime_ns}".encode()
                )
    description = {
        "version": 2,
        "checkpoint_sha256": file_hash(checkpoint),
        "model": OmegaConf.to_container(model_cfg.model, resolve=True),
        "image_size": int(model_cfg.image_size),
        "patch_size": int(model_cfg.patch_size),
        "max_objects": int(p.max_objects),
        "shape_classes": shape_classes,
        "dataset_dir": str(resolve_path(p.dataset_dir)),
        "selected_data_sha256": dataset_hash.hexdigest(),
        "source": int(p.source),
        "frame_indices": list(p.frame_indices),
        "seed": int(p.seed),
        "split_sizes": {s: len(v) for s, v in selected.items()},
        "code_sha256": {str(f.relative_to(ROOT)): file_hash(f) for f in code_files},
        "torch_version": torch.__version__,
        "feature_precision": "float32",
        "mask": "all_visible",
        "input_quantization": "uint8 PNG equivalent",
    }
    digest = hashlib.sha256(
        json.dumps(description, sort_keys=True).encode()
    ).hexdigest()
    return digest, description


def load_encoder(model_cfg, checkpoint, device):
    model = WorldModel(**{k: v for k, v in model_cfg.model.items() if k != "_target_"})
    encoder = model.encoder
    del model
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = saved.get("model", saved)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    encoder.load_state_dict(
        {
            k.removeprefix("encoder."): v
            for k, v in state.items()
            if k.startswith("encoder.")
        },
        strict=True,
    )
    del saved, state
    encoder.eval().requires_grad_(False)
    return encoder.to(device)


def encode(encoder, frames, source, batch_size, device):
    result = []
    for begin in range(0, len(frames), batch_size):
        images = (
            torch.from_numpy(frames[begin : begin + batch_size])
            .to(device)
            .float()
            .div_(255)
        )
        b, s = images.shape[:2]
        with torch.inference_mode():
            tokens, loc = encoder.process_image(images)
            tokens = tokens.reshape(b, s, -1, encoder.embed_dim)
            actions, _, _ = encoder.process_token(tokens, loc)
            # Same post-normalization target tokens used by WorldModel.forward.
            result.append(actions[:, source:].flatten(2).cpu().numpy())
    return np.concatenate(result)


def extract_split(
    cfg, model_cfg, encoder, split, videos, device, out, signature, shape_classes
):
    p = cfg.probe
    path = out / f"features_{split}.npz"
    if path.exists() and p.reuse_features:
        with np.load(path, allow_pickle=False) as saved:
            if saved["signature"].item() != signature:
                raise ValueError(
                    f"Stale feature cache: {path}. Use another output_dir or probe.reuse_features=false"
                )
            data = {k: saved[k] for k in saved.files if k != "signature"}
        print(f"Reused {split}: {len(data['z'])} videos", flush=True)
        return data

    total = len(videos)
    tasks = [
        (
            str(video),
            list(p.frame_indices),
            int(p.source),
            shape_classes,
            int(p.max_objects),
            int(model_cfg.image_size),
        )
        for video in videos
    ]
    pool = mp.get_context("spawn").Pool(int(p.workers)) if p.workers else None
    iterator = (
        pool.imap(read_video, tasks, chunksize=4) if pool else map(read_video, tasks)
    )
    features, counts, hashes = [], [], []
    targets = {name: [] for name in TASKS}
    pending, buffered = [], 0
    start = time.monotonic()
    try:
        for i, (frames, labels, count, track_hash) in enumerate(iterator):
            pending.append(frames)
            buffered += 1
            counts.append(count)
            hashes.append(track_hash)
            for name in TASKS:
                targets[name].append(labels[name])
            if buffered >= p.batch_size or i == total - 1:
                features.append(
                    encode(
                        encoder,
                        np.stack(pending),
                        int(p.source),
                        int(p.batch_size),
                        device,
                    )
                )
                pending, buffered = [], 0
            if (i + 1) % 512 == 0 or i == total - 1:
                print(
                    f"{split}: {i + 1}/{total} independent videos ({time.monotonic() - start:.1f}s)",
                    flush=True,
                )
    finally:
        if pool:
            pool.terminate()
            pool.join()
    data = {
        "z": np.concatenate(features),
        "counts": np.array(counts),
        "groups": np.arange(total),
        "video_paths": np.array([str(v) for v in videos]),
        "trajectory_hashes": np.array(hashes),
        **{name: np.stack(values) for name, values in targets.items()},
    }
    np.savez_compressed(path, signature=np.array(signature), **data)
    return data


def evaluate(cfg, splits, out, signature):
    p = cfg.probe
    training_config = OmegaConf.to_container(p.training, resolve=True)
    tiers = OmegaConf.to_container(p.tiers, resolve=True)
    train, val, test = [splits[s] for s in ("train", "val", "test")]
    frames = list(p.frame_indices)[p.source :]
    report = {}
    classes = train["shape"].shape[-1] // int(p.max_objects)
    total_models, started = 0, time.monotonic()
    for count, t, frame in (
        (n, t, f)
        for n in range(1, int(p.max_objects) + 1)
        for t, f in enumerate(frames)
    ):
        selected = [d["counts"] == count for d in (train, val, test)]
        sizes = {
            s: int(mask.sum()) for s, mask in zip(("train", "val", "test"), selected)
        }
        key = f"objects_{count}/frame_{frame}"
        entry = {"num_objects": count, "frame": frame, "videos": sizes, "tasks": {}}
        report[key] = entry
        if min(sizes.values()) < 2:
            entry["skipped"] = "Need >=2 videos per split for this object count"
            continue
        xs = [d["z"][mask, t] for d, mask in zip((train, val, test), selected)]
        print(f"Training readouts: {key}, videos={sizes}", flush=True)
        # The same row permutation is used for every target/tier in this group.
        permutation = np.random.default_rng(int(p.seed) + t + count * 100).permutation(
            len(xs[0])
        )
        for task_index, (name, spec) in enumerate(TASKS.items()):
            width = spec.get("width", classes) * (count if spec["per_object"] else 1)
            ys = [
                d[name][mask, t, :width].astype(np.float32)
                for d, mask in zip((train, val, test), selected)
            ]
            valid = [np.isfinite(y).all(1) for y in ys]
            if not all(v.all() for v in valid):
                entry["tasks"][name] = {
                    **spec,
                    "skipped": "Exact metadata labels missing; no pixel-derived substitutes",
                    "labeled_videos": {
                        s: int(v.sum()) for s, v in zip(("train", "val", "test"), valid)
                    },
                }
                continue
            classification = spec.get("classification", False)
            prior = ys[0].mean(0)

            def metrics(y, prediction, bootstrap=False):
                if classification:
                    result = classification_metrics(y, prediction, classes)
                    result["accuracy_per_object"] = [
                        classification_metrics(
                            y[:, i * classes : (i + 1) * classes],
                            prediction[:, i * classes : (i + 1) * classes],
                            classes,
                        )["accuracy"]
                        for i in range(count)
                    ]
                else:
                    result = regression_metrics(y, prediction, prior)
                if bootstrap:
                    result["ci95"] = cluster_interval(
                        y,
                        prediction,
                        test["groups"][selected[2]],
                        prior,
                        classification=classification,
                        num_classes=classes,
                        repetitions=int(p.bootstrap_repetitions),
                        seed=int(p.seed),
                    )
                return result

            result = {
                **spec,
                "train_prior": metrics(ys[2], np.tile(prior, (len(ys[2]), 1))),
                "probes": {},
            }
            entry["tasks"][name] = result
            for tier, hidden_dims in tiers.items():
                result["probes"][tier] = {}
                seed = int(p.seed) + count * 1000 + t * 100 + task_index
                for control, labels in (
                    ("action", ys[0]),
                    ("shuffled_labels", ys[0][permutation]),
                ):
                    prefix = f"{key}/{name}/{tier}/{control}"
                    print(
                        f"  {prefix}: starting {p.training.steps} AdamW steps",
                        flush=True,
                    )
                    model, metadata = train_readout(
                        xs[0],
                        labels,
                        xs[1],
                        ys[1],
                        hidden_dims=hidden_dims,
                        classification=classification,
                        num_classes=classes,
                        config=training_config,
                        device=torch.device(p.device),
                        seed=seed,
                    )
                    ckpt = (
                        out
                        / "checkpoints"
                        / key
                        / name
                        / tier
                        / f"{control}_step_{metadata['checkpoint_step']}.pt"
                    )
                    ckpt.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "state_dict": {
                                k: v.detach().cpu()
                                for k, v in model.state_dict().items()
                            },
                            "training": metadata,
                            "feature_signature": signature,
                            "group": key,
                            "task": name,
                            "tier": tier,
                            "control": control,
                        },
                        ckpt,
                    )
                    record = {
                        "checkpoint": str(ckpt.relative_to(out)),
                        "training": metadata,
                        # Report true-label train metrics for both controls.
                        "train": metrics(ys[0], model.predict(xs[0])),
                        "val": metrics(ys[1], model.predict(xs[1])),
                        "test": metrics(ys[2], model.predict(xs[2]), bootstrap=True),
                    }
                    result["probes"][tier][control] = record
                    total_models += 1
                    print(
                        f"    completed step {metadata['steps_completed']}; "
                        f"train loss={metadata['history'][-1]['train_loss']:.4f}, "
                        f"val loss={metadata['history'][-1]['val_loss']:.4f}; "
                        f"{metadata['seconds']:.1f}s; total models={total_models}",
                        flush=True,
                    )
                    del model
            # Keep a readable partial result if an external job limit interrupts.
            (out / "progress.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )
    print(
        f"Completed {total_models} readouts in {time.monotonic() - started:.1f}s",
        flush=True,
    )
    return report


def write_summary(report, out):
    config = report["probe_config"]
    tiers = list(config["tiers"])
    lines = [
        "# Frozen action-token probes: fixed-step training",
        "",
        f"Linear / MLP-1 / MLP-2 each receive exactly {config['training']['steps']} AdamW updates. Use LAST step; validation is logging only.",
        f"Independent videos from {config['dataset_dir']} with 1–4 objects. Encoder frozen; no image decoder updates.",
        "Objects use initial x/y order throughout the clip. Separate readouts per true object count, target frame and task; no padding in loss.",
        f"Train/val/test videos: {report['split_videos']}. Features: {report['feature_dimension']} dimensions.",
        "",
        "Each cell is test R² (regression) or balanced accuracy (shape); brackets give a video-bootstrap 95% CI.",
        "",
        "| Objects / frame | Target | " + " | ".join(tiers) + " | Train prior |",
        "|---|---|" + "---:|" * (len(tiers) + 1),
    ]

    def fmt(value):
        return "n/a" if value is None else f"{value:.3f}"

    controls, missing = [], set()
    for group, entry in report["groups"].items():
        for name, task in entry["tasks"].items():
            if "skipped" in task:
                missing.add(f"{name}: {task['skipped']}")
                continue
            metric = "balanced_accuracy" if task.get("classification") else "r2"
            cells, null_cells = [], []
            for tier in tiers:
                value = task["probes"][tier]["action"]["test"]
                ci = value["ci95"]
                interval = "" if ci is None else f" [{ci[0]:.3f}, {ci[1]:.3f}]"
                cells.append(fmt(value[metric]) + interval)
                null_cells.append(
                    fmt(task["probes"][tier]["shuffled_labels"]["test"][metric])
                )
            lines.append(
                f"| {group} | {name} | "
                + " | ".join(cells)
                + f" | {fmt(task['train_prior'][metric])} |"
            )
            controls.append(f"| {group} | {name} | " + " | ".join(null_cells) + " |")
    lines += [
        "",
        "## Shuffled-label controls (same architecture and steps)",
        "",
        "| Objects / frame | Target | " + " | ".join(tiers) + " |",
        "|---|---|" + "---:|" * len(tiers),
        *controls,
        "",
        "Train labels are shuffled by whole video within each object count. Validation/test retain true labels. The controls receive exactly the same step budget.",
        "Only train statistics normalize features and regression labels. Shape uses per-object cross-entropy. Regression uses train-scaled MSE.",
        "Intervals are conditional on one trained probe, with no variation over training seeds. R² is not an information percentage.",
        "High scores establish decodability at this probe capacity, not decoder use. Low scores do not establish absence of information.",
        "Appearance tasks use the available exact metadata. Image backgrounds have no single background RGB; multicolor SVGs have no single foreground RGB. Missing labels are skipped per group/task.",
        "Different object counts have different train sample sizes. Per-object tasks also require consistent object binding.",
        "",
        "Skipped targets:",
        "",
        *[f"- {message}" for message in sorted(missing)],
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def plot_report(report, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tiers = list(report["probe_config"]["tiers"])
    frames = sorted({entry["frame"] for entry in report["groups"].values()})
    fig, axes = plt.subplots(
        len(frames), 3, figsize=(16, 4 * len(frames)), squeeze=False
    )
    for row, frame in enumerate(frames):
        entries = sorted(
            (
                v
                for v in report["groups"].values()
                if v["frame"] == frame and "skipped" not in v
            ),
            key=lambda v: v["num_objects"],
        )
        counts = [v["num_objects"] for v in entries]
        for col, name in enumerate(("interval_velocity", "mean_velocity", "shape")):
            ax = axes[row, col]
            metric = "balanced_accuracy" if name == "shape" else "r2"
            for tier in tiers:
                values = [
                    v["tasks"][name]["probes"][tier]["action"]["test"][metric]
                    for v in entries
                ]
                (line,) = ax.plot(counts, values, marker="o", label=tier)
                null_values = [
                    v["tasks"][name]["probes"][tier]["shuffled_labels"]["test"][metric]
                    for v in entries
                ]
                ax.plot(
                    counts,
                    null_values,
                    linestyle=":",
                    alpha=0.5,
                    color=line.get_color(),
                )
            ax.plot(
                counts,
                [v["tasks"][name]["train_prior"][metric] for v in entries],
                "k--",
                linewidth=1,
                label="train prior",
            )
            ax.set(
                xticks=counts,
                xlabel="Number of objects",
                ylabel=metric,
                title=f"Frame {frame}: {name}",
            )
            ax.legend(fontsize=8)
            ax.grid(alpha=0.2)
    fig.suptitle(
        f"Final step {report['probe_config']['training']['steps']}; dotted = shuffled labels"
    )
    fig.tight_layout()
    fig.savefig(out / "scores.png", dpi=160)
    plt.close(fig)

    counts = sorted({entry["num_objects"] for entry in report["groups"].values()})
    shown = sorted({counts[0], counts[-1]})
    fig, axes = plt.subplots(len(shown), 2, figsize=(12, 4 * len(shown)), squeeze=False)
    for row, count in enumerate(shown):
        entry = report["groups"][f"objects_{count}/frame_{frames[-1]}"]
        for col, name in enumerate(("interval_velocity", "shape")):
            if "skipped" in entry or "skipped" in entry["tasks"][name]:
                continue
            ax = axes[row, col]
            for tier in tiers:
                history = entry["tasks"][name]["probes"][tier]["action"]["training"][
                    "history"
                ]
                steps = [h["step"] for h in history]
                (line,) = ax.plot(
                    steps, [h["train_loss"] for h in history], label=f"{tier} train"
                )
                ax.plot(
                    steps,
                    [h["val_loss"] for h in history],
                    "--",
                    color=line.get_color(),
                    label=f"{tier} val",
                )
            ax.set(
                xlabel="Optimizer step",
                ylabel="Cross-entropy" if name == "shape" else "Normalized MSE",
                title=f"N={count}, frame {frames[-1]}, {name}",
            )
            ax.legend(fontsize=8)
            ax.grid(alpha=0.2)
    fig.suptitle("Fixed-step training; validation curves do not select checkpoints")
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "overrides", nargs="*", help="Hydra overrides for configs/config.yaml"
    )
    args = parser.parse_args()
    cfg = load_config(str(ROOT / "configs"), "config", args.overrides)
    p = cfg.probe
    model_cfg = OmegaConf.load(resolve_path(p.model_config)) if p.model_config else cfg
    validate_frame_indices(
        list(p.frame_indices), int(p.source), int(model_cfg.data_generation.num_frames)
    )
    if min(int(p[f"{s}_videos"]) for s in ("train", "val", "test")) < 2:
        raise ValueError("Each split needs at least two independent videos")
    if p.max_objects < 1 or p.batch_size < 1 or p.workers < 0:
        raise ValueError(
            "Require positive max_objects/batch_size, and nonnegative workers"
        )
    if p.seed < 0 or p.bootstrap_repetitions < 0:
        raise ValueError("Require nonnegative seed/bootstrap_repetitions")
    device = torch.device(p.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable; explicitly set probe.device=cpu for a CPU run"
        )
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.manual_seed(int(p.seed))
    checkpoint, out = resolve_path(p.checkpoint), resolve_path(p.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    selected = select_splits(
        resolve_path(p.dataset_dir),
        int(p.train_videos),
        int(p.val_videos),
        int(p.test_videos),
        int(p.seed),
    )
    shape_classes = dataset_shape_classes(
        resolve_path(p.dataset_dir), model_cfg.data_generation.shape_types
    )
    signature, provenance = make_signature(
        cfg, model_cfg, checkpoint, selected, shape_classes
    )
    (out / "selected_videos.json").write_text(
        json.dumps(
            {k: [str(v) for v in values] for k, values in selected.items()}, indent=2
        )
        + "\n"
    )
    print(
        f"Frozen checkpoint: {checkpoint}\nIndependent-video probe; device={device}; output={out}",
        flush=True,
    )
    encoder = None
    splits = {}
    for split in ("train", "val", "test"):
        cached = (out / f"features_{split}.npz").exists() and p.reuse_features
        if not cached and encoder is None:
            encoder = load_encoder(model_cfg, checkpoint, device)
        splits[split] = extract_split(
            cfg,
            model_cfg,
            encoder,
            split,
            selected[split],
            device,
            out,
            signature,
            shape_classes,
        )
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if set(splits[a]["trajectory_hashes"]) & set(splits[b]["trajectory_hashes"]):
            raise RuntimeError(
                f"Duplicate motion across {a}/{b}: refusing a leaky probe split"
            )
    if encoder is not None:
        del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    report = {
        "signature": signature,
        "provenance": provenance,
        "probe_config": OmegaConf.to_container(p, resolve=True),
        "shape_classes": shape_classes,
        "split_videos": {k: len(v["z"]) for k, v in splits.items()},
        "feature_dimension": int(splits["train"]["z"].shape[-1]),
        "training_code_sha256": {
            name: file_hash(ROOT / name)
            for name in ("src/eval/probe_training.py", "src/eval/linear_probe.py")
        },
        "groups": evaluate(cfg, splits, out, signature),
    }
    (out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    write_summary(report, out)
    plot_report(report, out)
    print(
        f"Saved {out / 'summary.md'}, report.json, scores.png, training_curves.png, checkpoints/ and feature caches",
        flush=True,
    )


if __name__ == "__main__":
    main()
