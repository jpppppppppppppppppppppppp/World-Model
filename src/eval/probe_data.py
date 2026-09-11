"""Unpaired PNG videos and multi-object labels for frozen linear probes."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


TASKS = {
    "position": {"family": "motion", "units": "pixels", "per_object": True, "width": 2},
    "displacement": {
        "family": "motion",
        "units": "pixels",
        "per_object": True,
        "width": 2,
    },
    "interval_velocity": {
        "family": "motion",
        "units": "pixels/frame",
        "per_object": True,
        "width": 2,
    },
    "shape": {
        "family": "appearance",
        "units": "class",
        "per_object": True,
        "classification": True,
    },
    "foreground_rgb": {
        "family": "appearance",
        "units": "RGB [0,1]",
        "per_object": True,
        "width": 3,
    },
    "background_rgb": {
        "family": "appearance",
        "units": "RGB [0,1]",
        "per_object": False,
        "width": 3,
    },
    "area": {
        "family": "appearance",
        "units": "pixels squared",
        "per_object": True,
        "width": 1,
    },
    # Order-independent readouts complement the fixed-slot probes above.
    "mean_position": {
        "family": "motion",
        "units": "pixels",
        "per_object": False,
        "width": 2,
    },
    "mean_velocity": {
        "family": "motion",
        "units": "pixels/frame",
        "per_object": False,
        "width": 2,
    },
    "shape_counts": {
        "family": "appearance",
        "units": "objects/class",
        "per_object": False,
    },
}


def rgb_color(value):
    if not isinstance(value, str) or len(value) != 7 or value[0] != "#":
        raise ValueError(f"Expected #RRGGBB metadata, got {value!r}")
    return np.array(
        [int(value[i : i + 2], 16) / 255 for i in (1, 3, 5)], dtype=np.float32
    )


def validate_frame_indices(indices, source, num_frames):
    if not 1 <= source < len(indices):
        raise ValueError(
            "probe.source must leave at least one context and target frame"
        )
    if any(not isinstance(i, int) for i in indices):
        raise ValueError("Frame indices must be integers")
    if indices != sorted(set(indices)) or indices[0] < 0 or indices[-1] >= num_frames:
        raise ValueError(
            "Frame indices must be strictly increasing and inside the video"
        )


def labels_from_metadata(meta, indices, source, shape_types, max_objects):
    """Initial x/y order is fixed over time, including when objects cross.

    Metadata object enumeration and color are never used to decide slots.
    Padding is only for storage; evaluation slices to N before fitting a head.
    Missing appearance labels are NaN and skipped, never inferred from pixels.
    """
    objects = meta["objects"]
    count = len(objects)
    if count != meta["num_objects"] or not 1 <= count <= max_objects:
        raise ValueError(f"Invalid object count {count}; expected 1..{max_objects}")
    if len({len(o["xs"]) for o in objects} | {len(o["ys"]) for o in objects}) != 1:
        raise ValueError("Object trajectories have inconsistent lengths")
    validate_frame_indices(indices, source, len(objects[0]["xs"]))
    order = sorted(
        range(count),
        key=lambda i: (objects[i]["xs"][indices[0]], objects[i]["ys"][indices[0]]),
    )
    objects = [objects[i] for i in order]
    target, previous = np.array(indices[source:]), np.array(indices[source - 1 : -1])
    xy = np.array([list(zip(o["xs"], o["ys"])) for o in objects], dtype=np.float32)
    position = xy[:, target].transpose(1, 0, 2)
    displacement = position - xy[:, indices[source - 1]][None]
    velocity = (position - xy[:, previous].transpose(1, 0, 2)) / (target - previous)[
        :, None, None
    ]
    shape = np.eye(len(shape_types), dtype=np.float32)[
        [shape_types.index(o["shape"]) for o in objects]
    ]
    shape = np.repeat(shape[None], len(target), axis=0)
    fg = np.array(
        [rgb_color(o["fg_color"]) if "fg_color" in o else [np.nan] * 3 for o in objects]
    )
    area = np.array([[o.get("area", np.nan)] for o in objects])
    bg = rgb_color(meta["bg_color"]) if "bg_color" in meta else np.full(3, np.nan)
    raw = {
        "position": position,
        "displacement": displacement,
        "interval_velocity": velocity,
        "shape": shape,
        "foreground_rgb": np.repeat(fg[None], len(target), axis=0),
        "area": np.repeat(area[None], len(target), axis=0),
        "background_rgb": np.tile(bg, (len(target), 1)),
        "mean_position": position.mean(1),
        "mean_velocity": velocity.mean(1),
        "shape_counts": shape.sum(1),
    }
    result = {}
    for name, value in raw.items():
        if TASKS[name]["per_object"]:
            padded = np.zeros(
                (len(target), max_objects, value.shape[-1]), dtype=np.float32
            )
            padded[:, :count] = value
            value = padded.reshape(len(target), -1)
        result[name] = value.astype(np.float32)
    # Sort tracks by their complete coordinates so the duplicate-scene check
    # does not depend on metadata object order or appearance.
    tracks = sorted(
        np.array([o["xs"], o["ys"]], dtype=np.float64).tobytes() for o in objects
    )
    digest = hashlib.sha256(b"".join(tracks)).hexdigest()
    return result, count, digest


def list_videos(directory):
    directory = Path(directory)
    manifest = directory / "manifest.json"
    if manifest.is_file():
        data = json.loads(manifest.read_text())
        if data.get("layout") != "single":
            raise ValueError(
                f"Probe requires independent videos (layout=single), not paired variants: {manifest}"
            )
        names = data["sequences"]
    else:
        names = sorted(
            p.name for p in directory.iterdir() if (p / "meta.json").is_file()
        )
    return [directory / name for name in names]


def select_splits(dataset_dir, train_size, val_size, test_size, seed):
    directory = Path(dataset_dir)
    train = list_videos(directory / "train")
    test = list_videos(directory / "test")
    if train_size + val_size > len(train) or test_size > len(test):
        raise ValueError(
            "Requested probe split sizes exceed available independent videos"
        )
    rng = np.random.default_rng(seed)
    train_order = rng.permutation(len(train))
    test_order = rng.permutation(len(test))
    return {
        "train": [train[i] for i in train_order[:train_size]],
        "val": [train[i] for i in train_order[train_size : train_size + val_size]],
        "test": [test[i] for i in test_order[:test_size]],
    }


def read_video(task):
    """CPU worker: one independent video, with all of its moving objects."""
    path, indices, source, shape_types, max_objects, image_size = task
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    labels, count, digest = labels_from_metadata(
        meta, indices, source, shape_types, max_objects
    )
    frames = []
    for index in indices:
        info = meta["frames"][index]
        name = info if isinstance(info, str) else info["file_path"]
        with Image.open(path / name) as image:
            if image.size != (image_size, image_size):
                raise ValueError(
                    "Probe images must match checkpoint image_size; labels are in original pixels"
                )
            frames.append(np.asarray(image.convert("RGB")).transpose(2, 0, 1))
    return np.stack(frames), labels, count, digest
