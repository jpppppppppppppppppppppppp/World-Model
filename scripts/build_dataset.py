import json
import sys
from pathlib import Path
from multiprocessing import get_context
from typing import Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from src.data.generator import VideoGenerator, save_generated_video
from src.data.appearance import AppearanceSampler
from src.data.backgrounds import BackgroundSampler

MANIFEST_NAME = "manifest.json"
MANIFEST_SCHEMA = "worldmodel.synthetic_dataset"
MANIFEST_VERSION = 1
MP = get_context("spawn")


def _generation_info(cfg, split):
    appearances = AppearanceSampler(cfg, split=split)
    return {
        "shape_classes": list(cfg.data_generation.shape_types),
        "svg_inventory": appearances.svg_inventory(),
        "text_inventory": appearances.text_inventory(),
        "background_inventory": BackgroundSampler(cfg, split=split).image_inventory(),
        "generation": {
            "seed": int(cfg.seed),
            "config": OmegaConf.to_container(cfg.data_generation, resolve=True),
        },
    }


def _seed_sample(base_seed, sample_id):
    """One RNG seed per video/trajectory, independent of multiprocessing chunks."""
    import random

    seeds = np.random.SeedSequence([int(base_seed), int(sample_id)]).generate_state(2)
    np.random.seed(int(seeds[0]))
    random.seed(int(seeds[1]))


def _frame_files(num_frames: int) -> list[str]:
    return [f"frame_{frame_id:02d}.png" for frame_id in range(num_frames)]


def _write_manifest(split_dir: Path, payload: dict) -> None:
    """Atomically publish a completed split-level dataset index."""
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "version": MANIFEST_VERSION,
        **payload,
    }
    output_path = split_dir / MANIFEST_NAME
    temporary_path = split_dir / f".{MANIFEST_NAME}.tmp"
    with open(temporary_path, "w") as f:
        json.dump(manifest, f, separators=(",", ":"))
    temporary_path.replace(output_path)


def _write_single_manifest(
    split_dir: Path, split: str, num_videos: int, cfg: DictConfig
) -> None:
    _write_manifest(
        split_dir,
        {
            "layout": "single",
            "split": split,
            "image_size": [cfg.image_size, cfg.image_size],
            "frame_files": _frame_files(cfg.data_generation.num_frames),
            "sequences": [f"{video_id:07d}" for video_id in range(num_videos)],
            **_generation_info(cfg, split),
        },
    )


def _write_transfer_manifest(
    split_dir: Path,
    split: str,
    num_trajectories: int,
    num_variants: int,
    cfg: DictConfig,
) -> None:
    _write_manifest(
        split_dir,
        {
            "layout": "trajectory_variants",
            "split": split,
            "image_size": [cfg.image_size, cfg.image_size],
            "frame_files": _frame_files(cfg.data_generation.num_frames),
            "trajectories": [
                f"{trajectory_id:07d}" for trajectory_id in range(num_trajectories)
            ],
            "variants": [
                f"variant_{variant_id:02d}" for variant_id in range(num_variants)
            ],
            **_generation_info(cfg, split),
        },
    )


def _generate_chunk(args: Tuple) -> int:
    chunk_id, start_id, end_id, seed, cfg, split, output_dir, counter, lock = args
    import torch

    torch.set_num_threads(1)
    gen = VideoGenerator(cfg, split=split)
    count = 0
    for video_id in range(start_id, end_id):
        _seed_sample(seed, video_id)
        gen.save_video(output_dir, video_id)
        count += 1
        with lock:
            counter.value += 1
    return count


def _generate_validate_chunk(args: Tuple) -> int:
    (
        chunk_id,
        start_id,
        end_id,
        seed,
        cfg,
        split,
        output_dir,
        num_variants,
        counter,
        lock,
    ) = args
    import torch

    torch.set_num_threads(1)
    gen = VideoGenerator(cfg, split=split)
    count = 0
    for traj_id in range(start_id, end_id):
        _seed_sample(seed, traj_id)
        videos = gen.generate_video_variants(num_variants)
        traj_dir = Path(output_dir) / f"{traj_id:07d}"
        for vi, video in enumerate(videos):
            var_dir = traj_dir / f"variant_{vi:02d}"
            save_generated_video(video, var_dir)
        count += 1
        with lock:
            counter.value += 1
    return count


def build_split(cfg, name, num_videos, base_seed, workers, output_dir, desc):
    if num_videos == 0:
        return 0
    split_dir = output_dir / name
    split_dir.mkdir(parents=True, exist_ok=True)
    workers_ = min(workers, num_videos)
    chunk_size = num_videos // workers_
    manager = MP.Manager()
    counter = manager.Value("i", 0)
    lock = manager.Lock()
    tasks = []
    for rank in range(workers_):
        start = rank * chunk_size
        end = start + chunk_size if rank < workers_ - 1 else num_videos
        tasks.append(
            (rank, start, end, base_seed, cfg, name, str(split_dir), counter, lock)
        )
    with MP.Pool(processes=workers_) as pool:
        result = pool.map_async(_generate_chunk, tasks)
        with tqdm(total=num_videos, desc=desc, unit="vid") as pbar:
            last = 0
            while not result.ready():
                result.wait(timeout=0.1)
                current = counter.value
                pbar.update(current - last)
                last = current
            pbar.update(counter.value - last)
    generated = sum(result.get())
    _write_single_manifest(split_dir, name, generated, cfg)
    manager.shutdown()
    return generated


def build_validate_split(
    cfg, name, num_trajectories, base_seed, workers, output_dir, num_variants, desc
):
    if num_trajectories == 0:
        return 0
    split_dir = output_dir / name
    split_dir.mkdir(parents=True, exist_ok=True)
    workers_ = min(workers, num_trajectories)
    chunk_size = num_trajectories // workers_
    manager = MP.Manager()
    counter = manager.Value("i", 0)
    lock = manager.Lock()
    tasks = []
    for rank in range(workers_):
        start = rank * chunk_size
        end = start + chunk_size if rank < workers_ - 1 else num_trajectories
        tasks.append(
            (
                rank,
                start,
                end,
                base_seed,
                cfg,
                name,
                str(split_dir),
                num_variants,
                counter,
                lock,
            )
        )
    with MP.Pool(processes=workers_) as pool:
        result = pool.map_async(_generate_validate_chunk, tasks)
        # total_vids = num_trajectories * num_variants
        with tqdm(total=num_trajectories, desc=desc, unit="traj") as pbar:
            last = 0
            while not result.ready():
                result.wait(timeout=0.1)
                current = counter.value
                pbar.update(current - last)
                last = current
            pbar.update(counter.value - last)
    generated = sum(result.get())
    _write_transfer_manifest(split_dir, name, generated, num_variants, cfg)
    manager.shutdown()
    return generated


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    project_root = Path(__file__).parent.parent
    output_dir = project_root / cfg.data_generation.get("output_dir", "dataset")
    multi_output_dir = project_root / cfg.data_generation.get(
        "multi_output_dir", "dataset_multi"
    )
    workers = int(cfg.data_generation.workers)
    d = cfg.data_generation
    if workers < 1:
        raise ValueError("data_generation.workers must be positive")
    if output_dir.resolve() == multi_output_dir.resolve():
        raise ValueError(
            "Independent and paired datasets need different output directories"
        )
    for name in ("train", "test"):
        if min(int(d[f"num_{name}_videos"]), int(d[f"num_{name}_trajectories"])) < 0:
            raise ValueError("Dataset sizes must be nonnegative")
        if d[f"num_{name}_trajectories"] and d[f"num_{name}_variants"] < 2:
            raise ValueError("Paired data requires at least two variants")
        for root, count in (
            (output_dir, d[f"num_{name}_videos"]),
            (multi_output_dir, d[f"num_{name}_trajectories"]),
        ):
            directory = root / name
            if (
                count
                and directory.is_dir()
                and any(directory.iterdir())
                and not d.get("overwrite", False)
            ):
                raise FileExistsError(
                    f"Dataset split already contains files: {directory}; choose a new directory or explicitly set data_generation.overwrite=true"
                )
    for name in ("train", "test"):
        # Validate split-specific asset inventories before spawning.
        VideoGenerator(cfg, split=name)

    single_total = 0
    transfer_trajectory_total = 0
    transfer_video_total = 0
    for name in ["train", "test"]:
        num_trajectories = d[f"num_{name}_trajectories"]
        num_variants = d[f"num_{name}_variants"]
        transfer_trajectory_total += build_validate_split(
            cfg,
            name,
            num_trajectories,
            cfg.seed + {"train": 0, "test": 654321}[name],
            workers,
            multi_output_dir,
            num_variants,
            f"  {name:8s} ",
        )
        transfer_video_total += num_trajectories * num_variants

        single_total += build_split(
            cfg,
            name,
            d[f"num_{name}_videos"],
            cfg.seed + {"train": 987654321, "test": 7654321}[name],
            workers,
            output_dir,
            f"  {name:8s} ",
        )

    print(
        f"Done: {single_total} single videos in {output_dir}; "
        f"{transfer_trajectory_total} transfer trajectories / "
        f"{transfer_video_total} variants in {multi_output_dir}"
    )


if __name__ == "__main__":
    main()
