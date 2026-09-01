import sys
from pathlib import Path
from multiprocessing import Pool, Manager
from typing import Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

import hydra
import numpy as np
from omegaconf import DictConfig
from tqdm import tqdm

from src.data.generator import VideoGenerator


def _generate_chunk(args: Tuple) -> int:
    chunk_id, start_id, end_id, seed, cfg, output_dir, counter, lock = args
    np.random.seed(seed)
    import random

    random.seed(seed)
    gen = VideoGenerator(cfg)
    count = 0
    for video_id in range(start_id, end_id):
        gen.save_video(output_dir, video_id)
        count += 1
        with lock:
            counter.value += 1
    return count


def _generate_validate_chunk(args: Tuple) -> int:
    chunk_id, start_id, end_id, seed, cfg, output_dir, num_variants, counter, lock = (
        args
    )
    np.random.seed(seed)
    import random

    random.seed(seed)
    gen = VideoGenerator(cfg)
    count = 0
    for traj_id in range(start_id, end_id):
        videos = gen.generate_video_variants(num_variants)
        traj_dir = Path(output_dir) / f"{traj_id:07d}"
        for vi, video in enumerate(videos):
            var_dir = traj_dir / f"variant_{vi:02d}"
            var_dir.mkdir(parents=True, exist_ok=True)
            frames = video["frames"]
            meta = video["meta"]
            T = frames.shape[0]
            for t in range(T):
                from PIL import Image

                img = (frames[t].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                Image.fromarray(img).save(var_dir / f"frame_{t:02d}.png")
            import json

            meta["frames"] = [
                {
                    "file_path": f"frame_{t:02d}.png",
                    "w": cfg.image_size,
                    "h": cfg.image_size,
                }
                for t in range(T)
            ]
            with open(var_dir / "meta.json", "w") as f:
                json.dump(meta, f, indent=2)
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
    manager = Manager()
    counter = manager.Value("i", 0)
    lock = manager.Lock()
    tasks = []
    for rank in range(workers_):
        start = rank * chunk_size
        end = start + chunk_size if rank < workers_ - 1 else num_videos
        tasks.append(
            (rank, start, end, base_seed + rank, cfg, str(split_dir), counter, lock)
        )
    with Pool(processes=workers_) as pool:
        result = pool.map_async(_generate_chunk, tasks)
        with tqdm(total=num_videos, desc=desc, unit="vid") as pbar:
            last = 0
            while not result.ready():
                result.wait(timeout=0.1)
                current = counter.value
                pbar.update(current - last)
                last = current
            pbar.update(counter.value - last)
    return sum(result.get())


def build_validate_split(
    cfg, name, num_trajectories, base_seed, workers, output_dir, num_variants, desc
):
    if num_trajectories == 0:
        return 0
    split_dir = output_dir / name
    split_dir.mkdir(parents=True, exist_ok=True)
    workers_ = min(workers, num_trajectories)
    chunk_size = num_trajectories // workers_
    manager = Manager()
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
                base_seed + rank,
                cfg,
                str(split_dir),
                num_variants,
                counter,
                lock,
            )
        )
    with Pool(processes=workers_) as pool:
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
    return sum(result.get())


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    project_root = Path(__file__).parent.parent
    output_dir = project_root / cfg.data_generation.get("output_dir", "dataset")
    output_dir.mkdir(parents=True, exist_ok=True)
    multi_output_dir = project_root / cfg.data_generation.get("multi_output_dir", "dataset_multi")
    multi_output_dir.mkdir(parents=True, exist_ok=True)
    workers = cfg.data_generation.workers
    d = cfg.data_generation

    total = 0
    # train / test: one video per trajectory
    for name in ["train", "test"]:
        total += build_validate_split(  # build_split
            cfg,
            name,
            d[f"num_{name}_trajectories"],
            cfg.seed + {"train": 0, "test": 654321}[name],
            workers,
            multi_output_dir,
            d.get(f"num_{name}_variants"),
            f"  {name:8s} ",
        )

        total += build_split(
            cfg,
            name,
            d[f"num_{name}_videos"],
            cfg.seed + {"train": 987654321, "test": 7654321}[name],
            workers,
            output_dir,
            f"  {name:8s} ",
        )

    nv = d.get("num_validate_variants", 1)
    nvt = d.get("num_validate_trajectories", 0)
    print(
        f"Done: {total} trajectories ({nvt} validate × {nv} variants) in {output_dir}"
    )


if __name__ == "__main__":
    main()
