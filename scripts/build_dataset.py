"""Parallel dataset builder — generates train/test/eval splits as PNG frames + metadata JSON."""

import sys
import argparse
from pathlib import Path
from multiprocessing import Pool, Manager

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from tqdm import tqdm

from src.utils import load_config
from src.data.generator import VideoGenerator


def _generate_chunk(args: tuple) -> int:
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


def build_split(
    cfg,
    name: str,
    num_videos: int,
    base_seed: int,
    workers: int,
    output_dir: Path,
    desc: str,
):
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
        with tqdm(total=num_videos, desc=desc, unit="vid") as pbar:
            result = pool.map_async(_generate_chunk, tasks)
            last = 0
            while not result.ready():
                result.wait(timeout=0.1)
                current = counter.value
                pbar.update(current - last)
                last = current
            pbar.update(counter.value - last)

    return sum(result.get())


def main():
    parser = argparse.ArgumentParser(description="Build dataset in parallel")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config(args.config)
    output_dir = Path(cfg.data.get("output_dir", "data/dataset"))
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = {
        "train": cfg.data.num_train_videos,
        "test": cfg.data.num_test_videos,
        "validate": cfg.data.num_validate_videos,
    }
    seed_offsets = {"train": 0, "test": 654321, "validate": 987654}

    total = 0
    for name, num in splits.items():
        total += build_split(
            cfg,
            name,
            num,
            args.seed + seed_offsets[name],
            args.workers,
            output_dir,
            f"  {name:8s} ",
        )
    print(f"Done: {total} videos in {output_dir}")


if __name__ == "__main__":
    main()
