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


def build_split(
    cfg: DictConfig,
    name: str,
    num_videos: int,
    base_seed: int,
    workers: int,
    output_dir: Path,
    desc: str,
):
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


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    project_root = Path(__file__).parent.parent
    output_dir = project_root / cfg.data_generation.get("output_dir", "data/dataset")
    output_dir.mkdir(parents=True, exist_ok=True)
    workers = cfg.data_generation.workers
    splits = {
        "train": cfg.data_generation.num_train_videos,
        "test": cfg.data_generation.num_test_videos,
        "validate": cfg.data_generation.num_validate_videos,
    }
    seed_offsets = {"train": 0, "test": 654321, "validate": 987654}

    total = 0
    for name, num in splits.items():
        total += build_split(
            cfg,
            name,
            num,
            cfg.seed + seed_offsets[name],
            workers,
            output_dir,
            f"  {name:8s} ",
        )
    print(f"Done: {total} videos in {output_dir}")


if __name__ == "__main__":
    main()
