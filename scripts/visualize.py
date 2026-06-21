"""Visualize generated videos as GIFs with masks applied."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from src.utils import load_config
from src.utils.masking import MaskGenerator
from src.data.generator import VideoGenerator


def save_video_gif(
    video: dict, path: str | Path, mask_gen: MaskGenerator | None = None, fps: int = 3
):
    frames = video["frames"]  # (T, 3, H, W)
    T = frames.shape[0]
    num_obj = video["meta"]["num_objects"]
    shapes = [o["shape"] for o in video["meta"]["objects"]]

    if mask_gen is not None:
        mask_a, mask_b = mask_gen.generate()
        frames_a = frames * mask_a
        frames_b = frames * mask_b
        n_cols = 3
        all_frames = [frames, frames_a, frames_b]
        titles = [f"Full ({num_obj} obj: {','.join(shapes)})", "Mask A", "Mask B"]
    else:
        n_cols = 1
        all_frames = [frames]
        titles = [f"{num_obj} obj: {','.join(shapes)}"]

    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4))
    if n_cols == 1:
        axes = [axes]
    imgs = [None] * n_cols

    def init():
        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])
        for ax, t in zip(axes, titles):
            ax.set_title(t, fontsize=9)
        return []

    def animate(t):
        for i, f in enumerate(all_frames):
            if imgs[i] is None:
                imgs[i] = axes[i].imshow(f[t].permute(1, 2, 0).numpy())
            else:
                imgs[i].set_data(f[t].permute(1, 2, 0).numpy())
        return []

    ani = animation.FuncAnimation(fig, animate, init_func=init, frames=T, blit=False)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ani.save(str(path), writer="pillow", fps=fps, dpi=80)
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    cfg = load_config()
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42

    import numpy as np
    import random

    np.random.seed(seed)
    random.seed(seed)

    gen = VideoGenerator(cfg)
    mask_gen = MaskGenerator(cfg)

    out_dir = Path("videos")
    out_dir.mkdir(parents=True, exist_ok=True)

    for i in range(n):
        video = gen.generate_video()
        save_video_gif(video, out_dir / f"video_{i:02d}.gif", mask_gen=mask_gen)
