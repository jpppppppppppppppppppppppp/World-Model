# WorldModel

Action-Conditioned World Model for Visual Content Generation.

**Core idea**: Instead of predicting pixel changes directly (frame₀ → frame₁), learn a low-dimensional *Action* representation — the *cause* of change — and use it to generate future frames. The Action is object-agnostic and transferable (e.g., "falling" learned on circles should apply to squares).

Inspired by [XFactor](https://arxiv.org/abs/2510.13063).

## Setup

```bash
# Install uv (only once per machine)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create environment with Python 3.12
uv venv --python 3.12

# Install dependencies
uv sync                    # data pipeline
uv sync --extra all        # + training
```

## Usage

**Build dataset:**

The generator supports nine parametric motion families, geometric shapes, SVG
assets/text, and static image backgrounds. Settings stay in `configs/config.yaml`;
new data goes to `dataset_rich/` and `dataset_multi_rich/`. SVG shapes now use
[Tabler Filled assets](assets/tabler_filled/README.md): 1,054 original icons with
843 train / 211 held-out test assets, independently sampled foreground colors,
and per-object asset IDs and semantic categories. See the asset guide for
configuration, provenance and previews. Existing datasets are preserved by default.

Text shapes use [564 outlined character SVGs](assets/characters_diverse/README.md): all
94 visible ASCII characters in six distinct designs, including handwritten,
pixel, Gothic and sketched lettering. These render
without installed fonts and retain character/font labels in object metadata.

Backgrounds use a [multi-source image pool](assets/backgrounds/README.md) from
Wikimedia Commons, Poly Haven environments and ambientCG color textures. Original
source assets are split between train and test, with all views of one panorama
kept together. The default mixture is 80% images, 10% procedural patterns and
10% solid colors. Cropping, flipping, brightness, contrast, saturation and blur
are sampled once per video; paired variants keep their exact shared motion.
The downloaded assets and their source/license records live in `assets/backgrounds/`.

```bash
python scripts/build_dataset.py
```

Inspect the updated backgrounds with:

```bash
python scripts/preview_synthetic.py --image-backgrounds --split test --output-dir tmp/background_preview
```

**Visualize samples:**

```bash
python scripts/visualize.py [num_videos] [seed]
```

**Probe frozen action tokens (single GPU, independent videos):**

```bash
uv run --no-sync python scripts/linear_probe.py
```

Settings live in the `probe` section of `configs/config.yaml`. This trains Linear,
one-hidden-layer MLP and two-hidden-layer MLP motion/appearance readouts on
independent videos from `probe.dataset_dir`, including multi-object scenes. All readouts
use exactly `probe.training.steps` AdamW updates and evaluate the last step on
disjoint test videos; validation only logs loss. The encoder stays frozen.
See [the probe protocol](docs/action_probe.md) for labels, baselines and outputs.

**Check model parameters:**

```bash
python scripts/train_test.py
```

**Train with Accelerate:**

Install the project training environment (Accelerate 1.14.0, PyTorch 2.11.0 /
CUDA 13.0, and the perceptual-loss dependencies):

```bash
uv sync --extra all
```

On ARM, the installed `nvidia-cusparselt-cu13==0.8.0` wheel reports a
`manylinux2014_sbsa` internal tag although its library is an aarch64 ELF binary.
This can produce a platform warning from `uv pip check`. The Slurm script syncs
the environment once before launching; `--no-sync` avoids reinstalling this
package in each worker. The CUDA training checks below were run with this library.

Single node, single GPU:

```bash
uv run --no-sync accelerate launch \
  --config_file configs/accelerate_single.yaml \
  --num_cpu_threads_per_process=1 src/train/launch.py
```

A short test with separate outputs:

```bash
uv run --no-sync accelerate launch \
  --config_file configs/accelerate_single.yaml \
  --num_cpu_threads_per_process=1 src/train/launch.py \
  logging_dir=tmp/accelerate-smoke max_epochs=2 \
  limit_train_batches=10 limit_val_batches=2
```

On the configured Slurm cluster, run from the repository root:

```bash
mkdir -p tmp
sbatch train.slurm          # four nodes, one GPU per node
sbatch -N 1 train.slurm     # one node, one GPU
```

The Slurm script launches Accelerate on each node with the node's machine rank,
master address, and total process count. It limits CPU library threads and retains
NCCL timeout diagnostics. Configuration is stored in the repository; no interactive
`accelerate config` is needed. Training precision is controlled by
`optim.amp.enabled` and `optim.amp.amp_dtype` in `configs/config.yaml` (BF16 by
default). Accelerate owns process initialization, model/optimizer preparation,
autocast, backward, and gradient scaling. Multi-GPU execution still uses DDP/NCCL;
changing the framework alone does not establish that a previous NCCL hang is fixed.

The custom dynamic loader already shards data by rank, so it is intentionally
not passed through `Accelerator.prepare` a second time. Eight spawned workers per
rank prefetch one batch each, with a 120-second loading timeout. `accum_steps`
splits a loader batch into microbatches; Accelerate defers gradient synchronization
until the final microbatch. Uneven chunks retain every sample and are weighted by
sample count. No additional across-batch loss division is applied.

Training automatically resumes from `checkpoint.pt` in the configured checkpoint
directory. Existing checkpoints, including those with only `prev_epoch`, remain
supported. Model weights are saved unwrapped, with optimizer state and an AMP
scaler only when used (FP16). BF16 does not require a scaler. To explicitly resume
into a separate output directory:

```bash
sbatch train.slurm logging_dir=logs_resumed \
  checkpoint.resume_checkpoint_path=logs_explicit_transfer/exp001/ckpts/checkpoint.pt
```

Inspect `tmp/worldmodel-<job>.err`, per-process output under
`tmp/accelerate-<job>/` for multi-node jobs, and `log.txt` / `log_<rank>.txt` in the
logging directory. Single-node Slurm output is in the job's `.out` / `.err` files.
A batch taking over 300 seconds produces Python thread stacks in stderr. NCCL
traces use the prefix `tmp/nccl-<job>-rank-`. If any node fails, Slurm stops its peers.

Run the regression checks with:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:src/train:. \
  uv run --extra all python -m unittest tests.test_training_stability -v
```
