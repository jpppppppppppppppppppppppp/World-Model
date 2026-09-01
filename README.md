# WorldModel

Action-Conditioned World Model for Visual Content Generation.

**Core idea**: Instead of predicting pixel changes directly (frame₀ → frame₁), learn a low-dimensional *Action* representation — the *cause* of change — and use it to generate future frames. The Action is object-agnostic and transferable (e.g., "falling" learned on circles should apply to squares).

Inspired by [XFactor](https://arxiv.org/abs/2510.13063).

## Setup

```bash
conda create -n worldmodel python=3.12
conda activate worldmodel
pip install uv

uv pip install -e .             # data pipeline
uv pip install -e ".[all]"      # + training
```

## Usage

**Build dataset:**

```bash
python scripts/build_dataset.py
```

**Visualize samples:**

```bash
python scripts/visualize.py [num_videos] [seed]
```

**Check model parameters:**

```bash
python scripts/train_test.py
```

**Train:**

```bash
torchrun --nproc_per_node=4 src/train/launch.py
```
