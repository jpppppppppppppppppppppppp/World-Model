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
