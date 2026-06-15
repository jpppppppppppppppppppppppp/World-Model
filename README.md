# WorldModel

Action-Conditioned World Model for Visual Content Generation.

**Core idea**: Instead of predicting pixel changes directly (frame₀ → frame₁), learn a low-dimensional *Action* representation — the *cause* of change — and use it to generate future frames. The Action is object-agnostic and transferable (e.g., "falling" learned on circles should apply to squares).

Inspired by [XFactor](https://arxiv.org/abs/2510.13063).

## Setup

```bash
conda create -n worldmodel python=3.12
conda activate worldmodel
pip install -e .
```

## Usage

**Visualize samples:**

```bash
python scripts/visualize.py [num_videos] [seed]
```

**Build dataset:**

```bash
python scripts/build_dataset.py --workers 16
```

**Check model parameters:**

```bash
python scripts/train_test.py
```
