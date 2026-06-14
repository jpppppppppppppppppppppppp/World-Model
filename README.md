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

## Project Structure

```
worldmodel/
├── configs/config.yaml    # OmegaConf configuration
├── utils/
│   ├── config.py          # Config loading
│   └── masking.py         # Patch-level mask generation (dataloader)
├── data/
│   ├── generator.py       # Video generation (clean frames)
│   └── svg_renderer.py    # SVG-based shape rendering
└── scripts/visualize.py   # Generate GIF previews
```

## Usage

Visualize:

```bash
python scripts/visualize.py [num_videos] [seed]
```
