"""Parameterized translation trajectories, independent of object appearance."""

import math

import numpy as np


FAMILIES = (
    "parabola",
    "linear",
    "circle",
    "ellipse",
    "sine",
    "lissajous",
    "bezier",
    "spiral",
    "bounce",
)


def weighted_choice(weights):
    keys = list(weights)
    values = np.asarray([weights[k] for k in keys], dtype=float)
    if (
        not len(keys)
        or not np.isfinite(values).all()
        or (values < 0).any()
        or values.sum() <= 0
    ):
        raise ValueError(
            "Sampling weights must be finite, nonnegative, and have positive sum"
        )
    return keys[int(np.random.choice(len(keys), p=values / values.sum()))]


def _curve(family, u, p):
    if family == "linear":
        return np.column_stack((u, np.zeros_like(u)))
    if family in ("circle", "ellipse"):
        phase = p["phase"] + 2 * math.pi * p["turns"] * u
        return np.column_stack((np.cos(phase), p["aspect"] * np.sin(phase)))
    if family == "sine":
        return np.column_stack(
            (u, p["amplitude"] * np.sin(2 * math.pi * p["cycles"] * u + p["phase"]))
        )
    if family == "lissajous":
        return np.column_stack(
            (
                np.sin(2 * math.pi * p["a"] * u + p["phase"]),
                np.sin(2 * math.pi * p["b"] * u),
            )
        )
    if family == "bezier":
        c = np.asarray(p["control_points"])
        v = u[:, None]
        return (
            (1 - v) ** 3 * c[0]
            + 3 * (1 - v) ** 2 * v * c[1]
            + 3 * (1 - v) * v**2 * c[2]
            + v**3 * c[3]
        )
    if family == "spiral":
        phase = p["phase"] + 2 * math.pi * p["turns"] * u
        radius = p["r0"] + (p["r1"] - p["r0"]) * u
        return np.column_stack((radius * np.cos(phase), radius * np.sin(phase)))
    if family == "bounce":
        # Triangle-wave reflection in a local rectangle, without clipping.
        coordinates = (
            np.asarray(p["start"])[None] + u[:, None] * np.asarray(p["velocity"])[None]
        )
        return 1 - np.abs(np.mod(coordinates, 2) - 1)
    raise ValueError(f"Unknown trajectory family: {family}")


def evaluate_trajectory(motion, times=None):
    """Reconstruct positions at original-frame times from saved parameters."""
    t = np.asarray(motion["times"] if times is None else times, dtype=np.float64)
    p = motion["parameters"]
    if motion["family"] == "parabola":
        return np.column_stack(
            (p["x0"] + p["vx"] * t, p["y0"] + p["vy"] * t + 0.5 * p["g"] * t * t)
        )
    u = (t / motion["duration_frames"]) ** motion["time_exponent"]
    raw = _curve(motion["family"], u, p)
    transform = motion["transform"]
    angle = transform["rotation_radians"]
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    return raw @ rotation.T * transform["scale"] + np.asarray(transform["translation"])


class TrajectorySampler:
    def __init__(self, cfg):
        self.cfg = cfg
        self.data = cfg.data_generation
        self.options = self.data.get("trajectories", {})
        self.weights = self.options.get("weights", {"parabola": 1})
        unknown = set(self.weights) - set(FAMILIES)
        if unknown:
            raise ValueError(f"Unknown trajectory families: {sorted(unknown)}")
        # Validate without consuming a random draw.
        weights = np.asarray(list(self.weights.values()), dtype=float)
        if (
            not len(weights)
            or not np.isfinite(weights).all()
            or (weights < 0).any()
            or weights.sum() <= 0
        ):
            raise ValueError("Invalid trajectory weights")
        self.lo, self.hi = float(self.data.margin), float(
            cfg.image_size - self.data.margin
        )
        if self.lo < 0 or self.lo >= self.hi or self.data.num_frames < 2:
            raise ValueError("Need >=2 frames and 0 <= margin < image_size/2")

    def _parabola(self):
        d = self.data
        duration = d.num_frames - 1
        gravity = float(d.g)
        if gravity < 0:
            raise ValueError("Legacy parabola sampling requires nonnegative g")
        times = np.arange(d.num_frames, dtype=float)
        for _ in range(200):
            x0, y0 = np.random.uniform(*d.start_x_range), np.random.uniform(
                *d.start_y_range
            )
            vx = np.random.uniform(*d.vx_range)
            upper = (self.hi - y0 - 0.5 * gravity * duration**2) / duration
            lower = max(
                -math.sqrt(max(0, 2 * gravity * (y0 - self.lo))),
                (self.lo - y0 - 0.5 * gravity * duration**2) / duration,
            )
            if lower > upper:
                continue
            p = dict(x0=x0, y0=y0, vx=vx, vy=np.random.uniform(lower, upper), g=gravity)
            xy = np.column_stack(
                (x0 + vx * times, y0 + p["vy"] * times + 0.5 * gravity * times**2)
            )
            if xy.min() >= self.lo and xy.max() <= self.hi:
                return p, False
        # Bounded quadratic fallback stays a quadratic; clipping would silently
        # create stationary segments and invalidate the saved family/parameters.
        span = self.hi - self.lo
        gravity = min(gravity, 4 * span / duration**2) * np.random.uniform(0.5, 1)
        x0, x1 = np.random.uniform(self.lo, self.hi, 2)
        y0 = np.random.uniform(self.lo + gravity * duration**2 / 8, self.hi)
        return (
            dict(
                x0=x0,
                y0=y0,
                vx=(x1 - x0) / duration,
                vy=-0.5 * gravity * duration,
                g=gravity,
            ),
            True,
        )

    def sample(self, family=None):
        family = family or weighted_choice(self.weights)
        if family not in FAMILIES:
            raise ValueError(f"Unknown trajectory family: {family}")
        count = int(self.data.num_frames)
        motion = {
            "family": family,
            "times": list(range(count)),
            "duration_frames": count - 1,
            "position_units": "pixels",
            "time_units": "original_frame",
        }
        if family == "parabola":
            motion["parameters"], motion["bounded_fallback"] = self._parabola()
        else:
            phase = float(np.random.uniform(0, 2 * math.pi))
            if family == "linear":
                p = {}
            elif family in ("circle", "ellipse"):
                p = dict(
                    phase=phase,
                    turns=float(np.random.uniform(0.35, 1.25)),
                    aspect=(
                        1.0
                        if family == "circle"
                        else float(np.random.uniform(0.3, 0.8))
                    ),
                )
            elif family == "sine":
                p = dict(
                    phase=phase,
                    cycles=float(np.random.uniform(0.5, 1.5)),
                    amplitude=float(np.random.uniform(0.2, 0.6)),
                )
            elif family == "lissajous":
                a, b = [(1, 2), (2, 3), (3, 2)][int(np.random.randint(3))]
                p = dict(phase=phase, a=a, b=b)
            elif family == "bezier":
                p = dict(control_points=np.random.uniform(-1, 1, (4, 2)).tolist())
            elif family == "spiral":
                p = dict(
                    phase=phase,
                    turns=float(np.random.uniform(0.5, 1.5)),
                    r0=float(np.random.uniform(0.05, 0.3)),
                    r1=1.0,
                )
            else:
                p = dict(
                    start=np.random.uniform(0, 1, 2).tolist(),
                    velocity=(
                        np.random.uniform(1.5, 3.5, 2) * np.random.choice([-1, 1], 2)
                    ).tolist(),
                )
            exponent = float(
                np.random.uniform(*self.options.get("time_exponent_range", [1.0, 1.0]))
            )
            span_fraction = float(
                np.random.uniform(*self.options.get("span_fraction_range", [0.5, 0.9]))
            )
            if exponent <= 0 or not 0 < span_fraction <= 1:
                raise ValueError(
                    "Require positive time exponents and span fractions in (0,1]"
                )
            angle = (
                0.0 if family == "bounce" else float(np.random.uniform(0, 2 * math.pi))
            )
            rotation = np.array(
                [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
            )
            dense = _curve(family, np.linspace(0, 1, 1025) ** exponent, p) @ rotation.T
            low, high = dense.min(0), dense.max(0)
            scale = (
                (self.hi - self.lo)
                * span_fraction
                / max(float((high - low).max()), 1e-6)
            )
            extent = (high - low) * scale
            center = np.random.uniform(self.lo + extent / 2, self.hi - extent / 2)
            translation = center - (low + high) * scale / 2
            motion.update(
                parameters=p,
                time_exponent=exponent,
                transform=dict(
                    scale=float(scale),
                    rotation_radians=angle,
                    translation=translation.tolist(),
                ),
            )
        xy = evaluate_trajectory(motion)
        if (
            not np.isfinite(xy).all()
            or xy.min() < self.lo - 1e-4
            or xy.max() > self.hi + 1e-4
        ):
            raise RuntimeError("Sampled trajectory left its configured center bounds")
        return xy[:, 0].astype(np.float32), xy[:, 1].astype(np.float32), motion
