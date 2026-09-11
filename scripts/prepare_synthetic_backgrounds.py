"""Recreate the original procedural raster illustrations bundled as examples."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def main():
    out = Path(__file__).resolve().parent.parent / "assets/synthetic/backgrounds"
    out.mkdir(parents=True, exist_ok=True)
    n = 256
    y, x = np.mgrid[:n, :n] / n
    rng = np.random.default_rng(20260910)
    wood = (
        0.5
        + 0.16 * np.sin(x * 85 + 2 * np.sin(y * 14))
        + 0.03 * rng.normal(size=(n, n))
    )
    colors = np.array([0.55, 0.39, 0.25])[None, None] * (0.6 + wood[..., None])
    Image.fromarray((np.clip(colors, 0, 1) * 255).astype(np.uint8)).save(
        out / "wood.png"
    )

    image = Image.new("RGB", (n, n), "#dbd5c5")
    draw = ImageDraw.Draw(image)
    for yy in range(0, n, 32):
        for xx in range(-32, n, 32):
            offset = 16 if yy % 64 else 0
            draw.rectangle(
                (xx + offset + 2, yy + 2, xx + offset + 30, yy + 30),
                fill=tuple(int(c) for c in rng.integers(140, 200, 3)),
            )
    image.save(out / "tiles.png")

    sky = np.stack((0.68 + 0.12 * y, 0.80 + 0.1 * y, 0.90 + 0.06 * y), axis=-1)
    image = Image.fromarray((sky * 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    draw.ellipse((182, 20, 220, 58), fill="#eee4ad")
    draw.polygon(
        [(0, 164), (45, 73), (101, 151), (161, 91), (256, 167), (256, 256), (0, 256)],
        fill="#819799",
    )
    draw.polygon(
        [(0, 183), (70, 139), (155, 185), (232, 142), (256, 162), (256, 256), (0, 256)],
        fill="#617d64",
    )
    draw.polygon([(81, 256), (159, 169), (174, 168), (159, 256)], fill="#9bbdc2")
    image.save(out / "landscape.png")

    image = Image.new("RGB", (n, n), "#c7c1b3")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 165, 256, 256), fill="#947d65")
    for xx in range(0, 256, 32):
        draw.line((128, 165, xx, 256), fill="#786551", width=2)
    draw.rectangle((24, 24, 131, 124), fill="#e4e0d4")
    draw.rectangle((31, 31, 124, 117), fill="#92b4c2")
    draw.line((78, 31, 78, 117), fill="#e4e0d4", width=6)
    draw.line((31, 74, 124, 74), fill="#e4e0d4", width=6)
    draw.rectangle((163, 92, 225, 104), fill="#74604c")
    draw.rectangle((187, 66, 205, 92), fill="#9b7155")
    draw.ellipse((177, 36, 215, 77), fill="#66856a")
    image.save(out / "room.png")
    print(f"Saved 4 original background illustrations to {out}")


if __name__ == "__main__":
    main()
