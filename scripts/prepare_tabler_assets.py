"""Import a pinned Tabler Filled release, validate SVGs and split icon families."""

# ruff: noqa: E402

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import tarfile
import urllib.request

import cairosvg
import numpy as np
from PIL import Image, ImageDraw
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data.appearance import validate_svg

VERSION = "v3.46.0"
COMMIT = "8ac7d81b72ece11072ef25ea9fd92e80c6f3c9fc"
ARCHIVE_SHA256 = "6d7ecda12c53a543f305859c247b8beb4266205e40c58487b8469aeaeb7797b1"
URL = f"https://codeload.github.com/tabler/tabler-icons/tar.gz/{COMMIT}"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def header(source):
    match = re.match(r"\s*<!--(.*?)-->", source, re.S)
    return (yaml.safe_load(match[1]) or {}) if match else {}


def import_assets(archive, output):
    archive_hash = digest(archive)
    if archive_hash != ARCHIVE_SHA256:
        raise ValueError("Archive checksum differs from the pinned Tabler release")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty asset directory: {output}")
    # Read selected members in archive order; never extract arbitrary tar paths.
    files = {}
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        for member in tar:
            name = member.name.partition("/")[2]
            if member.isfile() and (
                name == "LICENSE"
                or (
                    name.startswith(("icons/filled/", "icons/outline/"))
                    and name.endswith(".svg")
                )
            ):
                files[name] = tar.extractfile(member).read()
    names = sorted(n for n in files if n.startswith("icons/filled/"))
    if not names or "LICENSE" not in files:
        raise ValueError("Archive lacks filled SVGs or its license")
    parents = {}

    def find(group):
        parents.setdefault(group, group)
        while group != parents[group]:
            parents[group] = parents[parents[group]]
            group = parents[group]
        return group

    def union(a, b):
        a, b = find(a), find(b)
        parents[max(a, b)] = min(a, b)

    entries, masks, seen_masks = [], {}, {}
    for source_path in names:
        name = Path(source_path).stem
        source = files[source_path].decode("utf-8")
        validate_svg(source, source_path)
        # All filled icons use the same 24x24 coordinate system. Hash their
        # rendered alpha masks to keep exact visual duplicates in one split.
        png = cairosvg.svg2png(
            bytestring=source.encode(), output_width=128, output_height=128
        )
        mask = Image.open(io.BytesIO(png)).convert("RGBA").getchannel("A")
        if mask.getbbox() is None:
            raise ValueError(f"Empty SVG render: {source_path}")
        mask_hash = digest(mask.tobytes())
        masks[name] = mask
        group = name.split("-", 1)[0]
        find(group)
        if mask_hash in seen_masks:
            union(group, seen_masks[mask_hash])
        seen_masks[mask_hash] = group
        own = header(source)
        outline_path = source_path.replace("/filled/", "/outline/")
        outline = header(files.get(outline_path, b"").decode("utf-8"))
        category = own.get("category") or outline.get("category")
        tags = own.get("tags") or outline.get("tags") or []
        entries.append(
            {
                "file": f"svg/{name}.svg",
                "asset_id": f"tabler-filled/{name}",
                "name": name,
                "category": category,
                "category_source": (
                    source_path
                    if own.get("category")
                    else outline_path if category else None
                ),
                "tags": tags,
                "source_path": source_path,
                "sha256": digest(files[source_path]),
                "alpha_sha256": mask_hash,
                "family": group,
            }
        )
    groups = Counter(find(e["family"]) for e in entries)
    target = round(0.2 * len(entries))
    test_groups, count = set(), 0
    for group in sorted(groups, key=lambda g: digest(f"42:{g}".encode())):
        proposed = count + groups[group]
        if abs(proposed - target) < abs(count - target):
            test_groups.add(group)
            count = proposed
    for entry in entries:
        entry["split_group"] = find(entry["family"])
        entry["split"] = "test" if entry["split_group"] in test_groups else "train"
    counts = Counter(e["split"] for e in entries)
    if set(counts) != {"train", "test"}:
        raise ValueError("Both asset splits must be nonempty")
    manifest = {
        "schema": "worldmodel.svg_assets",
        "version": 1,
        "source": {
            "project": "Tabler Icons",
            "repository": "https://github.com/tabler/tabler-icons",
            "release": VERSION,
            "commit": COMMIT,
            "archive_url": URL,
            "archive_sha256": archive_hash,
            "license": "MIT",
        },
        "split_policy": {
            "seed": 42,
            "target_test_fraction": 0.2,
            "grouping": "first name component, merged for identical 128x128 alpha masks",
            "note": "Asset/family holdout; semantic categories may occur in both splits.",
        },
        "counts": dict(counts),
        "assets": entries,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "svg").mkdir()
    for entry in entries:
        (output / entry["file"]).write_bytes(files[entry["source_path"]])
    (output / "LICENSE").write_bytes(files["LICENSE"])
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # One icon per name family makes a more representative visual index than
    # pages of circle-letter/square-letter variants.
    examples = {}
    for entry in sorted(entries, key=lambda e: (len(e["name"]), e["name"])):
        examples.setdefault(entry["family"], entry)
    selected = sorted(examples.values(), key=lambda e: e["name"])
    selected = [selected[i] for i in np.linspace(0, len(selected) - 1, 80, dtype=int)]
    canvas = Image.new("RGB", (1200, 10 * 140), "#f5f5f5")
    draw = ImageDraw.Draw(canvas)
    for i, entry in enumerate(selected):
        x, y = (i % 8) * 150, (i // 8) * 140
        mask = masks[entry["name"]].resize((88, 88), Image.Resampling.LANCZOS)
        color = "#2563a6" if entry["split"] == "train" else "#d16c28"
        canvas.paste(color, (x + 31, y + 5), mask)
        draw.text((x + 5, y + 98), entry["name"][:23], fill="#222222")
        draw.text((x + 5, y + 114), entry["split"], fill=color)
    canvas.save(output / "preview.png")
    print(
        json.dumps(
            {
                "output": str(output),
                "icons": len(entries),
                "splits": dict(counts),
                "families": len(groups),
                "with_category": sum(bool(e["category"]) for e in entries),
                "render_checks_passed": len(entries),
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, help="Use a previously downloaded pinned archive"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "assets/tabler_filled"
    )
    args = parser.parse_args()
    if args.archive:
        data = args.archive.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=60) as response:
            data = response.read()
    import_assets(data, args.output_dir.resolve())


if __name__ == "__main__":
    main()
