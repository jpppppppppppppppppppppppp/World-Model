"""Export visible characters from pinned public fonts to standalone SVG paths."""

# ruff: noqa: E402

import argparse
from collections import Counter
import hashlib
import html
import io
import json
from pathlib import Path
import sys
import tarfile
import urllib.request
import zipfile

import cairosvg
import fontTools
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from omegaconf import OmegaConf
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data.appearance import resolve_asset_path, validate_svg
from src.data.characters import character_class, text_vocabulary
from src.data.svg_renderer import SvgRenderer

VERSION = "2.37"
URL = "https://github.com/dejavu-fonts/dejavu-fonts/releases/download/version_2_37/dejavu-fonts-ttf-2.37.tar.bz2"
ARCHIVE_SHA256 = "fa9ca4d13871dd122f61258a80d01751d603b4d3ee14095d65453b4e846e17d7"
FONT_STEMS = {
    "DejaVu Sans": "DejaVuSans",
    "DejaVu Serif": "DejaVuSerif",
    "DejaVu Sans Mono": "DejaVuSansMono",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def glyph_svg(font, character):
    cmap = font.getBestCmap()
    if ord(character) not in cmap:
        raise ValueError(f"Font does not contain U+{ord(character):04X}")
    name = cmap[ord(character)]
    glyphs = font.getGlyphSet()
    glyph = glyphs[name]
    bounds_pen = BoundsPen(glyphs)
    glyph.draw(bounds_pen)
    if bounds_pen.bounds is None:
        raise ValueError(f"Character has no outline: {character!r}")
    x0, y0, x1, y1 = bounds_pen.bounds
    pad = max(x1 - x0, y1 - y0) * 0.05
    width, height = x1 - x0 + 2 * pad, y1 - y0 + 2 * pad
    pen = SVGPathPen(glyphs)
    # Font coordinates point up; SVG coordinates point down. Preserve counters
    # (holes) while moving the ink bounding box into a padded positive viewBox.
    glyph.draw(TransformPen(pen, (1, 0, 0, -1, -x0 + pad, y1 + pad)))
    source = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
        f"<title>{html.escape(character)}</title>"
        f'<path fill="currentColor" d="{pen.getCommands()}"/></svg>\n'
    )
    validate_svg(source)
    return source, name


def bundle_assets(output):
    """Create a portable SVG-only download with provenance and license."""
    manifest = json.loads((output / "manifest.json").read_text())
    paths = [entry["file"] for entry in manifest["assets"]]
    paths.extend(["manifest.json", "LICENSE", "preview.png"])
    paths.extend(manifest.get("license_files", []))
    if (output / "font_comparison.png").is_file():
        paths.append("font_comparison.png")
    with zipfile.ZipFile(output / "characters-svg.zip", "w") as bundle:
        for name in sorted(paths):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            bundle.writestr(info, (output / name).read_bytes())


def dejavu_sources(archive, options):
    if digest(archive) != ARCHIVE_SHA256:
        raise ValueError("DejaVu archive differs from its published SHA-256")
    families = list(dict.fromkeys(options.get("font_families", list(FONT_STEMS))))
    weights = list(dict.fromkeys(options.get("font_weights", ["normal", "bold"])))
    if (
        not families
        or set(families) - set(FONT_STEMS)
        or not weights
        or set(weights) - {"normal", "bold"}
    ):
        raise ValueError("Select DejaVu Sans/Serif/Sans Mono and normal/bold weights")
    font_files = {
        f"{FONT_STEMS[family]}{'-Bold' if weight == 'bold' else ''}.ttf": (
            family,
            weight,
        )
        for family in families
        for weight in weights
    }
    sources = {}
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:bz2") as tar:
        for member in tar:
            name = member.name.partition("/")[2]
            if member.isfile() and (
                name == "LICENSE" or name in {f"ttf/{f}" for f in font_files}
            ):
                sources[name] = tar.extractfile(member).read()
    if "LICENSE" not in sources or any(f"ttf/{f}" not in sources for f in font_files):
        raise ValueError("Archive is missing required fonts or LICENSE")
    inputs = [
        dict(
            font_id=Path(filename).stem,
            family=family,
            weight=weight,
            data=sources[f"ttf/{filename}"],
            axes={},
        )
        for filename, (family, weight) in font_files.items()
    ]
    source_info = {
        "project": "DejaVu Fonts",
        "version": VERSION,
        "archive_url": URL,
        "archive_sha256": ARCHIVE_SHA256,
        "license": "DejaVu / Bitstream Vera; see LICENSE",
    }
    return inputs, {"LICENSE": sources["LICENSE"]}, source_info


def catalog_sources(catalog_path, options, source_dir=None):
    catalog = json.loads(catalog_path.read_text())
    if (
        catalog.get("schema") != "worldmodel.character_font_sources"
        or catalog.get("version") != 1
    ):
        raise ValueError(f"Unsupported font source catalog: {catalog_path}")
    available = {(f["family"], f["weight"]): f for f in catalog["font_faces"]}

    def fetch(entry):
        if source_dir is not None:
            data = (source_dir / entry["source_path"]).read_bytes()
        else:
            with urllib.request.urlopen(entry["url"], timeout=60) as response:
                data = response.read()
        if digest(data) != entry["sha256"]:
            raise ValueError(f"Font source checksum mismatch: {entry['source_path']}")
        return data

    inputs, extras = [], {}
    for family in dict.fromkeys(options.font_families):
        for weight in dict.fromkeys(options.font_weights):
            if (family, weight) not in available:
                raise ValueError(f"No pinned font source for {(family, weight)}")
            face = available[(family, weight)]
            data = fetch(face)
            for support in face["support_files"]:
                extras[support["file"]] = fetch(support)
            inputs.append(dict(face, data=data))
    extras["LICENSE"] = (
        "Source fonts are distributed under the SIL Open Font License 1.1.\n"
        "Individual copyright notices, full licenses and font logs:\n\n"
        + "\n".join(sorted(extras))
        + "\n"
    ).encode()
    return (
        inputs,
        extras,
        dict(
            catalog["source"], source_catalog_sha256=digest(catalog_path.read_bytes())
        ),
    )


def export_assets(inputs, extras, source_info, output, options):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty character asset directory: {output}")
    characters = text_vocabulary(options)
    if any(len(c) != 1 for c in characters):
        raise ValueError(
            "Path assets require individual characters; use text_catalog=null for words"
        )
    if not inputs:
        raise ValueError("At least one font face is required")
    entries, faces, svg_sources, masks = [], [], {}, {}
    for spec in inputs:
        family, weight, font_id, data = (
            spec[k] for k in ("family", "weight", "font_id", "data")
        )
        faces.append(
            {
                "font_id": font_id,
                "family": family,
                "weight": weight,
                "file": f"fonts/{font_id}.ttf",
                "sha256": digest(data),
                "axes": spec.get("axes", {}),
                "style_label": spec.get("style_label", ""),
                "source_path": spec.get("source_path"),
            }
        )
        with TTFont(io.BytesIO(data)) as font:
            if spec.get("axes"):
                instantiateVariableFont(font, spec["axes"], inplace=True)
            for character in characters:
                codepoint = f"U{ord(character):04X}"
                source, glyph_name = glyph_svg(font, character)
                path = f"svg/{font_id}/{codepoint}.svg"
                png = cairosvg.svg2png(
                    bytestring=source.encode(), output_width=80, output_height=80
                )
                mask = Image.open(io.BytesIO(png)).convert("RGBA").getchannel("A")
                if mask.getbbox() is None:
                    raise ValueError(f"Empty SVG render: {path}")
                masks[(character, family, weight)] = mask
                svg_sources[path] = source.encode()
                entries.append(
                    {
                        "file": path,
                        "asset_id": f"characters/{font_id}/{codepoint}",
                        "text": character,
                        "codepoint": f"U+{ord(character):04X}",
                        "character_class": character_class(character),
                        "glyph_name": glyph_name,
                        "font_id": font_id,
                        "font_family": family,
                        "font_weight": weight,
                        "font_axes": spec.get("axes", {}),
                        "sha256": digest(source.encode()),
                    }
                )
    manifest = {
        "schema": "worldmodel.character_assets",
        "version": 1,
        "source": source_info,
        "license_files": sorted(name for name in extras if name != "LICENSE"),
        "converter": {
            "tool": "fontTools",
            "version": fontTools.__version__,
            "representation": "outlined SVG paths with flipped Y and trimmed ink bounds",
        },
        "split_policy": "shared characters and font faces across train and test",
        "characters": characters,
        "font_faces": faces,
        "assets": entries,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "fonts").mkdir()
    for spec in inputs:
        (output / "fonts" / f"{spec['font_id']}.ttf").write_bytes(spec["data"])
    for path, data in svg_sources.items():
        dest = output / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    for name, data in extras.items():
        dest = output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )

    columns, cell = 12, 96
    rows = (len(characters) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * cell, rows * 112 + 30), "#f6f6f6")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (8, 8),
        f"{len(characters)} visible characters / {faces[0]['family']} {faces[0]['weight']}",
        fill="#222222",
    )
    for i, character in enumerate(characters):
        x, y = (i % columns) * cell + 8, (i // columns) * 112 + 30
        canvas.paste(
            "#2563a6",
            (x, y),
            masks[(character, faces[0]["family"], faces[0]["weight"])],
        )
        draw.text((x, y + 82), f"U+{ord(character):04X}", fill="#222222")
    canvas.save(output / "preview.png")
    comparison_characters = [c for c in "AGRagm28?&@%" if c in characters]
    if not comparison_characters:
        comparison_characters = characters[:12]
    canvas = Image.new(
        "RGB", (240 + 88 * len(comparison_characters), 45 + 116 * len(faces)), "#f6f6f6"
    )
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (8, 8),
        "Same character, color, target area and zero rotation; actual generator scaling",
        fill="#222222",
    )
    for row, face in enumerate(faces):
        y = 40 + row * 116
        draw.text((8, y + 25), face["family"], fill="#222222")
        draw.text((8, y + 43), face["style_label"], fill="#666666")
        for col, character in enumerate(comparison_characters):
            source = svg_sources[
                f"svg/{face['font_id']}/U{ord(character):04X}.svg"
            ].decode()
            sprite = SvgRenderer._sprite(source, 1600, 0, 72, "#2563a6")
            x = 240 + col * 88
            canvas.paste(
                sprite.convert("RGB"),
                (x + (80 - sprite.width) // 2, y + (80 - sprite.height) // 2),
                sprite.getchannel("A"),
            )
            draw.text((x + 32, y + 86), character, fill="#222222")
    canvas.save(output / "font_comparison.png")
    bundle_assets(output)
    print(
        json.dumps(
            {
                "output": str(output),
                "characters": len(characters),
                "character_classes": dict(
                    Counter(character_class(c) for c in characters)
                ),
                "font_faces": len(faces),
                "svg_assets": len(entries),
                "render_checks_passed": len(entries),
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, help="Use a previously downloaded DejaVu 2.37 archive"
    )
    parser.add_argument(
        "--font-sources", type=Path, help="Override the pinned font source catalog"
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="Offline source files arranged by their source_path",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Empty output directory; defaults to text_catalog's parent",
    )
    args = parser.parse_args()
    cfg = OmegaConf.load(ROOT / "configs/config.yaml")
    options = cfg.data_generation.appearance
    source_catalog = args.font_sources or options.get("text_font_sources")
    if source_catalog:
        if args.archive:
            parser.error("Use --source-dir for catalog fonts; --archive is for DejaVu")
        inputs, extras, source_info = catalog_sources(
            resolve_asset_path(source_catalog), options, args.source_dir
        )
    else:
        if args.archive:
            data = args.archive.read_bytes()
        else:
            with urllib.request.urlopen(URL, timeout=60) as response:
                data = response.read()
        inputs, extras, source_info = dejavu_sources(data, options)
    output = (
        args.output_dir.resolve()
        if args.output_dir
        else resolve_asset_path(options.text_catalog).parent
    )
    export_assets(inputs, extras, source_info, output, options)


if __name__ == "__main__":
    main()
