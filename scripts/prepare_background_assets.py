"""Build a documented, split-by-source background pool from public image sources."""

# ruff: noqa: E402

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import html
import io
import json
from pathlib import Path
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import cv2
import numpy as np
from omegaconf import OmegaConf
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data.appearance import resolve_asset_path

USER_AGENT = "WorldModelResearch/1.0 (synthetic video background assets)"
REQUEST_LOCK = threading.Lock()
LAST_REQUEST = {}
COMMONS_QUERIES = {
    "forest": "forest landscape",
    "mountain": "mountain landscape",
    "coast": "coastal landscape",
    "street": "city street",
    "living_room": "living room interior",
    "kitchen": "kitchen interior",
    "office": "office interior",
    "industrial": "factory interior",
}
POLY_CATEGORIES = ["night", "indoor", "urban", "nature", "overcast", "sunrise-sunset"]
MATERIAL_CATEGORIES = ["Wood", "Bricks", "Concrete", "Metal", "Fabric", "Ground"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def plain(value):
    return " ".join(html.unescape(re.sub(r"<[^>]*>", " ", str(value))).split())


def download(url, cache):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / digest(url.encode())
    if path.exists():
        return path.read_bytes()
    host = urllib.parse.urlsplit(url).netloc
    for attempt in range(6):
        try:
            # Commons asks clients to pace requests; also limit concurrent hosts.
            interval = (
                2.0
                if host == "commons.wikimedia.org"
                else (1.0 if host == "upload.wikimedia.org" else 0.25)
            )
            with REQUEST_LOCK:
                delay = interval - (time.monotonic() - LAST_REQUEST.get(host, 0))
                if delay > 0:
                    time.sleep(delay)
                LAST_REQUEST[host] = time.monotonic()
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as response:
                data = response.read()
            path.write_bytes(data)
            return data
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == 5:
                raise
            delay = min(45, 5 * 2**attempt)
            if isinstance(error, urllib.error.HTTPError):
                if error.code not in (429, 500, 502, 503, 504):
                    raise
                retry_after = error.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    delay = max(delay, min(45, int(retry_after)))
            print(f"Retry {attempt + 1} for {host} after {delay}s: {error}", flush=True)
            time.sleep(delay)


def get_json(url, cache):
    return json.loads(download(url, cache))


def order(items, seed):
    return sorted(items, key=lambda item: digest(f"{seed}:{item['asset_id']}".encode()))


def commons_candidates(category, query, count, cache):
    candidates = {}
    for offset in (0, 50, 100, 150):
        params = dict(
            action="query",
            format="json",
            generator="search",
            gsrnamespace=6,
            gsrlimit=50,
            gsroffset=offset,
            gsrsearch=query
            + " filetype:bitmap -intitle:drawing -intitle:painting -intitle:plan",
            prop="imageinfo",
            iiprop="url|extmetadata|size|mime",
            iiurlwidth=960,
            iiextmetadatafilter="LicenseShortName|LicenseUrl|Artist|Credit|ImageDescription",
        )
        payload = get_json(
            "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params),
            cache,
        )
        for page in payload.get("query", {}).get("pages", {}).values():
            if not page.get("imageinfo"):
                continue
            info = page["imageinfo"][0]
            if (
                info.get("mime") != "image/jpeg"
                or min(info.get("width", 0), info.get("height", 0)) < 384
            ):
                continue
            if (
                max(info["width"], info["height"]) / min(info["width"], info["height"])
                > 2.5
            ):
                continue
            meta = info.get("extmetadata", {})
            # Landscape queries also match many scans of historical paintings.
            description = plain(meta.get("ImageDescription", {}).get("value", ""))
            title_and_description = (page["title"] + " " + description).lower()
            if len(description) < 25 or any(
                word in title_and_description
                for word in (
                    "painting",
                    "wga",
                    "museum",
                    "painter",
                    "lithograph",
                    "oil on",
                    "watercolour",
                    "engraving",
                )
            ):
                continue
            license_name = plain(meta.get("LicenseShortName", {}).get("value", ""))
            normalized = license_name.upper().replace("-", " ")
            allowed = normalized in {"PUBLIC DOMAIN", "CC0"} or normalized.startswith(
                "CC BY "
            )
            if not allowed or not info.get("thumburl"):
                continue
            thumbnail_url = info["thumburl"]
            if "/thumb/" not in urllib.parse.urlsplit(thumbnail_url).path:
                # An unscaled original returned by the API is rate limited more
                # heavily; request a supported thumbnail width instead.
                width = max(w for w in (330, 500, 960) if w < info["width"])
                if info["height"] * width / info["width"] < 256:
                    continue
                original = urllib.parse.urlsplit(info["url"])
                tail = original.path.split("/wikipedia/commons/", 1)[1]
                thumbnail_url = f"https://{original.netloc}/wikipedia/commons/thumb/{tail}/{width}px-{tail.rsplit('/', 1)[1]}"
            key = f"wikimedia/{page['pageid']}"
            candidates[key] = dict(
                asset_id=key,
                provider="wikimedia",
                category=category,
                title=page["title"],
                source_url=info["descriptionurl"],
                download_url=thumbnail_url,
                author=plain(meta.get("Artist", {}).get("value", "")),
                license=license_name,
                license_url=meta.get("LicenseUrl", {}).get("value", ""),
                description=description,
                representation="photograph",
                query=query,
            )
        if len(candidates) >= count + 8:
            break
    return list(candidates.values())


def material_candidates(category, cache):
    params = urllib.parse.urlencode(dict(type="Material", q=category, limit=100))
    payload = get_json("https://ambientcg.com/api/v2/full_json?" + params, cache)
    candidates = []
    for item in payload.get("foundAssets", []):
        if not item["assetId"].lower().startswith(category.lower()):
            continue
        color_url = None
        for preview in item.get("previewLinks", []):
            values = urllib.parse.parse_qs(
                urllib.parse.urlsplit(preview["url"]).fragment
            )
            if values.get("color_url"):
                color_url = values["color_url"][0]
                break
        if color_url:
            candidates.append(
                dict(
                    asset_id=f"ambientcg/{item['assetId']}",
                    provider="ambientcg",
                    category=category.lower(),
                    title=item["displayName"],
                    source_url=item["shortLink"],
                    download_url=color_url,
                    author="ambientCG / Lennart Demes",
                    license="CC0-1.0",
                    license_url="https://docs.ambientcg.com/license/",
                    representation="flat_color_texture",
                    tags=item.get("tags", []),
                )
            )
    return candidates


def discover(options, seed, cache):
    groups, used = [], set(options.get("exclude_source_ids", []))
    for category in options.get("commons_categories", list(COMMONS_QUERIES)):
        query = COMMONS_QUERIES[category]
        count = int(options.get("commons_per_category", 15))
        candidates = order(commons_candidates(category, query, count, cache), seed)
        chosen = [c for c in candidates if c["asset_id"] not in used][:count]
        if len(chosen) != count:
            raise ValueError(
                f"Only {len(chosen)} suitable Commons images for {category}; requested {count}"
            )
        used.update(c["asset_id"] for c in chosen)
        groups.extend(chosen)
        print(f"Wikimedia {category}: {len(chosen)} sources", flush=True)
    poly = get_json("https://api.polyhaven.com/assets?t=hdris", cache)
    for category in POLY_CATEGORIES:
        count = int(options.get("polyhaven_per_category", 5))
        candidates = [
            dict(asset_id=f"polyhaven/{key}", id=key, info=info)
            for key, info in poly.items()
            if category in info.get("categories", [])
            and not set(options.get("polyhaven_exclude_categories", ["pure skies"]))
            & set(info.get("categories", []))
        ]
        selected = [c for c in order(candidates, seed) if c["asset_id"] not in used][
            :count
        ]
        if len(selected) != count:
            raise ValueError(f"Insufficient Poly Haven assets for {category}")
        for candidate in selected:
            key, info = candidate["id"], candidate["info"]
            files = get_json(f"https://api.polyhaven.com/files/{key}", cache)
            hdr = files["hdri"]["1k"]["hdr"]
            groups.append(
                dict(
                    asset_id=candidate["asset_id"],
                    provider="polyhaven",
                    category=category,
                    title=info["name"],
                    source_url=f"https://polyhaven.com/a/{key}",
                    download_url=hdr["url"],
                    source_md5=hdr.get("md5"),
                    author=", ".join(info.get("authors", {})),
                    license="CC0-1.0",
                    license_url="https://polyhaven.com/license",
                    representation="hdr_environment",
                    tags=info.get("categories", []),
                    view_yaws=[0, 180],
                )
            )
            used.add(candidate["asset_id"])
        print(f"Poly Haven {category}: {len(selected)} environments", flush=True)
    for category in MATERIAL_CATEGORIES:
        count = int(options.get("ambientcg_per_category", 10))
        chosen = [
            c
            for c in order(material_candidates(category, cache), seed)
            if c["asset_id"] not in used
        ][:count]
        if len(chosen) != count:
            raise ValueError(f"Insufficient ambientCG color textures for {category}")
        groups.extend(chosen)
        used.update(c["asset_id"] for c in chosen)
        print(f"ambientCG {category}: {len(chosen)} textures", flush=True)
    return groups


def perspective(hdr, yaw, size):
    # 90-degree perspective camera at the panorama center, level with horizon.
    grid = (np.arange(size, dtype=np.float32) + 0.5) / size * 2 - 1
    xx, yy = np.meshgrid(grid, -grid)
    rays = np.stack((xx, yy, np.ones_like(xx)), axis=-1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    angle = np.deg2rad(yaw)
    x = rays[..., 0] * np.cos(angle) + rays[..., 2] * np.sin(angle)
    z = -rays[..., 0] * np.sin(angle) + rays[..., 2] * np.cos(angle)
    u = ((np.arctan2(x, z) / (2 * np.pi) + 0.5) * hdr.shape[1] - 0.5).astype(np.float32)
    v = ((0.5 - np.arcsin(rays[..., 1]) / np.pi) * hdr.shape[0] - 0.5).astype(
        np.float32
    )
    return cv2.remap(hdr, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def prepare_one(entry, cache, options):
    try:
        data = download(entry["download_url"], cache)
    except Exception as error:
        raise RuntimeError(
            f"Cannot download {entry['asset_id']}: {entry['download_url']}"
        ) from error
    if entry.get("source_sha256") and digest(data) != entry["source_sha256"]:
        raise ValueError(f"Source changed: {entry['asset_id']}")
    if entry.get("source_md5") and hashlib.md5(data).hexdigest() != entry["source_md5"]:
        raise ValueError(f"HDR source checksum mismatch: {entry['asset_id']}")
    entry = dict(entry, source_sha256=digest(data))
    if entry["representation"] == "hdr_environment":
        hdr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if hdr is None or hdr.ndim != 3 or not np.isfinite(hdr).all():
            raise ValueError(f"Invalid HDR: {entry['asset_id']}")
        hdr = np.maximum(hdr[..., ::-1], 0)  # BGR -> linear RGB
        luminance = hdr @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        exposure = 0.8 / max(float(np.percentile(luminance, 90)), 1e-6)
        variants = []
        for yaw in entry["view_yaws"]:
            raw = perspective(hdr, yaw, int(options.get("panorama_view_size", 512)))
            rgb = (1 - np.exp(-raw * exposure)) ** (1 / 2.2)
            variants.append(
                (
                    f"view_{yaw:03d}",
                    Image.fromarray((rgb.clip(0, 1) * 255).round().astype(np.uint8)),
                    dict(
                        projection="perspective",
                        yaw_degrees=yaw,
                        pitch_degrees=0,
                        fov_degrees=90,
                        tone_mapping="(1-exp(-rgb*exposure))^(1/2.2)",
                        exposure=exposure,
                    ),
                )
            )
    else:
        with Image.open(io.BytesIO(data)) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        if min(image.size) < 256:
            raise ValueError(f"Background too small: {entry['asset_id']}")
        image.thumbnail(
            (int(options.get("max_image_size", 768)),) * 2, Image.Resampling.LANCZOS
        )
        variants = [
            (
                "image",
                image,
                dict(resize_max_edge=int(options.get("max_image_size", 768))),
            )
        ]
    outputs = []
    for view, image, conversion in variants:
        if np.asarray(image, dtype=np.float32).std(axis=(0, 1)).mean() < 2:
            raise ValueError(f"Empty/constant background: {entry['asset_id']}")
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=92, subsampling=0)
        outputs.append((view, buffer.getvalue(), image.size, conversion))
    return entry, outputs


def write_preview(entries, output):
    # Show representative examples from every provider/category bucket.
    buckets = defaultdict(list)
    for entry in entries:
        buckets[(entry["provider"], entry["category"])].append(entry)
    selected = []
    for bucket in buckets.values():
        seen = set()
        for split in ("train", "test", "train"):
            candidates = [
                e
                for e in bucket
                if e["split"] == split and e["source_asset_id"] not in seen
            ]
            if candidates:
                selected.append(candidates[0])
                seen.add(candidates[0]["source_asset_id"])
    columns, width, height = 6, 176, 160
    rows = (len(selected) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * width, rows * height), "#f3f3f3")
    draw = ImageDraw.Draw(canvas)
    for i, entry in enumerate(selected):
        x, y = (i % columns) * width, (i // columns) * height
        with Image.open(output / entry["file"]) as image:
            thumb = ImageOps.fit(image, (168, 120), Image.Resampling.LANCZOS)
        canvas.paste(thumb, (x + 4, y + 4))
        draw.text(
            (x + 4, y + 125), entry["provider"] + " / " + entry["split"], fill="#222222"
        )
        draw.text((x + 4, y + 141), entry["category"], fill="#222222")
    canvas.save(output / "preview.jpg", quality=92)


def build(sources, options, seed, output, cache):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty background directory: {output}")
    # Assign original images/environments, not crops or panorama views.
    buckets = defaultdict(list)
    for source in sources:
        buckets[(source["provider"], source["category"])].append(source)
    splits = {}
    for bucket in buckets.values():
        ranked = order(bucket, seed)
        n_test = max(1, round(len(ranked) * 0.2)) if len(ranked) > 1 else 0
        for i, source in enumerate(ranked):
            splits[source["asset_id"]] = "test" if i < n_test else "train"
    prepared = []
    with ThreadPoolExecutor(max_workers=int(options.get("workers", 4))) as pool:
        for i, result in enumerate(
            pool.map(lambda entry: prepare_one(entry, cache, options), sources), 1
        ):
            prepared.append(result)
            if i % 20 == 0:
                print(f"Prepared {i}/{len(sources)} source assets", flush=True)
    entries, updated_sources, hashes = [], [], {}
    output.mkdir(parents=True, exist_ok=True)
    for source, images in prepared:
        updated_sources.append(source)
        for view, data, size, conversion in images:
            path = f"images/{source['asset_id']}/{view}.jpg"
            checksum = digest(data)
            if checksum in hashes:
                continue
            hashes[checksum] = path
            dest = output / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            entries.append(
                dict(
                    file=path,
                    asset_id=f"{source['asset_id']}/{view}",
                    source_asset_id=source["asset_id"],
                    provider=source["provider"],
                    category=source["category"],
                    title=source["title"],
                    split=splits[source["asset_id"]],
                    sha256=checksum,
                    width=size[0],
                    height=size[1],
                    source_url=source["source_url"],
                    author=source["author"],
                    license=source["license"],
                    license_url=source["license_url"],
                    conversion=conversion,
                    representation=source["representation"],
                )
            )
    counts = Counter(entry["split"] for entry in entries)
    manifest = dict(
        schema="worldmodel.background_assets",
        version=1,
        assets=entries,
        counts=dict(counts),
        split_policy="seeded 80/20 within provider/category by original source asset; all panorama views stay together",
        seed=seed,
        preparation_options=options,
    )
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    (output / "sources.json").write_text(
        json.dumps(updated_sources, indent=2, ensure_ascii=False) + "\n"
    )
    credits = [
        "# Background image attribution",
        "",
        "Each source retains its own license. Images here are resized or projected derivatives.",
        "",
    ]
    for source in updated_sources:
        credits.append(
            f"- **{source['asset_id']}** — {source['title']}; {source['author']}; [{source['license']}]({source['license_url'] or source['source_url']}); [source]({source['source_url']})."
        )
    (output / "ATTRIBUTION.md").write_text("\n".join(credits) + "\n")
    write_preview(entries, output)
    print(
        json.dumps(
            dict(
                images=len(entries),
                original_sources=len(sources),
                splits=dict(counts),
                providers=dict(Counter(e["provider"] for e in entries)),
            ),
            indent=2,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--source-manifest",
        type=Path,
        help="Reproduce a frozen sources.json without new searches",
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=ROOT / "tmp/background_downloads"
    )
    args = parser.parse_args()
    cfg = OmegaConf.load(ROOT / "configs/config.yaml")
    options = OmegaConf.to_container(
        cfg.data_generation.backgrounds.get("download", {}), resolve=True
    )
    output = (
        args.output_dir.resolve()
        if args.output_dir
        else resolve_asset_path(cfg.data_generation.backgrounds.image_catalog).parent
    )
    if output.exists() and any(output.iterdir()):
        parser.error(f"Choose an empty output directory: {output}")
    sources = (
        json.loads(args.source_manifest.read_text())
        if args.source_manifest
        else discover(options, int(cfg.seed), args.cache_dir)
    )
    snapshot = args.cache_dir / "selected_sources.json"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    snapshot.write_text(json.dumps(sources, indent=2, ensure_ascii=False) + "\n")
    build(sources, options, int(cfg.seed), output, args.cache_dir)


if __name__ == "__main__":
    main()
