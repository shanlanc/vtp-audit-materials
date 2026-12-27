"""Download the exact LLaVA vision weights and a COCO val2014 image sample."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import random
import re
import struct
import time
import zipfile

import requests
from PIL import Image


MODEL_ID = "llava-hf/llava-1.5-7b-hf"
MODEL_REVISION = "b234b804b114d9e37bb655e11cbbb5f5e971b7a9"
MODEL_DIR = Path(__file__).resolve().parent / "data" / "llava-vision"
IMAGE_DIR = Path(__file__).resolve().parent / "data" / "images"
COCO = "https://s3.amazonaws.com/images.cocodataset.org"
SHARD = "model-00001-of-00003.safetensors"
WEIGHT_PREFIXES = ("vision_tower.", "multi_modal_projector.")


def fetch(url, start=None, stop=None):
    headers = {} if start is None else {"Range": f"bytes={start}-{stop - 1}"}
    for attempt in range(4):
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(15, 90)) as response:
                response.raise_for_status()
                if start is not None:
                    content_range = response.headers.get("Content-Range", "")
                    if response.status_code != 206 or not content_range.startswith(
                        f"bytes {start}-{stop - 1}/"
                    ):
                        raise OSError(f"Unexpected HTTP range response: {content_range!r}")
                data = response.content
                if start is not None and len(data) != stop - start:
                    raise OSError("Truncated HTTP range response")
                return data
        except (requests.RequestException, OSError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def download_model():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    root = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}"
    for name in ("config.json", "preprocessor_config.json"):
        path = MODEL_DIR / name
        if not path.is_file():
            path.write_bytes(fetch(f"{root}/{name}"))

    target = MODEL_DIR / "model.safetensors"
    if target.is_file():
        print(f"Using {target}", flush=True)
        return
    url = f"{root}/{SHARD}"

    def get_range(start, stop):
        return fetch(f"{url}?range_start={start}", start, stop)

    header_len = struct.unpack("<Q", get_range(0, 8))[0]
    payload_start = 8 + header_len
    header = json.loads(get_range(8, payload_start))
    entries = [(key, value) for key, value in header.items() if key.startswith(WEIGHT_PREFIXES)]
    entries.sort(key=lambda entry: entry[1]["data_offsets"][0])
    start = entries[0][1]["data_offsets"][0]
    stop = start
    compact_header = {}
    for key, value in entries:
        lower, upper = value["data_offsets"]
        if lower != stop:
            raise ValueError("The expected contiguous vision weights have changed")
        compact_header[key] = dict(value, data_offsets=[lower - start, upper - start])
        stop = upper

    encoded = json.dumps(compact_header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    chunk_size = 16 * 1024 ** 2
    ranges = range(payload_start + start, payload_start + stop, chunk_size)
    pending = target.with_suffix(".part")
    with pending.open("wb") as handle, ThreadPoolExecutor(max_workers=6) as pool:
        handle.write(struct.pack("<Q", len(encoded)))
        handle.write(encoded)
        chunks = pool.map(get_range, ranges, [min(i + chunk_size, payload_start + stop) for i in ranges])
        for i, chunk in enumerate(chunks, 1):
            handle.write(chunk)
            if i % 5 == 0 or i == len(ranges):
                print(f"LLaVA vision weight chunks: {i}/{len(ranges)}", flush=True)
    pending.replace(target)


def download_images(n, seed):
    # Only the ZIP directory is needed to enumerate the entire validation split.
    url = f"{COCO}/zips/val2014.zip"
    response = requests.head(url, timeout=(15, 30))
    response.raise_for_status()
    size = int(response.headers["Content-Length"])
    end = fetch(url, size - 65557, size)
    offset = end.rindex(zipfile.stringEndArchive)
    _, _, _, _, count, length, start, _ = struct.unpack_from("<4s4H2IH", end, offset)
    if start == 0xFFFFFFFF:
        marker, _, zip64_start, _ = struct.unpack_from("<4sIQI", end, offset - 20)
        if marker != b"PK\x06\x07":
            raise ValueError("COCO ZIP64 locator is missing")
        zip64 = struct.unpack_from("<4sQ2H2I4Q", end, zip64_start - (size - len(end)))
        if zip64[0] != b"PK\x06\x06":
            raise ValueError("COCO ZIP64 directory record is missing")
        count, length, start = zip64[-3:]
    directory = fetch(url, start, start + length)
    # A standalone central directory suffices for ZipFile.namelist().
    record = struct.pack("<4s4H2IH", zipfile.stringEndArchive, 0, 0, count, count, length, 0, 0)
    with zipfile.ZipFile(io.BytesIO(directory + record)) as archive:
        names = sorted(Path(name).name for name in archive.namelist()
                       if re.fullmatch(r"val2014/COCO_val2014_\d{12}\.jpg", name))
    if len(names) != 40504:
        raise ValueError(f"Expected 40504 validation images, found {len(names)}")
    selected = random.Random(seed).sample(names, n)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    def download(name):
        path = IMAGE_DIR / name
        if not path.is_file():
            data = fetch(f"{COCO}/val2014/{name}")
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
            pending = path.with_suffix(".part")
            pending.write_bytes(data)
            pending.replace(path)

    with ThreadPoolExecutor(max_workers=12) as pool:
        for i, _ in enumerate(pool.map(download, selected), 1):
            if i % 50 == 0 or i == n:
                print(f"COCO val2014 images: {i}/{n}", flush=True)
    manifest = {"source": url, "population": len(names), "seed": seed, "images": selected}
    (IMAGE_DIR.parent / "coco_val2014_sample.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", choices=("model", "images"))
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.asset == "model":
        download_model()
    else:
        download_images(args.n, args.seed)
