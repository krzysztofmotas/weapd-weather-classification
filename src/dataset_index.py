import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HASH_SIZE = 16


def difference_hash(image):
    gray = image.convert("RGB").convert("L")
    small = gray.resize((HASH_SIZE + 1, HASH_SIZE), Image.Resampling.LANCZOS)
    pixels = np.asarray(small, dtype=int)
    return np.packbits(pixels[:, 1:] > pixels[:, :-1])


def describe_image(path):
    with Image.open(path) as image:
        width, height = image.size
        row = {
            "path": f"{path.parent.name}/{path.name}",
            "label": path.parent.name,
            "format": image.format,
            "mode": image.mode,
            "width": width,
            "height": height,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        image.draft("RGB", (256, 256))
        row["dhash"] = difference_hash(image)
    return row


def build_index(root, workers=6):
    paths = sorted(Path(root).glob("*/*.jpg"))
    with ThreadPoolExecutor(workers) as pool:
        return pd.DataFrame(pool.map(describe_image, paths))


def find_similar_pairs(index, max_distance):
    hashes = np.stack(index["dhash"]).view(np.uint64)
    pairs = []
    for i in range(len(hashes) - 1):
        distances = np.bitwise_count(hashes[i + 1:] ^ hashes[i]).sum(axis=1)
        for j in np.flatnonzero(distances <= max_distance):
            pairs.append((i, i + 1 + j, int(distances[j])))
    return pd.DataFrame(pairs, columns=["a", "b", "distance"])


def group_similar(size, pairs):
    parent = list(range(size))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in zip(pairs["a"], pairs["b"]):
        root_a, root_b = find(a), find(b)
        parent[max(root_a, root_b)] = min(root_a, root_b)
    return np.array([find(i) for i in range(size)])
