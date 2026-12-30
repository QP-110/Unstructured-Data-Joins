"""Prepare CUB-200-2011 and frozen CLIP features for v4 five-split runs."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "cub200_join"
RAW = DATA / "CUB_200_2011"
SEEDS = [11, 29, 47, 83, 101]
SPLITS = ("train_fit", "train_es", "train_platt", "val_route", "test_blind")


def write_csv(path: Path, header: list[str], records: list[tuple]) -> str:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(records)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_rows() -> None:
    image_rows = []
    with (RAW / "images.txt").open() as f:
        for line in f:
            image_id, rel = line.strip().split(maxsplit=1)
            image_rows.append((image_id, rel))
    labels = {a: b for a, b in (line.split() for line in (RAW / "image_class_labels.txt").read_text().splitlines())}
    classes = {a: b for a, b in (line.split(maxsplit=1) for line in (RAW / "classes.txt").read_text().splitlines())}
    assert len(image_rows) == 11788 and len(classes) == 200 and len(labels) == 11788
    class_name_to_id = {name: int(cid) for cid, name in classes.items()}
    by_class: dict[str, list[tuple[str, str]]] = {c: [] for c in classes.values()}
    for image_id, rel in image_rows:
        cls = classes[labels[image_id]]
        path = (RAW / "images" / rel).resolve()
        assert path.is_file()
        by_class[cls].append((f"{class_name_to_id[cls]}_{image_id}", str(path)))

    rng = np.random.default_rng(20261229)
    left, right = [], []
    members = {s: {"left_ids": [], "right_ids": [], "classes": []} for s in SPLITS}
    pairs = {s: [] for s in SPLITS}
    # Per class: split images into non-overlapping A/B pools, then allocate
    # each side to all five splits. Thus no image ID can cross sides or splits.
    for cls, items in sorted(by_class.items()):
        items = list(items)
        rng.shuffle(items)
        cut = len(items) // 2
        sides = [items[:cut], items[cut:]]
        for side_idx, side in enumerate(sides):
            rng.shuffle(side)
            chunks = np.array_split(np.asarray(side, dtype=object), len(SPLITS))
            for split, chunk in zip(SPLITS, chunks):
                records = [(str(x[0]), str(x[1])) for x in chunk]
                dest = left if side_idx == 0 else right
                dest.extend(records)
                field = "left_ids" if side_idx == 0 else "right_ids"
                members[split][field].extend(x[0] for x in records)
                if records:
                    members[split]["classes"].append(cls)
        for split in SPLITS:
            ls = [x for x in members[split]["left_ids"] if x in {i for i, _ in sides[0]}]
            rs = [x for x in members[split]["right_ids"] if x in {i for i, _ in sides[1]}]
            # Keep all within-class cross-side positives. CUB classes have
            # enough examples for nonempty partitions at this split ratio.
            pairs[split].extend((li, rj, 1) for li in ls for rj in rs)

    # Sparse negatives are unnecessary for ranking; every candidate list is
    # the split's complete same-class cross product used as join truth.
    OUT.mkdir(parents=True, exist_ok=True)
    hashes = {
        "left.csv": write_csv(OUT / "left.csv", ["id", "payload"], left),
        "right.csv": write_csv(OUT / "right.csv", ["id", "payload"], right),
    }
    for split in SPLITS:
        hashes[f"{split}.csv"] = write_csv(OUT / f"{split}.csv", ["left_id", "right_id", "label"], pairs[split])
    (OUT / "split_members.json").write_text(json.dumps(members, indent=2), encoding="utf-8")
    hashes["split_members.json"] = hashlib.sha256((OUT / "split_members.json").read_bytes()).hexdigest()
    manifest = {"dataset": "CUB-200-2011", "classes": 200, "images": 11788,
                "left_count": len(left), "right_count": len(right),
                "positive_pairs": {s: len(pairs[s]) for s in SPLITS},
                "split_seed": 20261229, "sha256": hashes}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Cache exactly the same normalized ViT-B/32 representation used by Pet.
    import torch
    from spatial_join_v2.embeddings import encode_modality
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for CUB feature extraction")
    for name, records in (("left", left), ("right", right)):
        emb, digest = encode_modality("image", [p for _, p in records],
                                      model_name="openai/clip-vit-base-patch32",
                                      cache_dir=DATA / "cache_emb", device="cuda")
        assert emb.shape == (len(records), 512)
        assert np.max(np.abs(np.linalg.norm(emb, axis=1) - 1)) < 1e-5
        np.save(OUT / f"{name}_clip_vit_b32.npy", emb)
        manifest[f"{name}_embedding_cache_key"] = digest
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    make_rows()
