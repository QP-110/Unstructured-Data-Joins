from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASET = os.environ.get("V3_HARD_ER_DATASET", "Walmart_Amazon")
OUT = ROOT / "results_v3" / ("hard_er_dataset" if DATASET == "Walmart_Amazon" else "hard_er_dataset_abt_buy")
HF_ROOT = Path.home() / ".cache" / "huggingface" / "hub" / "datasets--lighteval--EntityMatching" / "snapshots"


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def entity_id(side: str, text: str) -> str:
    return side + "_" + hashlib.sha256(norm(text).encode("utf-8")).hexdigest()[:24]


class UnionFind:
    def __init__(self): self.parent = {}
    def find(self, x):
        self.parent.setdefault(x, x)
        if self.parent[x] != x: self.parent[x] = self.find(self.parent[x])
        return self.parent[x]
    def union(self, a, b): self.parent[self.find(a)] = self.find(b)


def main():
    snapshots = sorted(HF_ROOT.glob(f"*/{DATASET}")) if HF_ROOT.exists() else []
    local_download = ROOT / "results_v3" / "hard_er_dataset" / "abt_source" / DATASET
    if local_download.exists(): snapshots.append(local_download)
    if not snapshots:
        try:
            from huggingface_hub import hf_hub_download
            cache = Path.home() / ".cache" / "huggingface" / "hub" / "datasets--lighteval--EntityMatching"
            for split in ("train", "validation", "test"):
                hf_hub_download("lighteval/EntityMatching", f"{DATASET}/{split}-00000-of-00001.parquet",
                                repo_type="dataset", local_dir=str(cache / "downloads"))
            snapshots = [cache / "downloads" / "Walmart_Amazon"]
        except Exception as exc:
            raise RuntimeError(f"Walmart-Amazon mirror is unavailable: {exc}") from exc
    dataset = next((p for p in snapshots if list(p.glob("train-*.parquet"))), snapshots[0])
    frames = []
    source_hashes = {}
    for split in ("train", "validation", "test"):
        file = next(dataset.glob(f"{split}-*.parquet"))
        source_hashes[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
        frame = pd.read_parquet(file)[["productA", "productB", "same"]].copy()
        frame["source_split"] = split
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data["left_id"] = [entity_id("L", x) for x in data["productA"]]
    data["right_id"] = [entity_id("R", x) for x in data["productB"]]
    data["label"] = data["same"].astype(int)

    uf = UnionFind()
    for row in data.itertuples(index=False):
        uf.find(row.left_id); uf.find(row.right_id)
        if bool(row.same): uf.union(row.left_id, row.right_id)
    components = sorted({uf.find(x) for x in list(data.left_id) + list(data.right_id)})
    component_members = {component: {"left": set(), "right": set()} for component in components}
    for lid, rid in zip(data.left_id, data.right_id):
        component_members[uf.find(lid)]["left"].add(lid)
        component_members[uf.find(rid)]["right"].add(rid)
    # Greedy deterministic allocation balances object counts while preserving
    # positive-match components as indivisible units.
    buckets = ("train_fit", "train_es", "train_platt", "val_route", "test_blind")
    assignment, members = {}, {name: {"left_ids": set(), "right_ids": set()} for name in buckets}
    for component in components:
        value = int(hashlib.sha256(("walmart-amazon-v3:" + component).encode()).hexdigest()[:8], 16) % 10
        chosen = buckets[0] if value < 6 else buckets[value - 5]
        assignment[component] = chosen
        members[chosen]["left_ids"].update(component_members[component]["left"])
        members[chosen]["right_ids"].update(component_members[component]["right"])
    rows_by_split = {name: [] for name in buckets}
    for row in data.itertuples(index=False):
        left_split = assignment[uf.find(row.left_id)]
        right_split = assignment[uf.find(row.right_id)]
        if int(row.label) == 1 and left_split != right_split:
            raise AssertionError("positive-match component split across buckets")
        if left_split == right_split:
            rows_by_split[left_split].append({"left_id": row.left_id, "right_id": row.right_id, "label": int(row.label)})

    OUT.mkdir(parents=True, exist_ok=True)
    left_payload = {entity_id("L", x): str(x) for x in data.productA}
    right_payload = {entity_id("R", x): str(x) for x in data.productB}
    for side, payloads in (("left", left_payload), ("right", right_payload)):
        ids = sorted(payloads)
        with (OUT / f"{side}.csv").open("w", encoding="utf-8", newline="") as stream:
            import csv
            writer = csv.DictWriter(stream, fieldnames=("id", "payload")); writer.writeheader()
            for uid in ids: writer.writerow({"id": uid, "payload": payloads[uid]})
    pair_counts, positive_counts = {}, {}
    for split, rows in rows_by_split.items():
        if not rows:
            raise RuntimeError(f"entity-disjoint component allocation left {split} empty")
        with (OUT / f"{split}.csv").open("w", encoding="utf-8", newline="") as stream:
            import csv
            writer = csv.DictWriter(stream, fieldnames=("left_id", "right_id", "label")); writer.writeheader(); writer.writerows(rows)
        pair_counts[split] = len(rows); positive_counts[split] = sum(x["label"] for x in rows)
        members[split] = {"left_ids": sorted(members[split]["left_ids"]), "right_ids": sorted(members[split]["right_ids"])}
    (OUT / "split_members.json").write_text(json.dumps(members, indent=2) + "\n", encoding="utf-8")
    manifest = {"dataset": DATASET.replace("_", "-") + " product entity resolution", "source": f"lighteval/EntityMatching {DATASET} parquet mirror (DeepMatcher benchmark)",
                "source_snapshot": str(dataset), "source_sha256": source_hashes,
                "input_rows": len(data), "input_positive_rows": int(data.label.sum()),
                "split_policy": "positive-match connected-component hash assignment at nominal 60/10/10/10/10; pair rows retained only when both endpoints belong to the same component bucket; exact text IDs deduplicated within table",
                "split_pair_counts": pair_counts, "split_positive_counts": positive_counts,
                "split_members": {k: {"left": len(v["left_ids"]), "right": len(v["right_ids"])} for k, v in members.items()},
                "note": "Official source train/validation/test boundaries are not used as final evaluation boundaries because source splits share product objects. This derived benchmark re-partitions all public rows by entity components before model training."}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"pairs": pair_counts, "positives": positive_counts, "manifest": str(OUT / 'manifest.json')}, indent=2))


if __name__ == "__main__": main()
