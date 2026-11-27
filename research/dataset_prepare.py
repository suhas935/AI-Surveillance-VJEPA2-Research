"""Audit CCTV inventory and generate source-disjoint manifests from reviewed labels."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import random
from research.dataset_inventory import inventory

SOURCE = ("fall", "grab", "gun", "hit", "kick", "lying down", "run", "sit", "stand", "sneak", "struggle", "throw", "walk")
TARGET = ("normal", "fighting", "running", "loitering", "crowding", "weapon_display", "falling", "suspicious")
SPLITS = ("train", "val", "test")

def source_label(row):
    parts = Path(row["relative_path"]).parts[:-1]
    matches = {p.lower().replace("_", " ").replace("-", " ").strip() for p in parts} & set(SOURCE)
    return next(iter(matches)) if len(matches) == 1 else ""

def audit(root):
    rows = inventory(root)
    return [dict(r, source_label=source_label(r), target_label="", source_video_id="", review_evidence="") for r in rows]

def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def prepare(rows, reviewed, seed=42, ratios=(.7, .15, .15)):
    if len(ratios) != 3 or any(x <= 0 for x in ratios) or abs(sum(ratios)-1) > 1e-9:
        raise ValueError("Three positive ratios summing to one required")
    current = {r["relative_path"]: r for r in rows}
    labels = {r["relative_path"]: r for r in reviewed}
    if not current or len(current) != len(rows) or len(labels) != len(reviewed) or current.keys() != labels.keys():
        raise ValueError("Reviewed CSV must cover every current video exactly once")
    if {r["source_label"] for r in rows} != set(SOURCE):
        raise ValueError("Expected all 13 source classes; check audit")
    groups = defaultdict(list)
    hashes = {}
    for path, row in sorted(current.items()):
        label = labels[path]
        if (label["sha256"] != row["sha256"] or label["source_label"] != row["source_label"]
                or row["file_size_bytes"] <= 0):
            raise ValueError(f"Changed or empty video: {path}")
        target = label["target_label"].strip()
        group = label["source_video_id"].strip()
        if target not in TARGET or not group or not label["review_evidence"].strip():
            raise ValueError(f"Missing reviewed target, provenance or evidence: {path}")
        digest = row["sha256"]
        if digest in hashes and hashes[digest] != (group, target):
            raise ValueError(f"Identical content has conflicting provenance or target: {path}")
        hashes[digest] = (group, target)
        groups[group].append(dict(row, target_label=target, source_video_id=group,
                                  review_evidence=label["review_evidence"], class_id=TARGET.index(target)))
    totals = Counter(r["target_label"] for g in groups.values() for r in g)
    if set(totals) != set(TARGET):
        raise ValueError("All eight targets require reviewed examples")
    for t in TARGET:
        if sum(any(r["target_label"] == t for r in g) for g in groups.values()) < 3:
            raise ValueError(f"Need at least three independent source groups for {t}")
    # Randomized deterministic tie breaking, then greedy class-balance objective.
    rng = random.Random(seed)
    order = sorted(groups)
    rng.shuffle(order)
    order.sort(key=lambda g: -len(groups[g]))
    counts = {s: Counter() for s in SPLITS}
    output = []
    for group in order:
        delta = Counter(r["target_label"] for r in groups[group])
        def cost(i):
            s = SPLITS[i]
            return sum(((counts[s][t]+n-ratios[i]*totals[t])**2 -
                        (counts[s][t]-ratios[i]*totals[t])**2)/totals[t] for t,n in delta.items())
        i = min(range(3), key=cost)
        s = SPLITS[i]
        counts[s].update(delta)
        output.extend(dict(r, split=s) for r in groups[group])
    if any(not counts[s][t] for s in SPLITS for t in TARGET):
        raise ValueError("Grouped stratification lacks class coverage; review groups or choose a documented alternative seed")
    return sorted(output, key=lambda r: r["relative_path"])

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--reviewed", type=Path)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    rows = audit(args.root)
    if not rows:
        p.error("No videos found")
    counts = Counter(r["source_label"] or "UNRESOLVED" for r in rows)
    if not args.reviewed:
        write_csv(args.out / "review_template.csv", rows)
        print(json.dumps({"observed_counts": counts, "missing": sorted(set(SOURCE)-set(counts)),
                          "paper_expected_per_class": 200}, indent=2))
        return
    with args.reviewed.open(encoding="utf-8-sig", newline="") as f:
        reviewed = list(csv.DictReader(f))
    manifest = prepare(rows, reviewed, args.seed)
    write_csv(args.out / "manifest.csv", manifest)
    for s in SPLITS:
        write_csv(args.out / (s+".csv"), [r for r in manifest if r["split"] == s])
    summary = {"protocol": "new reconstruction, not original split", "seed": args.seed,
               "ratios": [.7,.15,.15], "class_order": TARGET,
               "manifest_sha256": hashlib.sha256((args.out/"manifest.csv").read_bytes()).hexdigest(),
               "counts": {s: dict(Counter(r["target_label"] for r in manifest if r["split"]==s)) for s in SPLITS}}
    (args.out/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
