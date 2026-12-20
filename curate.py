"""Curate training records only. Nothing here uses evaluation errors for selection."""

import csv
import hashlib
import json
import tarfile
from collections import Counter
from pathlib import Path

from dataset import partitions
from engine import DATA, REPORTS, np, unit

BINS = [0, 18, 30, 50, 70, 111]


def archive_audit():
    first = {}
    conflicts = set()
    total = 0
    with tarfile.open(DATA / "agedb.tar.gz", "r|gz") as archive:
        for entry in archive:
            if not entry.isfile() or not entry.name.endswith(".jpg"):
                continue
            path = Path(entry.name)
            label = path.parent.name, int(path.stem.rsplit("_", 2)[1])
            key = hashlib.sha256(archive.extractfile(entry).read()).hexdigest()
            if first.setdefault(key, label) != label:
                conflicts.add(key)
            total += 1
    return (
        list(first),
        conflicts,
        {
            "archive_images": total,
            "unique_images": len(first),
            "duplicate_files": total - len(first),
            "conflicting_hashes": len(conflicts),
        },
    )


def duplicates(v, keys, split=None):
    """Require evidence of duplicate pixels as well as very similar face features."""
    x = unit(v)
    for i in range(0, len(keys), 384):
        sims = x[i : i + 384] @ x.T
        left, right = np.where(sims >= 0.88)
        for a, b in zip(left + i, right):
            if a >= b or (split is not None and split[a] == split[b]):
                continue
            distance = int(np.unpackbits(keys[a] ^ keys[b]).sum())
            if distance <= 8 or (distance <= 16 and sims[a - i, b] >= 0.97):
                yield a, b


def overlap_mask(v, keys, tr):
    """Quarantine training copies only. Compare content without accessing holdout labels."""
    is_train = np.zeros(len(v), bool)
    is_train[tr] = True
    blocked = np.zeros(len(v), bool)
    for a, b in duplicates(v, keys, split=is_train):
        blocked[a if is_train[a] else b] = True
    return blocked[tr]


def decisions(ids, ages, v, keys, score, conflict):
    """Only pass training rows. Keep one best detection if metadata agrees."""
    status = np.full(len(ids), "keep", dtype="<U24")
    status[score <= 0] = "no_detection"
    status[conflict] = "inconsistent_metadata"
    edges = list(duplicates(v, keys))
    for a, b in edges:
        if ids[a] != ids[b] or ages[a] != ages[b]:
            status[[a, b]] = "ambiguous_pair"
    for a, b in edges:
        if status[a] == status[b] == "keep":
            status[b if score[a] >= score[b] else a] = "near_duplicate"
    return status


def sample_weights(ages, ids):
    group = np.digitize(ages, BINS[1:-1])
    age_counts = np.bincount(group)[group]
    _, idx, counts = np.unique(ids, return_inverse=True, return_counts=True)
    w = (np.median(age_counts) / age_counts) ** 0.4 * (np.median(counts) / counts[idx]) ** 0.25
    w = np.clip(w, 0.5, 3.0)
    return w / w.mean()


def curate():
    hashes, conflicts, summary = archive_audit()
    with np.load(DATA / "portraits.npz") as f:
        if not np.array_equal(f["hashes"], hashes):
            raise ValueError("Archive and feature cache do not match")
        tr = partitions(f["ids"])[0]
        if not np.array_equal(tr, f["train_rows"]):
            raise ValueError("Paired-view features must only come from train identities")
        overlap = overlap_mask(f["v"], f["dhash"], tr)
        ids, ages, v, keys, score, digests = [
            f[k][tr] for k in ("ids", "ages", "v", "dhash", "score", "hashes")
        ]
    status = decisions(ids, ages, v, keys, score, np.isin(digests, list(conflicts)))
    status[overlap] = "split_overlap"
    use = status == "keep"
    w = np.zeros(len(tr))
    w[use] = sample_weights(ages[use], ids[use])
    aliases = np.unique(ids, return_inverse=True)[1]
    with (DATA / "portrait_train.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["row", "sha256", "subject_index", "age", "status", "weight"])
        writer.writerows(zip(tr, digests, aliases, ages, status, w))
    np.savez(DATA / "curated.npz", rows=tr[use], weights=w[use], hashes=digests[use])
    summary.update(
        train_images=len(tr),
        train_subjects=len(np.unique(ids)),
        decisions=dict(Counter(status.tolist())),
        train_subjects_kept=len(np.unique(ids[use])),
        bin_edges=BINS,
        before=np.histogram(ages, BINS)[0].tolist(),
        after=np.histogram(ages[use], BINS)[0].tolist(),
        weighted=np.histogram(ages, BINS, weights=w)[0].round(1).tolist(),
    )
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "curation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    curate()
