"""Label- and detector-blind screening of every candidate before assignment.

The query graph is undirected. Any component touching historical material is
discarded in full. Geometry uses 32x32 grayscale thumbnails, never model outputs.
"""

from __future__ import annotations

import json
from bisect import insort
from collections import Counter, defaultdict

import cv2
import numpy as np

from . import local
from .assets import SEED, ordered, sha
from .catalog import (
    DARK_GAP,
    HISTORY,
    HISTORY_SHA,
    SPLITS,
    SRC,
    digest,
    earlier,
    encode,
    nearest,
    write_once,
)

RULES = {
    "thumbnail_side": 32,
    "mirror": True,
    "center_crop_trim_each_side": 2,
    "phash_max": 7,
    "dhash_max": 8,
    "mae_max": 7.0,
    "strong_corr_min": 0.982,
    "relaxed_phash": 12,
    "relaxed_dhash": 14,
    "shortlisted_corr": 0.95,
    "unconditional_corr": 0.98,
    "cropped_corr": 0.965,
    "dark_to_dark_corr": 0.90,
    "dark_shortlisted_corr": 0.84,
    "dark_gap_seconds_strictly_greater_than": DARK_GAP,
    "discard_transitive_prior": True,
    "scene_shortlisted_corr": 0.87,
    "scene_unconditional_corr": 0.93,
    "scene_phash": 14,
    "scene_dhash": 16,
}
ACTIVE = ("afw", "pascal", "mmd", "oi")
BATCH = 32


def read():
    if sha(HISTORY) != HISTORY_SHA:
        raise ValueError("Changed pre-existing archive")
    with np.load(HISTORY, allow_pickle=False) as h:
        prior = list(zip(h["sha"].astype("U64"), h["pix"].astype("U64"), strict=True))
        thumbnails = h["thumb"]
    prev = json.loads((SRC / "prior.json").read_bytes())
    for rec, (h, p) in zip(earlier(), prev[:4064], strict=True):
        if rec[3:] != (h, p):
            raise ValueError("Changed preceding release")
    prior.extend(prev)
    history = np.concatenate(
        [thumbnails, np.load(SRC / "prior.npy", allow_pickle=False)]
    )
    if len(history) != len(prior) or len(prior) != 77550:
        raise ValueError("History size mismatch")
    darkness = np.zeros(len(history), bool)
    earlier_names = set()
    for i, (_, s, k, h, p) in enumerate(earlier()):
        darkness[73310 + i] = s == "dark"
        earlier_names.add((s, k))
    rows = []
    thumbs = []
    stats = {}
    for s in SPLITS:
        c = json.loads((SRC / (s + ".json")).read_bytes())
        t = np.load(SRC / (s + ".npy"), allow_pickle=False)
        if len(t) != len(c["rows"]):
            raise ValueError("Mismatched input")
        stats[s] = {"eligible": len(t), "excluded_before_screen": c["exclusions"]}
        rows.extend((s, v) for v in c["rows"])
        thumbs.append(t)
    return prior, history, darkness, earlier_names, rows, np.concatenate(thumbs), stats


def hashes(t):
    """63 DCT median bits, and a horizontal 9x8 difference hash."""
    dct = cv2.dct(t.astype("f"))[:8, :8].ravel()[1:]
    ph = np.packbits(np.r_[False, dct > np.median(dct)]).view("u8")[0]
    side = cv2.resize(t, (9, 8), interpolation=cv2.INTER_AREA)
    dh = np.packbits(side[:, 1:] > side[:, :-1]).view("u8")[0]
    return ph, dh


def normalized(x):
    a = x.reshape(len(x), -1).astype("f")
    a -= a.mean(1, keepdims=True)
    a /= np.sqrt(np.einsum("ij,ij->i", a, a)).clip(1.0e-8)[:, None]
    return a


def crops(x):
    trim = RULES["center_crop_trim_each_side"]
    return np.stack(
        [
            cv2.resize(
                t[trim:-trim, trim:-trim], (32, 32), interpolation=cv2.INTER_LINEAR
            )
            for t in x
        ]
    )


def relative(q, r, qdark, rdark, prior=False, scenes=None):
    """Return historical-hit query IDs or undirected edges within the new pool."""
    hits = set()
    nr = len(r)
    if not len(q) or not nr:
        return hits
    if not prior and len(q) != nr:
        raise ValueError("Wrong candidate count")

    def record(near, i):
        if prior:
            hits.update((np.flatnonzero(near.any(axis=1)) + i).tolist())
        else:
            a, b = near.nonzero()
            for u, v in zip((a + i).tolist(), b.tolist(), strict=True):
                if u != v:
                    hits.add((min(u, v), max(u, v)))

    rp, rd = np.asarray([hashes(t) for t in r], "u8").T
    normalized_reference = normalized(r)
    for flipped, view in enumerate((q, q[:, :, ::-1])):
        p, d = np.asarray([hashes(t) for t in view], "u8").T
        for i in range(0, len(q), BATCH):
            sl = slice(i, i + BATCH)
            corr = normalized(view[sl]) @ normalized_reference.T
            ph = np.bitwise_count(p[sl, None] ^ rp[None, :])
            dh = np.bitwise_count(d[sl, None] ^ rd[None, :])
            narrow = (ph <= RULES["phash_max"]) | (dh <= RULES["dhash_max"])
            relaxed = (ph <= RULES["relaxed_phash"]) | (dh <= RULES["relaxed_dhash"])
            near = (corr >= RULES["unconditional_corr"]) | (
                relaxed & (corr >= RULES["shortlisted_corr"])
            )
            near |= narrow & (corr >= RULES["strong_corr_min"])
            if scenes is not None or prior:
                related = (
                    (~qdark[sl, None])
                    & (~rdark[None, :])
                    & (
                        (corr >= RULES["scene_unconditional_corr"])
                        | (
                            (corr >= RULES["scene_shortlisted_corr"])
                            & (
                                (ph <= RULES["scene_phash"])
                                | (dh <= RULES["scene_dhash"])
                            )
                        )
                    )
                )
                if prior:
                    near |= related
                elif scenes is not None:
                    for u, v in zip(*related.nonzero(), strict=True):
                        a, b = int(i + u), int(v)
                        if a != b:
                            scenes.add((min(a, b), max(a, b)))
            near |= (qdark[sl, None] & rdark[None, :]) & (
                (corr >= RULES["dark_to_dark_corr"])
                | (relaxed & (corr >= RULES["dark_shortlisted_corr"]))
            )
            a, b = np.where(narrow & ~near)
            for j in range(0, len(a), 512):
                u = a[j : j + 512]
                v = b[j : j + 512]
                mae = np.abs(view[i + u].astype("i2") - r[v]).mean((1, 2))
                near[u, v] |= mae <= RULES["mae_max"]
            record(near, i)
        print(
            "Visual screen",
            len(q),
            nr,
            "flip",
            flipped,
            "hits/edges",
            len(hits),
            flush=True,
        )
    # Cropped query against reference and, for different pools, the reciprocal.
    # A transposed self-comparison already supplies the reciprocal in-pool.
    qc = crops(q)
    for view in (qc, qc[:, :, ::-1]):
        for i in range(0, len(view), BATCH * 2):
            mat = normalized(view[i : i + BATCH * 2]) @ normalized_reference.T
            record(mat >= RULES["cropped_corr"], i)
    if prior:
        del normalized_reference
        normalized_reference = normalized(crops(r))
        for view in (q, q[:, :, ::-1]):
            for i in range(0, len(q), BATCH * 2):
                mat = normalized(view[i : i + BATCH * 2]) @ normalized_reference.T
                record(mat >= RULES["cropped_corr"], i)
    print("After crop", len(q), nr, "hits/edges", len(hits), flush=True)
    return hits


def exact(rows, prior, names):
    old_files = {h for h, _ in prior}
    old_pixels = {p for _, p in prior}
    why = {}
    edges = set()
    seen = {}
    for i, (s, v) in enumerate(rows):
        if (s, v["id"]) in names:
            why[i] = "prior_id"
        elif v["sha256"] in old_files:
            why[i] = "prior_bytes"
        elif v["pixel_sha256"] in old_pixels:
            why[i] = "prior_pixels"
        for key in ("sha256", "pixel_sha256"):
            j = seen.setdefault((key, v[key]), i)
            if i != j:
                edges.add((j, i))
    return why, edges


def components(n, edges):
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in sorted(edges):
        u, v = find(i), find(j)
        parent[max(u, v)] = min(u, v)
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return groups


def choose(rows, why, edges):
    """Discard entire contaminated components. Keep one image per clean component."""
    kept = []

    def identifier(i):
        s, v = rows[i]
        return s + "/" + v["id"]

    lookup = {identifier(i): i for i in range(len(rows))}
    if len(lookup) != len(rows):
        raise ValueError("Repeated source ID")
    for block in components(len(rows), edges).values():
        if any(i in why for i in block):
            for i in block:
                why.setdefault(i, "transitive_prior")
            continue
        name = ordered([identifier(i) for i in block], "component")[0]
        for i in block:
            if i == lookup[name]:
                kept.append(i)
            else:
                why[i] = "new_duplicate_component"
    # Enforce a strict inter-frame interval both within and across final panels.
    dark = {rows[i][1]["id"]: i for i in kept if rows[i][0] == "dark"}
    selected = []
    for k in ordered(dark, "dark"):
        i = dark[k]
        v = rows[i][1]
        if v["gap"] <= DARK_GAP:
            raise ValueError("Historical time collision")
        if selected and nearest(selected, v["offset"]) <= DARK_GAP:
            why[i] = "new_time_window"
            continue
        insort(selected, v["offset"])
    return [i for i in kept if i not in why]


def stratum(s, r):
    if s == "oi":
        return "positive" if r["verified"] else "negative"
    n = "multi" if sum(r["valid"]) > 1 else "single_or_ignore"
    if s != "mmd":
        return n
    unmasked = sum(c == "face_no_mask" for c in r["classes"])
    return n + (
        "/uncovered"
        if unmasked == len(r["classes"])
        else "/mixed"
        if unmasked
        else "/covered"
    )


def partition(rows, kept, scene_parent):
    """Group by scene first. Use singletons to fill rounded 70% stratum targets."""
    by_scene = defaultdict(list)
    goals = Counter()

    def group(i):
        s, r = rows[i]
        return s, stratum(s, r)

    for i in kept:
        by_scene[scene_parent[i]].append(i)
        goals[group(i)] += 1
    primary = Counter()
    roles = [defaultdict(list), defaultdict(list)]
    singles = defaultdict(dict)
    scene_tags = {}
    for block in by_scene.values():
        names = sorted(rows[i][0] + "/" + rows[i][1]["id"] for i in block)
        tag = digest(encode(names))
        for i in block:
            scene_tags[i] = tag
        if len(block) == 1:
            singles[group(block[0])][tag] = block[0]
        else:
            # One draw for the entire component, shared across domains.
            which = int(
                int(digest(f"{SEED}/block/{tag}".encode()), 16) * 10 >= 7 * 2**256
            )
            for i in block:
                roles[which][rows[i][0]].append(i)
                if not which:
                    primary[group(i)] += 1
    for key, small in sorted(singles.items()):
        s, g = key
        keys = ordered(small, "assignment/" + s + "/" + g)
        n = max(0, min(len(keys), (7 * goals[key] + 5) // 10 - primary[key]))
        for role, subset in zip(roles, (keys[:n], keys[n:]), strict=True):
            role[s].extend(small[k] for k in subset)
    return roles, scene_tags


def geometric(rows, why, edges, scenes):
    result = json.loads(local.RESULT.read_bytes())
    if result["policy"] != local.POLICY or result["cache_sha256"] != sha(
        local.CACHE_FILE
    ):
        raise ValueError("Unrecognized geometric audit")
    lookup = {s + "/" + v["id"]: i for i, (s, v) in enumerate(rows)}
    counts = Counter()
    for x, y, level in result["pairs"]:
        if x.startswith("old/"):
            why.setdefault(lookup[y], "make_ml_local")
            counts["vs_prior"] += 1
            continue
        a, b = sorted([lookup[x], lookup[y]])
        if level == 2:
            edges.add((a, b))
            counts["within_strong"] += 1
        else:
            scenes.add((a, b))
            counts["within_weak"] += 1
    return {
        "sha256": sha(local.RESULT),
        "policy": local.POLICY,
        "shortlisted": result["shortlisted"],
        "pairs": dict(counts),
    }


def main():
    prior, reference, old_dark, old_names, rows, thumbs, stats = read()
    dark = np.asarray([s == "dark" for s, _ in rows])
    why, edges = exact(rows, prior, old_names)
    for i in relative(thumbs, reference, dark, old_dark, prior=True):
        why.setdefault(i, "prior_visual")
    scenes = set()
    edges.update(relative(thumbs, thumbs, dark, dark, scenes=scenes))
    local_audit = geometric(rows, why, edges, scenes)
    parent = {}
    for p, block in components(len(rows), edges | scenes).items():
        if any(i in why for i in block):
            for i in block:
                why.setdefault(i, "transitive_prior")
        for i in block:
            parent[i] = p
    kept = choose(rows, why, edges)
    dark_survivors = [i for i in kept if dark[i]]
    for i in dark_survivors:
        why[i] = "domain_too_few_scenes"
    roles, tags = partition(rows, [i for i in kept if not dark[i]], parent)
    chosen = [{i for seq in role.values() for i in seq} for role in roles]
    selected = chosen[0] | chosen[1]
    if (
        len(selected) + len(why) != len(rows)
        or selected.intersection(why)
        or chosen[0] & chosen[1]
        or {tags[i] for i in chosen[0]} & {tags[i] for i in chosen[1]}
        or any(i in selected and j in selected for i, j in edges)
    ):
        raise ValueError("Independence failure")
    counts = Counter()
    for i, j in edges:
        counts["+".join(sorted((rows[i][0], rows[j][0])))] += 1
    for s in SPLITS:
        stats[s]["excluded_screen"] = dict(
            Counter(reason for i, reason in why.items() if rows[i][0] == s)
        )
        stats[s]["selected"] = [len(role[s]) for role in roles]
        if (
            sum(stats[s]["excluded_screen"].values()) + sum(stats[s]["selected"])
            != stats[s]["eligible"]
        ):
            raise ValueError("Inconsistent audit totals")
        print(s, stats[s], flush=True)

    def freeze(role):
        return {
            s: {
                rows[i][1]["id"]: {"sha256": rows[i][1]["sha256"], "scene": tags[i]}
                for i in role[s]
            }
            for s in ACTIVE
        }

    info = {
        "rules": RULES,
        "domains": stats,
        "edge_counts": dict(counts),
        "local_geometric": local_audit,
        "discarded_dark_survivors": len(dark_survivors),
        "loose_edges_before_selection": len(scenes - edges),
        "cross_domain_scene_overlap": sum(
            rows[i][0] != rows[j][0] and i in selected and j in selected
            for i, j in scenes
        ),
        "catalog_sha256": {
            p.name: sha(p)
            for p in sorted(SRC.iterdir())
            if p.suffix in (".npy", ".json")
        },
    }
    write_once(
        DATA_PATH,
        encode(
            {"stats": info, "primary": freeze(roles[0]), "confirm": freeze(roles[1])}
        ),
    )


DATA_PATH = SRC.parent / "assignment.json"
if __name__ == "__main__":
    main()
