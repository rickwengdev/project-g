"""Separate L4 WIDER package for the two frozen DFL17 releases, no implicit cloud calls."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from zipfile import ZipFile

from experiments.selective import runtime
from experiments.selective.common import digest, save
from experiments.selective.public import catalog, pg_metrics, pg_models, results

from . import models, study

LOCK = "aed5bce87fd1ce4bd4654b5e53433f9de9bcf37347aa00cb05c03e3195b0ff17"


def packet(boxes=False):
    if digest(study.FREEZE) != LOCK:
        raise ValueError("Heavy model freeze changed")
    locked = study.verify()
    protocol = catalog.definition()
    protocol["lock"] = LOCK
    protocol["description"] = (
        "Independent public M/L check of fixed 17-bin DFL transfers"
    )
    files = catalog.scoring_files()
    graphs = {}
    for k in models.KEYS:
        entry = locked["models"][k]
        graph = {
            key: entry[key]
            for key in (
                "key",
                "family",
                "mode",
                "source",
                "decoder",
                "base",
                "conv_mac",
                "total_mac",
            )
        }
        for a in pg_models.METHODS:
            arm = entry[a]
            graph[a] = {key: arm[key] for key in ("abstain", "sha256", "changes")}
            if not arm["abstain"]:
                patch = arm["patch"]
                graph[a].update(patch=patch, patch_sha256=arm["patch_sha256"])
                files[patch] = (study.PATCHES / patch).read_bytes()
        base = pg_models.recover(graph, models.source(k), files.__getitem__)
        for a in pg_models.active(graph):
            pg_models.physical(graph, a, base, files.__getitem__)
        graphs[k] = graph
    manifest = {
        "protocol": protocol,
        "protocol_sha256": pg_models.sha(catalog.canonical(protocol)),
        "order": list(models.KEYS),
        "models": graphs,
        "boxes": boxes,
    }
    files["public.json"] = catalog.canonical(manifest)
    return files, manifest


def pack(boxes=False):
    files, spec = packet(boxes)
    tag = f"heavy-{int(time.time())}"
    folder = models.DATA / "jobs" / tag
    folder.mkdir(parents=True, mode=0o700)
    job = runtime.pack(
        folder, files, ["pg_worker.py", "--seconds", "1250"], 1400, catalog.PACKAGES
    )
    script = folder / "remote.py"
    script.write_text(
        script.read_text().replace("Colab training process", "Heavy public validation")
    )
    compile(script.read_text(), "remote.py", "exec")
    with ZipFile(job) as z:
        if set(z.namelist()) != set(files) or any(
            z.read(k) != v for k, v in files.items()
        ):
            raise ValueError("Packet differs")
    record = {
        "tag": tag,
        "bytes": job.stat().st_size,
        "packet_sha256": digest(job),
        "remote_sha256": digest(script),
        "manifest_sha256": pg_models.sha(files["public.json"]),
        "protocol_sha256": spec["protocol_sha256"],
        "lock": LOCK,
        "boxes": boxes,
        "models": {k: pg_models.active(entry) for k, entry in spec["models"].items()},
    }
    save(folder / "packet.json", record)
    save(models.OUT / "packet.json", record)
    print(folder, record, flush=True)
    return folder


def _bound(folder):
    path = Path(folder).resolve()
    if not path.is_relative_to((models.DATA / "jobs").resolve()):
        raise ValueError("Expected a local heavy job folder")
    p = json.loads((path / "packet.json").read_text())
    if (
        p["tag"] != path.name
        or p["lock"] != LOCK
        or digest(path / "job.zip") != p["packet_sha256"]
        or digest(path / "remote.py") != p["remote_sha256"]
        or digest(study.FREEZE) != LOCK
    ):
        raise ValueError("Packet changed")
    return path, p


def ingest(folder):
    path, p = _bound(folder)
    snapshot = study.verify()
    keys, counts = results.references()
    with ZipFile(path / "results.zip") as archive:
        if any(Path(n).name != n for n in archive.namelist()):
            raise ValueError("Unexpected zip entries")
        header = json.loads(archive.read("receipt.json"))
        if (
            header["manifest_sha256"] != p["manifest_sha256"]
            or header["protocol_sha256"] != p["protocol_sha256"]
            or header["status"] != "complete"
            or header["boxes"] != p["boxes"]
            or header["order_sha256"] != pg_metrics.key_hash(keys)
            or set(header["completed"]) != set(models.KEYS)
        ):
            raise ValueError("Incomplete WIDER heavy evaluation")
        results.check_env(header["backend"])
        modes = set()
        for k, entry in snapshot["models"].items():
            result = header["completed"][k]
            results.validate_pair(entry, result, archive.read, keys, counts, p["boxes"])
            modes.add(result["input_sha256"])
        if len(modes) != 1:
            raise ValueError("Preprocessed tensors differ")
        header["results_sha256"] = digest(path / "results.zip")
        header["lock"] = LOCK
        save(models.OUT / "public.json", header)
    return header


def run(folder):
    """Explicit invocation only. The parent scheduler owns the exclusive runtime."""
    path, p = _bound(folder)
    if (path / "results.zip").exists():
        raise ValueError("Job already downloaded")
    tag = p["tag"]
    os.environ.update(COLAB_CLI_ASSIGN_RETRIES="0", COLAB_CLI_REQUEST_TIMEOUT="240")

    def usage(name):
        target = path / (name + ".txt")
        with target.open("w") as f:
            runtime.retry("usage", stdout=f)
        if "Active assignments: 0" not in target.read_text():
            raise RuntimeError("Another Colab assignment is active")

    usage("before")
    runtime.cli("new", "--gpu", "L4", "-s", tag)
    try:
        runtime.retry("upload", "-s", tag, path / "job.zip", "job.zip", timeout=800)
        try:
            runtime.cli(
                "exec",
                "-s",
                tag,
                "-f",
                path / "remote.py",
                "--timeout",
                1880,
                timeout=1950,
            )
        finally:
            runtime.retry(
                "download",
                "-s",
                tag,
                "projectg/results.zip",
                path / "results.zip",
                timeout=750,
            )
    finally:
        runtime.retry("stop", "-s", tag)
        usage("after")
    ingest(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("pack", "run", "ingest"))
    p.add_argument("--folder", type=Path)
    p.add_argument("--boxes", action="store_true")
    args = p.parse_args()
    if args.command == "pack":
        pack(args.boxes)
    elif args.folder is None:
        p.error("Supply --folder for the prepared package")
    elif args.command == "run":
        run(args.folder)
    else:
        ingest(args.folder)
