"""Prepare and audit public WIDER jobs. Only the explicit run command contacts Colab."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from zipfile import ZipFile

from experiments.selective import runtime

from . import catalog, results
from .pg_models import METHODS, active, digest, sha


def plan(snapshot, keys, boxes):
    verified = results.inventory(snapshot, boxes)
    entries = catalog.planned(snapshot)
    selected = {k: entries[k] for k in keys}
    count = sum(len(active(v)) for v in selected.values())
    spec = catalog.definition()
    return {
        "scope": "Public WIDER FACE validation, full physical-graph comparison. No historical AP or old prediction cache.",
        "freeze": catalog.LOCK,
        "protocol": spec,
        "protocol_sha256": sha(catalog.canonical(spec)),
        "boxes": boxes,
        "order": keys,
        "models": selected,
        "independent_files": sum(k != "y5p" for k in keys),
        "over_24G": [k for k in keys if entries[k]["total_mac"] > 24_000_000_000],
        "physical_by_arm": {
            a: sum(a in active(v) for v in selected.values())
            for a in ("base", *METHODS)
        },
        "physical_graphs": count,
        "abstentions": 4 * len(keys) - count,
        "physical_images": 3226 * count,
        "completed": [k for k in keys if k in verified],
        "todo": [k for k in keys if k not in verified],
    }


def pack(snapshot, keys, *, boxes=False, limit=4000, stream=False):
    if not keys or not 420 <= limit <= 10800:
        raise ValueError("Specify a nonempty model set and a 420–10800 second lease")
    files, manifest = catalog.make_packet(snapshot, keys, boxes)
    cmd = ["pg_worker.py", "--seconds", str(limit - 150)]
    if stream:
        cmd.append("--stream")
    tag = f"wider-{int(time.time())}-{os.getpid()}"
    folder = catalog.DATA / "jobs" / tag
    folder.mkdir(mode=0o700, parents=True)
    path = runtime.pack(folder, files, cmd, limit, catalog.PACKAGES)
    remote = folder / "remote.py"
    source = remote.read_text().replace("Colab training process", "WIDER evaluation")
    compile(source, "remote.py", "exec")
    remote.write_text(source)
    with ZipFile(path) as z:
        if set(z.namelist()) != set(files) or z.testzip() is not None:
            raise ValueError("Broken public packet")
        if any(z.read(k) != v for k, v in files.items()):
            raise ValueError("Packet drift")
    item = {
        "tag": tag,
        "keys": keys,
        "protocol_sha256": manifest["protocol_sha256"],
        "packet_sha256": digest(path),
        "remote_sha256": digest(remote),
        "bytes": path.stat().st_size,
        "uncompressed_bytes": sum(map(len, files.values())),
        "delta_bytes": sum(len(v) for k, v in files.items() if k.endswith(".xor")),
        "recipe_bytes": len(files.get("pruning.bin", b"")),
        "mat_bytes": sum(len(files[k]) for k in catalog.MATS),
        "limit": limit,
        "command": cmd,
        "boxes": boxes,
        "devices": ["L4"],
    }
    results.save(folder / "packet.json", item)
    print("prepared", folder, item, flush=True)
    return folder


def launch(folder):
    """Exclusive L4 job, checkpoint download in finally, then release before rescoring."""
    folder = Path(folder).resolve()
    if not folder.is_relative_to((catalog.DATA / "jobs").resolve()):
        raise ValueError("Expected local packet folder")
    info = json.loads((folder / "packet.json").read_text())
    tag = info["tag"]
    if (
        folder.name != tag
        or digest(folder / "remote.py") != info["remote_sha256"]
        or digest(folder / "job.zip") != info["packet_sha256"]
        or (folder / "results.zip").exists()
        or sha(catalog.canonical(catalog.definition())) != info["protocol_sha256"]
    ):
        raise ValueError("Stale or already used packet")
    os.environ.update(COLAB_CLI_ASSIGN_RETRIES="0", COLAB_CLI_REQUEST_TIMEOUT="240")

    def usage(when):
        path = folder / (when + ".txt")
        with path.open("w") as f:
            runtime.retry("usage", stdout=f)
        if "Active assignments: 0" not in path.read_text():
            raise RuntimeError("Another Colab assignment is active")

    usage("before")
    runtime.cli("new", "--gpu", "L4", "-s", tag)
    error = None
    try:
        runtime.retry("upload", "-s", tag, folder / "job.zip", "job.zip", timeout=800)
        try:
            runtime.cli(
                "exec",
                "-s",
                tag,
                "-f",
                folder / "remote.py",
                "--timeout",
                info["limit"] + 480,
                timeout=info["limit"] + 550,
            )
        except subprocess.SubprocessError as exc:
            error = exc
        finally:
            runtime.retry(
                "download",
                "-s",
                tag,
                "projectg/results.zip",
                folder / "results.zip",
                timeout=950,
            )
    finally:
        runtime.retry("stop", "-s", tag)
        usage("after")
        print("session released", tag, flush=True)
    receipt = results.ingest(folder)
    if error is not None:
        raise RuntimeError(
            "Worker failed. Complete pairs were validated before returning."
        ) from error
    return receipt


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "action", choices=("plan", "smoke", "mac", "pack", "run", "ingest", "summary")
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument("--keys", nargs="+")
    group.add_argument("--shard", help="One-based cost-balanced i/n subset, e.g. 1/3")
    p.add_argument(
        "--boxes",
        action="store_true",
        help="Also save FP32 xywh and independently rescore returned boxes",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=4000,
        help="Hard worker seconds, with a 150-second cooperative margin",
    )
    p.add_argument(
        "--stream",
        action="store_true",
        help="Regenerate identical FP32 blobs on CPU to minimize GPU memory",
    )
    p.add_argument("--folder", type=Path)
    p.add_argument("--draws", type=int, default=0)
    p.add_argument("--unit", choices=("event", "image"), default="event")
    p.add_argument("--iou", type=int, choices=(50, 75), default=50)
    args = p.parse_args()
    snap = catalog.freeze()
    keys = catalog.selection(snap, args.keys, args.shard)
    whole = not args.keys and not args.shard
    if args.folder is not None and args.action not in ("ingest", "run"):
        p.error("--folder is only accepted for ingest or run")
    if args.action == "ingest":
        if not args.folder:
            p.error("ingest needs --folder")
        return results.ingest(args.folder)
    if args.action == "smoke":
        from . import smoke

        return smoke.run(None if whole else keys)
    if args.action == "mac":
        from . import audit

        return audit.run(None if whole else keys)
    if args.action == "summary":
        from .summary import summarize

        return summarize(
            snap, keys, boxes=args.boxes, unit=args.unit, draws=args.draws, iou=args.iou
        )
    if args.action == "run" and args.folder:
        if not whole or args.boxes or args.stream:
            p.error("Use only --folder to launch a prepared packet")
        return launch(args.folder)
    state = plan(snap, keys, args.boxes)
    if args.action == "plan":
        target = "plan.json" if whole and not args.boxes else "plan_subset.json"
        results.save(catalog.OUT / target, state)
        print(
            json.dumps(
                {k: v for k, v in state.items() if k not in ("protocol", "models")},
                indent=2,
            )
        )
        return None
    todo = state["todo"]
    if not todo:
        print("No missing validated model groups")
        return None
    folder = pack(snap, todo, boxes=args.boxes, limit=args.limit, stream=args.stream)
    if args.action == "run":
        return launch(folder)
    return folder


if __name__ == "__main__":
    main()
