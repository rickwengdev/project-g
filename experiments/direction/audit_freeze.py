"""Verify the historical protocol at the pinned commits, without modifying any lock."""

import hashlib
import json
import subprocess

from .base import HERE, OUT, digest

REVISIONS = {
    "first": "9892554f7bfcfb668e0f53301f2f4e73c291c46d",
    "followup": "cbe6b6c4b17697de58a9cd8662757e8197a94193",
    "format": "7b85c5367f7fce19b2eb7819adec78ff41a27138",
}


def historical(repo, revision, path):
    return subprocess.check_output(["git", "show", f"{revision}:{path}"], cwd=repo)


def run():
    repo = HERE.parents[1]
    count = 0
    changed = []
    frozen = {}
    for key, filename in [
        ("first", "freeze.json"),
        ("followup", "followup_freeze.json"),
        ("format", "format_amendment.json"),
    ]:
        path = OUT / filename
        if historical(repo, REVISIONS[key], path.relative_to(repo)) != path.read_bytes():
            raise ValueError("Changed record " + filename)
        frozen[key] = json.loads(path.read_text())
    for key, item in frozen.items():
        if key == "format":
            files = {"experiments/direction/" + f: v for f, v in item["sha256"].items()}
        elif key == "followup":
            files = {item["module"]: item["script"]}
        else:
            files = item["sha256"]
        for path, expected in files.items():
            p = repo / path
            current = digest(p)
            if path.startswith("data/"):
                if current != expected:
                    raise ValueError("Changed local artifact " + path)
            else:
                content = historical(repo, REVISIONS[key], path)
                if hashlib.sha256(content).hexdigest() != expected:
                    raise ValueError("Historical mismatch " + path)
                if current != expected:
                    changed.append(path)
            count += 1
    if digest(OUT / "freeze.json") != frozen["followup"]["primary_freeze"]:
        raise ValueError("Broken receipt")
    allowed = {"experiments/direction/" + k + ".py" for k in ("public", "blind", "metrics", "rescore")}
    if not set(changed) <= allowed:
        raise ValueError("Changes outside the documented loader and CLI fixes")
    print("Verified", count, "sealed files and three records. Later changes:", sorted(changed))


if __name__ == "__main__":
    run()
