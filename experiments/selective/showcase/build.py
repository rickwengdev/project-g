"""Create an offline viewer. No images or per-frame predictions are committed."""

import base64
import hashlib
import json
from zipfile import ZipFile

from experiments.single.dataset import VAL

from ..common import BASE, HERE, OUT, digest, save

DEST = BASE / "output/selective/private"
REPORT = OUT / "showcase"


def build():
    path = OUT / "examples/examples.json"
    src = json.loads(path.read_text())
    stats = json.loads((OUT / "exploratory_eval/cutoffs.json").read_text())
    numbers = json.loads((OUT / "explore/warm_dynamic.json").read_text())
    labels = {
        "y7": "YOLOv7 單次",
        "quartet_vote": "四路投票",
        "quartet_dynamic": "四路動態融合",
    }
    src["summary"] = {
        a: {
            "name": labels[a],
            "ap": numbers[a]["ap50"],
            "strict": numbers[a]["ap75"],
            "totals": stats["totals"][a],
        }
        for a in labels
    }
    with ZipFile(VAL) as z:
        for record in src["examples"]:
            raw = z.read(record["zip_member"])
            if hashlib.sha256(raw).hexdigest() != record["sha256"]:
                raise ValueError("Example mismatch")
            record["src"] = "data:image/jpeg;base64," + base64.b64encode(raw).decode()
            for a, p in record["pred"].items():
                for b, c in src["cutoffs"][a].items():
                    keep = [r for r in p if r["xywhscore"][4] > c]
                    if (
                        sum(r["status"] == "tp" for r in keep)
                        != record["by_budget"][b][a]["tp"]
                    ):
                        raise ValueError("Wrong cut")
    template = HERE / "showcase/view.html"
    html = template.read_text().replace(
        "__MEASUREMENTS__",
        json.dumps(
            src, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).replace("</", "<\\/"),
    )
    DEST.mkdir(parents=True, exist_ok=True)
    dest = DEST / "explorer.html"
    dest.write_text(html)
    save(
        REPORT / "viewer.json",
        {
            "generator_sha": digest(__file__),
            "template_sha": digest(template),
            "content_sha": digest(path),
            "local_viewer_sha": digest(dest),
            "examples": len(src["examples"]),
            "scope": "Local WIDER public development viewer. Source JPEGs from data/val.zip remain local.",
        },
    )
    print(dest, dest.stat().st_size)


if __name__ == "__main__":
    build()
