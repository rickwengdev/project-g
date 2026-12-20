"""Export the report's paged HTML with the local browser and preflight its dimensions."""

import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
CHROME = os.environ.get(
    "CHROME_BIN", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
)
DRAFT = ROOT / "output/pdf/adaptive-head-study-zh.html"
FIG = ROOT / "data/adapt/dashboard.png"


def run():
    with TemporaryDirectory(dir=ROOT / "data/adapt") as p:
        base = [
            CHROME,
            "--headless",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-gpu",
            "--disable-background-networking",
            "--user-data-dir=" + p,
        ]

        def chrome(*args):
            return subprocess.check_output(
                base + list(args), text=True, stderr=subprocess.DEVNULL, timeout=60
            )

        dom = chrome("--dump-dom", DRAFT.as_uri())
        raw = re.search(r'data-clearance="([-0-9,]+)"', dom)
        if not raw:
            raise ValueError("No layout audit")
        margins = [int(a) for a in raw.group(1).split(",")]
        print("Clearance between article and footer in pixels", margins)
        if len(margins) != 5 or min(margins) < 4:
            raise ValueError("Reflow paper")
        chrome(
            "--no-pdf-header-footer",
            "--print-to-pdf=" + str(DRAFT.with_suffix(".pdf")),
            DRAFT.as_uri(),
        )
        chrome(
            "--window-size=1210,1030",
            "--screenshot=" + str(FIG),
            (ROOT / "reports/adapt/comparison.html").as_uri(),
        )


if __name__ == "__main__":
    run()
