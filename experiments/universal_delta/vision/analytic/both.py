"""Run the unchanged primary program first. Retain any complete archive on failure."""

import subprocess
import sys
from zipfile import ZipFile

if __name__ == "__main__":
    with ZipFile("extra.zip", "w") as z:
        z.writestr("pending", "No complete controls yet")
    subprocess.run([sys.executable, "-u", "run_remote.py", *sys.argv[1:]], check=True)
    subprocess.run([sys.executable, "-u", "sidecar.py"], check=True)
