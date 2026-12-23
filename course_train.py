"""Run from repository root after fetch.py, make_age.py and quantize.py."""
import argparse
import itertools
import os
os.environ["OPENBLAS_NUM_THREADS"] = "2"
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import dataset as d
import train

def extract(kind):
    det, enc = d.Detector(kind), d.Encoder()
    def process(sample):
        who, age, raw = sample
        im = d.decode(raw)
        face = d.primary(det(im), im.shape)
        if face is None:
            return who, age, d.np.zeros(512,'f'), d.np.zeros(256,'f'), d.np.nan
        return who, age, *enc(im,face)
    rows = []
    with ThreadPoolExecutor(8) as pool:
        source = d.images()
        while batch := list(itertools.islice(source, 256)):
            rows.extend(pool.map(process,batch))
            print(kind,len(rows),flush=True)
    dest = d.DATA / f"features_{kind}.npz"
    temp = dest.with_suffix('.tmp.npz')
    d.np.savez(temp, **dict(zip(('ids','ages','v','z','base'),map(d.np.asarray,zip(*rows)))))
    temp.replace(dest)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="Recompute both feature caches")
    options = parser.parse_args()
    train.REPORTS = Path("reports/course")
    for kind in ("int8","scrfd"):
        if options.refresh or not (d.DATA / f"features_{kind}.npz").exists():
            extract(kind)
        train.main(kind)
