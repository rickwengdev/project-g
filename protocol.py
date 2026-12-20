"""Open-set evaluation. Everyone gets the same images before running detectors."""

from dataset import SEED, np, partitions

GALLERY_SIZE = 36
N_ENROLL = 3
MAX_PROBES = 10


def trials(ids):
    _train, _tune, cal, test = partitions(ids)
    rng = np.random.default_rng(SEED + 1)
    holdout = rng.permutation(np.unique(ids[test]))
    groups = [np.unique(ids[cal]), *np.array_split(holdout, 2)]
    for people in groups:
        by_person = {p: rng.permutation(np.flatnonzero(ids == p)) for p in rng.permutation(people)}
        known = [p for p, ix in by_person.items() if len(ix) > N_ENROLL][:GALLERY_SIZE]
        assert len(known) == GALLERY_SIZE
        enrollment = np.stack([by_person[p][:N_ENROLL] for p in known])
        probes, labels = [], []
        for p, ix in by_person.items():
            target = known.index(p) if p in known else -1
            start = N_ENROLL if target >= 0 else 0
            for idx in ix[start : start + MAX_PROBES]:
                probes.append(idx)
                labels.append(target)
        yield enrollment, np.asarray(probes), np.asarray(labels)


def selected(ids):
    return np.unique(np.concatenate([x.ravel() for e, q, _ in trials(ids) for x in (e, q)]))
