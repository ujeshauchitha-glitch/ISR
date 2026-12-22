"""The two fast searches must give exactly the same answers as comparing against everything.

Run: py -3.14 tests/check_search.py   (a few seconds)
"""
import os
import sys
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from veritas.common import hamming, jaccard, phash, shingles  # noqa: E402
from veritas.localhash import HASH_RADIUS, HashTables  # noqa: E402
from veritas.tools import Memory  # noqa: E402


def check_hashes(rng) -> int:
    """Stored hashes near a query, including pairs exactly at and just over the limit, before and after rebuilds."""
    t, bad = HashTables(), 0
    t.BUILD_AT = 2000
    H = np.empty(0, np.uint64)
    for _ in range(12):
        q = int(rng.integers(0, 2**63))
        near = []
        for bits in list(range(0, 20)) * 5:                        # 0 to 19 flipped bits
            near.append(q ^ sum(1 << int(b) for b in rng.choice(63, bits, replace=False)))
        new = np.r_[np.array(near, np.uint64), rng.integers(0, 2**63, 900, dtype=np.uint64)]
        rng.shuffle(new)
        t.add(new)
        H = np.r_[H, new]
        for x in (q, int(H[rng.integers(len(H))]), int(rng.integers(0, 2**63))):
            d = np.bitwise_count(H ^ np.uint64(x))
            want = np.flatnonzero(d <= HASH_RADIUS)
            pos, dist = t.near(x)
            bad += not (np.array_equal(pos, want) and np.array_equal(dist, d[want]))
    assert t._built, "the tables were never used"
    return bad


def check_memory(rng) -> int:
    """Repeat posts, with edited text, noisy pictures, empty text, expired posts and posts arriving out of order."""
    words = [f"w{i}" for i in range(80)]
    base = [list(rng.choice(words, rng.integers(1, 15))) for _ in range(60)]
    pics = [rng.random((32, 32)) for _ in range(20)]
    m, log, bad = Memory(150), [], 0
    for i in range(1200):
        w = list(base[rng.integers(60)])
        for _ in range(rng.integers(0, 4)):
            w[rng.integers(len(w))] = rng.choice(words)
        im = np.clip(pics[rng.integers(20)] + rng.normal(0, .15, (32, 32)), 0, 1) if rng.random() < .5 else None
        it = NS(id=i, ts=i * .5 + rng.normal(0, 25), text="" if rng.random() < .03 else " ".join(w), image=im,
                account=NS(id=int(rng.integers(100))))
        sh, h = shingles(it.text, 2), phash(im) if im is not None else None
        want = [o.id for o, s, g in log if it.ts - o.ts <= 150 and o.account.id != it.account.id
                and (jaccard(sh, s) >= .35 or (h is not None and g is not None and hamming(h, g) <= 10))]
        bad += [o.id for o in m.near_duplicates(it)] != want
        m.add(it)
        log = [e for e in log + [(it, sh, h)] if it.ts - e[0].ts <= 150]
    return bad


if __name__ == "__main__":
    a, b = check_hashes(np.random.default_rng(1)), check_memory(np.random.default_rng(2))
    print(f"picture-hash search: {a} differences | repeat-post search: {b} differences")
    sys.exit(bool(a or b))
