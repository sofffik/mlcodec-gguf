"""Direct test: python tests/test_ggufq_hint.py. The rebuild hint of the IQ2 / IQ3 types (_ggufq.requant_h): the
hints recorded in one call, replayed on any split of the blocks into calls (what a restore does, chunk by chunk and
thread by thread), give the bytes of the full search (requant), for every type in HINT. Also: hints recorded in
pieces equal the hints recorded whole, and the sub-block count of HINT is the one the C routine strides by."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mlcodec_gguf import _ggufq as GQ

FAILS = []
def check(name, ok):
    print("[%s] %s" % ("PASS" if ok else "FAIL", name)); ok or FAILS.append(name)

rng = np.random.default_rng(7)
N = 64
fz, gz = GQ.FZ_GCC, GQ.GZ_ALL
for ty in sorted(GQ.HINT):
    wpb = GQ.info(ty)[1]
    ref = (rng.standard_normal((N, wpb)) * rng.uniform(0.002, 0.05, (N, 1))).astype(np.float32)
    qw = rng.uniform(0.01, 4.0, (N, wpb)).astype(np.float32)
    full = GQ.requant(ty, ref, qw, 1, fz, gz)
    whole, h = GQ.requant_h(ty, ref, qw, 1, fz, gz)
    check("%s recording run == full search" % ty, np.array_equal(whole, full))
    check("%s hint has %d sub-blocks a block, all recorded" % (ty, GQ.HINT[ty]), h.shape == (N, GQ.HINT[ty]) and bool(((h == -99) | (np.abs(h.astype(int)) <= 15)).all()))
    for s in (1, 7, 8, 64):
        got = np.concatenate([GQ.requant_h(ty, ref[a:a + s], qw[a:a + s], 1, fz, gz, hint=h[a:a + s])[0] for a in range(0, N, s)])
        nbad = int((got != full).any(1).sum())
        check("%s hinted == full search, split into calls of %d blocks (%d blocks differ)" % (ty, s, nbad), nbad == 0)
        hp = np.concatenate([GQ.requant_h(ty, ref[a:a + s], qw[a:a + s], 1, fz, gz)[1] for a in range(0, N, s)])
        check("%s hints recorded in calls of %d blocks == recorded whole" % (ty, s), np.array_equal(hp, h))

# threads: requant_h splits a call among threads itself once there are 512 blocks or more
ty = "IQ3_S"; n = 1024; wpb = GQ.info(ty)[1]
ref = (rng.standard_normal((n, wpb)) * 0.02).astype(np.float32); qw = rng.uniform(0.01, 4.0, (n, wpb)).astype(np.float32)
full, h = GQ.requant_h(ty, ref, qw, 1, fz, gz)
for th in (2, 4):
    check("%s %d blocks, hints from 1 thread replayed on %d threads == full search" % (ty, n, th), np.array_equal(GQ.requant_h(ty, ref, qw, th, fz, gz, hint=h)[0], full))
    check("%s %d blocks, hints recorded on %d threads == on 1" % (ty, n, th), np.array_equal(GQ.requant_h(ty, ref, qw, th, fz, gz)[1], h))

print("\n%d failure(s)" % len(FAILS) if FAILS else "\nall passed")
sys.exit(1 if FAILS else 0)
