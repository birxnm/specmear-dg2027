"""Run every experiment reported in the paper and write raw results to results/.

  E1  main comparison at N = 480, 720, 1000 (30 seeds)
  E2  refresh-threshold and hysteresis sweeps at N = 720 (30 seeds)
  E3  Nystrom landmark study at N = 1000 (10 seeds)

Usage:  python experiments/run_experiments.py [--seeds 30] [--workers 6]
"""

import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(var, "1")    # single-threaded BLAS so per-method timings are comparable

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from specmear.constellation import WalkerDelta, active_links           # noqa: E402
from specmear.routing import graph, path_cost, route_pairs              # noqa: E402
from specmear.sim import Config, run                                    # noqa: E402
from specmear.spectral import (diffusion_coords, kernel_operator, nystrom_eigs,  # noqa: E402
                               plane_landmarks, sq_dists, top_eigs)

SIZES = [(480, 24), (720, 24), (1000, 25)]
OUT = os.path.join(ROOT, "results")


def e1(args):
    (n, p), seed = args
    return run(Config(n_sats=n, n_planes=p, seed=seed, n_warm=30, n_steps=90))


def e2(seed):
    cfg = Config(n_sats=720, n_planes=24, seed=seed, n_warm=30, n_steps=90,
                 theta_pct=(50, 80, 95), tau_spec=(0.1, 0.25, 0.5, 1.0, 2.0),
                 tau_plus=(0.25,), nystrom=False, extra={"pins": (0.0025, 0.005, 0.02, 0.05)})
    return run(cfg)


def e3(seed, n=1000, planes=25, snapshots=8, per_plane=(1, 2, 4, 8, 16), m=10):
    rng = np.random.default_rng(1000 + seed)
    cons = WalkerDelta(n, planes)
    intra, inter = cons.candidate_links()
    pairs = np.array([rng.choice(n, 2, replace=False) for _ in range(50)])
    rows, eps = [], None
    for k in range(snapshots):
        pos, vel = cons.state(60.0 * k)
        src, dst, delay, _ = active_links(cons, pos, intra, inter, 50.0, 0.01, rng)
        q = np.clip(rng.beta(2, 5, n), 0, 1)
        X = np.hstack([pos / 3000.0, vel / 4.0, 2.0 * q[:, None]])
        eps = eps or float(np.median(sq_dists(X, X)))
        t0 = time.perf_counter()
        A, pi = kernel_operator(X, eps)
        w, U = top_eigs(A, m + 2)
        t_full = time.perf_counter() - t0
        phi = diffusion_coords(w, U, pi, m)
        s_phi = float(np.median(np.linalg.norm(phi[src] - phi[dst], axis=1)))
        s_d = float(np.median(delay))

        def cost(ph):
            return 0.5 * np.linalg.norm(ph[src] - ph[dst], axis=1) / s_phi + 0.3 * delay / s_d + 0.2 * q[dst]

        c_ref = cost(phi)
        ref, _ = route_pairs(graph(n, src, dst, c_ref), pairs)
        lut = dict(zip(zip(src.tolist(), dst.tolist()), c_ref))
        for pp in per_plane:
            L = plane_landmarks(cons.plane, cons.slot, pp)
            t0 = time.perf_counter()
            out = nystrom_eigs(X, eps, L, m + 2)
            t_nys = time.perf_counter() - t0
            if out is None:
                rows.append(dict(seed=seed, snap=k, per_plane=pp, s=len(L), ok=0))
                continue
            wn, Un, pin = out
            paths, _ = route_pairs(graph(n, src, dst, cost(diffusion_coords(wn, Un, pin, m))), pairs)
            rows.append(dict(seed=seed, snap=k, per_plane=pp, s=len(L), ok=1,
                             agree=float(np.mean([a == b for a, b in zip(paths, ref)])),
                             cost_gap=float(np.mean([path_cost(a, lut) / path_cost(b, lut) - 1
                                                     for a, b in zip(paths, ref)])),
                             eig_err=float(np.max(np.abs(wn[1:m + 1] - w[1:m + 1]))),
                             t_nys_ms=1e3 * t_nys, t_full_ms=1e3 * t_full))
    return rows


def save(name, rows):
    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(OUT, name), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    print(f"  wrote results/{name} ({len(rows)} rows)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", choices=["e1", "e2", "e3"], default=None)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    seeds = range(a.seeds)
    with Pool(a.workers) as pool:
        if a.only in (None, "e1"):
            t = time.time()
            res = pool.map(e1, [(sz, s) for sz in SIZES for s in seeds], chunksize=1)
            save("e1_records.csv", [r for rec, _ in res for r in rec])
            save("e1_timing.csv", [r for _, tm in res for r in tm])
            print(f"E1 done in {time.time() - t:.0f} s")
        if a.only in (None, "e2"):
            t = time.time()
            res = pool.map(e2, seeds, chunksize=1)
            save("e2_records.csv", [r for rec, _ in res for r in rec])
            print(f"E2 done in {time.time() - t:.0f} s")
        if a.only in (None, "e3"):
            t = time.time()
            res = pool.map(e3, range(min(a.seeds, 10)), chunksize=1)
            save("e3_nystrom.csv", [r for rows in res for r in rows])
            print(f"E3 done in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
