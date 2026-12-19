"""Snapshot simulation comparing MEAR (prior work), SpecMEAR and SpecMEAR+ on one seed.

All routing methods share the same constellation, link outages, traffic-driven
queues and source-destination pairs. A full eigendecomposition is computed at
every snapshot only as a reference; each method is charged the wall-clock time
of the components it actually uses.
"""

import time
from dataclasses import dataclass, field

import numpy as np

from .constellation import WalkerDelta, active_links
from .routing import (certify_cost_normalized, certify_hop_bound, graph,
                      margin_lower_bounds, path_cost, route_pairs, suboptimality_bound)
from .spectral import (aligned_rho, diffusion_coords, kernel_operator, nystrom_eigs,
                       plane_landmarks, select_dim, spectral_norm_sym, top_eigs)

T_QUEUE_MS = 100 * 1500 * 8 / 1e9 * 1e3   # full 100-packet buffer at 1 Gbps


@dataclass
class Config:
    n_sats: int = 720
    n_planes: int = 24
    seed: int = 0
    dt: float = 10.0
    n_warm: int = 30
    n_steps: int = 60
    n_pairs: int = 50
    n_flows: int = 300
    m_fixed: int = 10
    m_min: int = 2
    m_max: int = 12
    kappa: float = 0.1
    g_min: float = 1e-3
    weights: tuple = (0.5, 0.3, 0.2)
    lat_cut: float = 50.0
    p_fail: float = 0.01
    theta_pct: tuple = (80,)
    tau_spec: tuple = (0.25,)
    tau_plus: tuple = (0.25,)
    pin: float = 0.01
    land_per_plane: int = 8
    nystrom: bool = True
    log_paths: bool = False
    extra: dict = field(default_factory=dict)


class Method:
    name = "base"
    uses_embedding = True

    def __init__(self):
        self.prev_paths = None


class LinkState(Method):
    name = "LS"
    uses_embedding = False


class FullMEAR(Method):
    name = "MEAR-Full"

    def step(self, ctx):
        return ctx["phi_ref"](ctx["cfg"].m_fixed), ctx["cfg"].m_fixed, True, ctx["t_eig"], {}


class MEARv1(Method):
    """Algorithm 1 of the prior MEAR paper: fixed threshold on consecutive state change."""

    def __init__(self, pct):
        super().__init__()
        self.pct, self.name = pct, f"MEAR-v1(p{pct})"
        self.U = self.X_prev = None

    def step(self, ctx):
        cfg, X = ctx["cfg"], ctx["X"]
        m = cfg.m_fixed
        dX = np.inf if self.X_prev is None else np.linalg.norm(X - self.X_prev)
        self.X_prev = X
        if dX >= ctx["theta"][self.pct]:
            self.U = ctx["U"][:, :m + 1].copy()
            return ctx["phi_ref"](m), m, True, ctx["t_eig"], {}
        t0 = time.perf_counter()
        w = np.einsum("ij,ij->j", self.U, ctx["A"] @ self.U)     # Rayleigh-quotient update
        phi = diffusion_coords(w, self.U, ctx["pi"], m)
        return phi, m, False, time.perf_counter() - t0, {}


class SpecMEAR(Method):
    """Spectral drift gate R_t <= tau relative to the last refresh.

    pin > 0 enables margin hysteresis (keep the previous route while its cost is
    within a factor 1 + pin of the new optimum); diag records the route-margin
    certificates with the oracle coordinate error (diagnostic only, not charged).
    """

    def __init__(self, tau, pin=0.0, diag=False, nystrom=False):
        super().__init__()
        self.tau, self.pin, self.diag, self.nystrom = tau, pin, diag, nystrom
        base = "SpecMEAR+" if pin > 0 else "SpecMEAR"
        self.name = f"{base}{'-Nys' if nystrom else ''}(t{tau:g})"
        self.A0 = self.phi0 = self.m = None
        self.gap0 = 0.0

    def _refresh(self, ctx):
        cfg = ctx["cfg"]
        if self.nystrom:
            w, U, pi, t_ref = ctx["nys"]()
        else:
            w, U, pi, t_ref = ctx["w"], ctx["U"], ctx["pi"], ctx["t_eig"]
        self.m, self.gap0 = select_dim(w, cfg.m_min, cfg.m_max, self.m, cfg.kappa)
        self.phi0 = diffusion_coords(w, U, pi, self.m)
        self.A0 = ctx["A"]
        return self.phi0, self.m, True, t_ref

    def step(self, ctx):
        cfg = ctx["cfg"]
        if self.A0 is None:
            phi, m, ref, t = self._refresh(ctx)
            return phi, m, ref, t, {"R": np.nan}
        t0 = time.perf_counter()
        R = spectral_norm_sym(ctx["A"] - self.A0) / max(self.gap0, cfg.g_min)
        t_norm = time.perf_counter() - t0
        if self.gap0 < cfg.g_min or R > self.tau:
            phi, m, ref, t = self._refresh(ctx)
            return phi, m, ref, t + t_norm, {"R": R}
        return self.phi0, self.m, False, t_norm, {"R": R}


def build_methods(cfg):
    ms = [LinkState(), FullMEAR()]
    ms += [MEARv1(p) for p in cfg.theta_pct]
    ms += [SpecMEAR(t) for t in cfg.tau_spec]
    ms += [SpecMEAR(t, pin=cfg.pin, diag=True) for t in cfg.tau_plus]
    if cfg.nystrom:
        ms.append(SpecMEAR(cfg.tau_plus[0], pin=cfg.pin, nystrom=True))
    for pin in cfg.extra.get("pins", ()):
        meth = SpecMEAR(cfg.tau_plus[0], pin=pin)
        meth.name = f"SpecMEAR+(t{cfg.tau_plus[0]:g},h{pin:g})"
        ms.append(meth)
    return ms


def run(cfg):
    rng = np.random.default_rng(cfg.seed)
    cons = WalkerDelta(cfg.n_sats, cfg.n_planes)
    N = cons.N
    intra, inter = cons.candidate_links()
    pairs = np.array([rng.choice(N, 2, replace=False) for _ in range(cfg.n_pairs)])
    landmarks = plane_landmarks(cons.plane, cons.slot, cfg.land_per_plane)
    alpha, beta, gamma = cfg.weights
    k_eig = cfg.m_max + 2
    methods = build_methods(cfg)

    q = np.zeros(N)
    load_ref = eps = s_phi = s_d = None
    X_prev, dX_warm = None, []
    warm0, ratios = None, []
    records, timing = [], []

    for step in range(-cfg.n_warm, cfg.n_steps):
        t = step * cfg.dt
        pos, vel = cons.state(t)
        src, dst, delay, lat = active_links(cons, pos, intra, inter, cfg.lat_cut, cfg.p_fail, rng)
        eid = {(u, v): k for k, (u, v) in enumerate(zip(src.tolist(), dst.tolist()))}

        # Traffic-driven queues: flows from population-weighted endpoints routed on delay.
        w_pop = 0.3 + np.exp(-((lat - 35.0) / 20.0) ** 2)
        w_pop /= w_pop.sum()
        f_src = rng.choice(N, cfg.n_flows, p=w_pop)
        f_dst = rng.choice(N, cfg.n_flows, p=w_pop)
        ok = f_src != f_dst
        flows = np.stack([f_src[ok], f_dst[ok]], 1)
        rates = rng.exponential(1.0, len(flows))
        Gd = graph(N, src, dst, delay)
        fpaths, _ = route_pairs(Gd, flows)
        load = np.zeros(N)
        for p, r in zip(fpaths, rates):
            load[list(p[1:])] += r
        if load_ref is None:
            load_ref = np.quantile(load, 0.95) + 1e-9
        q = np.clip(0.7 * q + 0.3 * np.clip(load / load_ref, 0, 1) + rng.normal(0, 0.02, N), 0, 1)

        X = np.hstack([pos / 3000.0, vel / 4.0, 2.0 * q[:, None]])
        if eps is None:
            from .spectral import sq_dists
            eps = float(np.median(sq_dists(X, X)))

        t0 = time.perf_counter()
        A, pi = kernel_operator(X, eps)
        t_kernel = time.perf_counter() - t0
        t0 = time.perf_counter()
        w, U = top_eigs(A, k_eig)
        t_eig = time.perf_counter() - t0
        phi_ref = lambda m, w=w, U=U, pi=pi: diffusion_coords(w, U, pi, m)

        if s_phi is None:
            ph = phi_ref(cfg.m_fixed)
            s_phi = float(np.median(np.linalg.norm(ph[src] - ph[dst], axis=1)))
            s_d = float(np.median(delay))

        def edge_cost(phi):
            return (alpha * np.linalg.norm(phi[src] - phi[dst], axis=1) / s_phi
                    + beta * delay / s_d + gamma * q[dst])

        if step < 0:   # warm-up: calibrate MEAR-v1 threshold and the drift-to-error ratio
            if X_prev is not None:
                dX_warm.append(np.linalg.norm(X - X_prev))
            X_prev = X
            if warm0 is None:
                m0, g0 = select_dim(w, cfg.m_min, cfg.m_max, None, cfg.kappa)
                warm0 = (A, phi_ref(m0), m0, g0)
            else:
                R = spectral_norm_sym(A - warm0[0]) / max(warm0[3], cfg.g_min)
                ratios.append(aligned_rho(phi_ref(warm0[2]), warm0[1]) / max(R, 1e-12))
            continue

        def nys():
            t1 = time.perf_counter()
            out = nystrom_eigs(X, eps, landmarks, k_eig)
            if out is None:
                return w, U, pi, time.perf_counter() - t1 + t_eig
            return (*out, time.perf_counter() - t1)

        theta = {p: float(np.percentile(dX_warm, p)) for p in cfg.theta_pct}
        ctx = dict(cfg=cfg, N=N, X=X, A=A, pi=pi, w=w, U=U, t_eig=t_eig, phi_ref=phi_ref,
                   theta=theta, src=src, dst=dst, eid=eid, pairs=pairs, edge_cost=edge_cost,
                   s_phi=s_phi, c_rho=float(np.max(ratios)), nys=nys)

        t0 = time.perf_counter()
        ref_cache = {}

        def reference(m):
            if m not in ref_cache:
                c = edge_cost(phi_ref(m))
                p, _ = route_pairs(graph(N, src, dst, c), pairs)
                ref_cache[m] = (p, dict(zip(eid.keys(), c)))
            return ref_cache[m]

        delay_lut = dict(zip(eid.keys(), delay))
        for meth in methods:
            info = {}
            diag = None
            if meth.uses_embedding:
                phi, m, refreshed, t_dec, info = meth.step(ctx)
                t1 = time.perf_counter()
                cost = edge_cost(phi)
                Gm = graph(N, src, dst, cost)
                paths, fwd = route_pairs(Gm, pairs)
                t_route = time.perf_counter() - t1
                if getattr(meth, "diag", False) and not refreshed:
                    diag = (Gm, cost, list(paths), fwd)
                if getattr(meth, "pin", 0) > 0 and meth.prev_paths is not None:
                    t1 = time.perf_counter()
                    lut = dict(zip(eid.keys(), cost))
                    for k, old in enumerate(meth.prev_paths):
                        hop = list(zip(old[:-1], old[1:]))
                        if all(e in lut for e in hop):
                            if sum(lut[e] for e in hop) <= (1 + meth.pin) * fwd[k][pairs[k, 1]]:
                                paths[k] = old
                    t_route += time.perf_counter() - t1
                t_total = t_kernel + t_dec + t_route
            else:
                m, refreshed = 0, False
                t1 = time.perf_counter()
                paths, _ = route_pairs(Gd, pairs)
                t_total = time.perf_counter() - t1

            rec = dict(N=N, seed=cfg.seed, step=step, method=meth.name, m=m,
                       refreshed=bool(refreshed), time_ms=1e3 * t_total)
            e2e = [path_cost(p, delay_lut) + T_QUEUE_MS * q[list(p[1:])].sum() for p in paths]
            rec["delay_ms"] = float(np.mean(e2e))
            rec["hops"] = float(np.mean([len(p) - 1 for p in paths]))
            if meth.prev_paths is not None:
                rec["churn"] = float(np.mean([a != b for a, b in zip(paths, meth.prev_paths)]))
            meth.prev_paths = paths

            if meth.uses_embedding:
                ref_paths, ref_lut = reference(m)
                agree = np.array([a == b for a, b in zip(paths, ref_paths)])
                rec["agree"] = float(agree.mean())
                gaps = [path_cost(a, ref_lut) / path_cost(b, ref_lut) - 1 for a, b in zip(paths, ref_paths)]
                rec["cost_gap"] = float(np.mean(gaps))
                rec["R"] = info.get("R", np.nan)
                if diag is not None:
                    Gm, cost, p0, fwd = diag
                    delta = margin_lower_bounds(Gm, pairs, p0, fwd, src, dst, cost, eid)
                    base = np.array([fwd[k][d] for k, (_, d) in enumerate(pairs)])
                    hops = np.array([len(p) - 1 for p in p0])
                    rho = aligned_rho(phi_ref(m), meth.phi0)
                    eta, c_min = 2 * alpha * rho / s_phi, float(cost.min())
                    c1 = certify_hop_bound(delta, eta, N - 1)
                    c2 = certify_cost_normalized(delta, base, hops, eta, c_min)
                    a0 = np.array([a == b for a, b in zip(p0, ref_paths)])
                    g0 = np.array([path_cost(a, ref_lut) / path_cost(b, ref_lut) - 1 for a, b in zip(p0, ref_paths)])
                    bnd = suboptimality_bound(base, hops, eta, c_min)
                    rec.update(cert_p1=float(c1.mean()), cert_p2=float(c2.mean()),
                               agree_cert=float(a0[c2].mean()) if c2.any() else np.nan,
                               agree_reuse=float(a0.mean()), gap_reuse=float(g0.mean()),
                               gap_reuse_max=float(g0.max()), bound_mean=float(np.mean(bnd)),
                               bound_holds=float(np.mean(g0 <= bnd + 1e-12)),
                               eta_ratio=float(eta / c_min), rho=rho,
                               delta_med=float(np.median(delta)))
            records.append(rec)
        timing.append(dict(N=N, seed=cfg.seed, step=step, t_kernel_ms=1e3 * t_kernel,
                           t_eig_ms=1e3 * t_eig, t_loop_ms=1e3 * (time.perf_counter() - t0)))
    return records, timing
