"""Walker-Delta constellation geometry and inter-satellite link (ISL) model."""

import numpy as np

MU = 398600.4418          # Earth gravitational parameter, km^3/s^2
R_EARTH = 6371.0          # km
C_KM_S = 299792.458       # speed of light, km/s
ATMOS_KM = 80.0           # grazing altitude for line-of-sight checks


class WalkerDelta:
    """Circular Walker-Delta constellation i:N/P/F with Keplerian propagation."""

    def __init__(self, n_sats, n_planes, phasing=1, inc_deg=53.0, alt_km=550.0):
        if n_sats % n_planes:
            raise ValueError("n_sats must be divisible by n_planes")
        self.N, self.P, self.S = n_sats, n_planes, n_sats // n_planes
        self.F = phasing
        self.inc = np.radians(inc_deg)
        self.a = R_EARTH + alt_km
        self.n = np.sqrt(MU / self.a ** 3)
        self.plane = np.repeat(np.arange(self.P), self.S)
        self.slot = np.tile(np.arange(self.S), self.P)
        self.raan = 2 * np.pi * self.plane / self.P
        self.u0 = 2 * np.pi * self.slot / self.S + 2 * np.pi * self.F * self.plane / self.N
        r = R_EARTH + ATMOS_KM
        self.max_range = 2 * np.sqrt(self.a ** 2 - r ** 2)

    def state(self, t):
        """Inertial position (km) and velocity (km/s) of every satellite at time t (s)."""
        u = self.u0 + self.n * t
        cO, sO = np.cos(self.raan), np.sin(self.raan)
        ci, si = np.cos(self.inc), np.sin(self.inc)
        cu, su = np.cos(u), np.sin(u)
        pos = self.a * np.stack([cO * cu - sO * su * ci, sO * cu + cO * su * ci, su * si], 1)
        vel = self.a * self.n * np.stack([-cO * su - sO * cu * ci, -sO * su + cO * cu * ci, cu * si], 1)
        return pos, vel

    def candidate_links(self):
        """+Grid candidates: two intra-plane and two inter-plane neighbours per satellite."""
        idx = lambda p, s: (p % self.P) * self.S + (s % self.S)
        intra = np.array([(idx(p, s), idx(p, s + 1)) for p in range(self.P) for s in range(self.S)])
        inter = np.array([(idx(p, s), idx(p + 1, s)) for p in range(self.P) for s in range(self.S)])
        return intra, inter


def active_links(cons, pos, intra, inter, lat_cut_deg, p_fail, rng):
    """Directed active ISLs for one snapshot.

    Intra-plane links are permanent. An inter-plane link is active when both
    endpoints are below the latitude cut-off (pointing-rate limit), the pair is
    within line of sight, and the link has not suffered a transient outage.
    """
    lat = np.degrees(np.arcsin(pos[:, 2] / np.linalg.norm(pos, axis=1)))
    i, j = inter[:, 0], inter[:, 1]
    rng_ok = np.linalg.norm(pos[i] - pos[j], axis=1) <= cons.max_range
    lat_ok = (np.abs(lat[i]) <= lat_cut_deg) & (np.abs(lat[j]) <= lat_cut_deg)
    up = rng.random(len(inter)) >= p_fail
    und = np.vstack([intra, inter[rng_ok & lat_ok & up]])
    src = np.concatenate([und[:, 0], und[:, 1]])
    dst = np.concatenate([und[:, 1], und[:, 0]])
    delay_ms = np.linalg.norm(pos[src] - pos[dst], axis=1) / C_KM_S * 1e3
    return src, dst, delay_ms, lat
