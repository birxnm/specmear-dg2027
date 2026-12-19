"""Shortest-path routing, path costs and the route-margin lower bound."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def graph(N, src, dst, cost):
    return csr_matrix((cost, (src, dst)), shape=(N, N))


def _extract(pred, s_row, d):
    path = [d]
    while path[-1] != s_row:
        p = pred[path[-1]]
        if p < 0:
            return None
        path.append(p)
    return tuple(path[::-1])


def route_pairs(G, pairs):
    """Minimum-cost path for every (s, d) pair; returns paths and forward distance rows."""
    srcs, inv = np.unique(pairs[:, 0], return_inverse=True)
    dist, pred = dijkstra(G, indices=srcs, return_predecessors=True)
    paths = [_extract(pred[inv[k]], s, d) for k, (s, d) in enumerate(pairs)]
    return paths, dist[inv]


def path_cost(path, cost_lookup):
    return float(sum(cost_lookup[(u, v)] for u, v in zip(path[:-1], path[1:])))


def margin_lower_bounds(G, pairs, paths, fwd, src, dst, cost, eid):
    """Lower bound on the margin Delta between the best and the cheapest distinct path.

    Any distinct s-d path uses at least one edge outside the optimal path P, so
    min over e=(u,v) not in P of dist(s,u) + c_e + dist(v,d) - C(P) <= Delta.
    Needs one extra (reverse) Dijkstra per destination.
    """
    dsts, inv = np.unique(pairs[:, 1], return_inverse=True)
    rev = dijkstra(G.T.tocsr(), indices=dsts)[inv]
    out = np.empty(len(pairs))
    for k, path in enumerate(paths):
        val = fwd[k][src] + cost + rev[k][dst]
        on_path = [eid[(u, v)] for u, v in zip(path[:-1], path[1:])]
        val[on_path] = np.inf
        out[k] = val.min() - fwd[k][pairs[k, 1]]
    return out


def certify_hop_bound(delta, eta, H):
    """Proposition 1 (hop-bounded margin): Delta > 2 H eta."""
    return delta > 2 * H * eta


def certify_cost_normalized(delta, base_cost, hops, eta, c_min):
    """Proposition 2 (cost-normalized margin), valid when eta < c_min:
    (C(P) + Delta)(1 - eta/c_min) > C(P) + |P| eta."""
    if eta >= c_min:
        return np.zeros_like(delta, dtype=bool)
    return (base_cost + delta) * (1 - eta / c_min) > base_cost + hops * eta


def suboptimality_bound(base_cost, hops, eta, c_min, pin=0.0):
    """Proposition 3: relative suboptimality of a route P with cached cost
    C~(P) <= (1 + pin) C~*, under true edge costs with |C - C~| <= eta:
    [pin C~* + |P| eta + C~* eta / c_min] / [C~* (1 - eta / c_min)]."""
    if eta >= c_min:
        return np.full_like(base_cost, np.inf, dtype=float)
    return (pin * base_cost + hops * eta + base_cost * eta / c_min) / (base_cost * (1 - eta / c_min))
