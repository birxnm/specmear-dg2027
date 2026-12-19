# SpecMEAR+: Spectrum-Guided Manifold-Embedded Routing with Route-Stability Guarantees

Simulation code, raw results, figures and LaTeX source for the IEEE Digital Generation 2027
(4th IEEE International Student Conference on Digital Generation, Astana, Kazakhstan) submission

> G. Shuteyeva, B. Kazhymukhamet, and A. Pangerey,
> **"Spectrum-Guided Manifold-Embedded Routing with Route-Stability Guarantees for Large-Scale LEO Satellite Networks."**

It extends our IEEE DG 2026 paper *"Manifold Learning–Driven Adaptive Routing for Dynamic LEO
Satellite Networks in 6G"* (MEAR; figures in [birxnm/ieee](https://github.com/birxnm/ieee)).
The prior MEAR update rule (Algorithm 1 of the 2026 paper) is re-implemented here and evaluated in
the same simulator as the new method, so the old-vs-new comparison is a measured one.

## What is new compared with MEAR (DG 2026)

| | MEAR (DG 2026) | SpecMEAR+ (DG 2027) |
|---|---|---|
| Refresh trigger | fixed threshold on consecutive state change ‖X(t)−X(t−1)‖ | spectral drift R_t relative to the **last refresh**, scaled by the eigengap |
| Embedding dimension | fixed m = 10 | eigengap selection with hysteresis |
| Route stability | Lipschitz stability of edge costs | margin hysteresis + **cost-normalized margin certificate** + **suboptimality bound** |
| Large N | O(N³) eigendecomposition | optional plane-stratified Nyström, O(Ns²) |
| Evaluation | figure re-plotting | full Walker-Delta snapshot simulator (480–1000 satellites, 30 seeds) |

## Repository layout

```
specmear/                 simulator and methods
  constellation.py        Walker-Delta propagation, +Grid ISLs, outages, latitude cut-off
  spectral.py             diffusion operator, eigengap dimension selection, drift, Nyström
  routing.py              Dijkstra routing, margin lower bound, Propositions 1-3
  sim.py                  one seed: LS, MEAR (full / prior Alg. 1), SpecMEAR, SpecMEAR+, Nyström
experiments/
  run_experiments.py      E1 main comparison, E2 sweeps, E3 Nyström study -> results/*.csv
  make_figures.py         results/*.csv -> figures/*.pdf and paper/tables/*.tex
results/                  raw per-snapshot CSVs and summary.json
figures/                  vector figures used in the paper (+ PNG previews)
paper/                    IEEEtran LaTeX source (main.tex) and generated tables
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python experiments/run_experiments.py --seeds 30 --workers 6   # E1-E3, a few minutes on a laptop
python experiments/make_figures.py                             # figures + LaTeX tables
cd paper && tectonic main.tex                                   # or pdflatex main.tex
```

BLAS is forced to a single thread so that per-method controller timings are comparable.
All numbers in the paper's tables and figures are produced by `make_figures.py` from the CSVs in `results/`.

## Methods compared

| Name in code | Description |
|---|---|
| `LS` | link-state shortest propagation-delay routing, recomputed every snapshot |
| `MEAR-Full` | MEAR surrogate cost with a full eigendecomposition at every snapshot (reference) |
| `MEAR-v1(pXX)` | prior MEAR Algorithm 1: refresh when ‖X(t)−X(t−1)‖ ≥ θ (XXth percentile), otherwise Rayleigh-quotient update |
| `SpecMEAR(tτ)` | eigengap dimension + spectral drift gate R_t ≤ τ |
| `SpecMEAR+(tτ)` | drift gate + margin hysteresis (default 1%) + certificate diagnostics |
| `SpecMEAR+-Nys(tτ)` | as above, refresh through plane-stratified Nyström landmarks |

## License

MIT
