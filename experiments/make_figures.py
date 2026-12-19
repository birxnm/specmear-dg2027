"""Aggregate results/*.csv into the paper's figures (figures/) and LaTeX tables (paper/tables/).

Every number in the paper's tables and plots is produced here from the raw CSVs.
Usage:  python experiments/make_figures.py
"""

import csv
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, FIG, TAB = (os.path.join(ROOT, d) for d in ("results", "figures", "paper/tables"))

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
    "lines.markersize": 4, "grid.linestyle": "--", "grid.linewidth": 0.4, "grid.alpha": 0.6,
    "legend.frameon": True, "legend.edgecolor": "black", "legend.fancybox": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})

STYLE = {   # label, colour, marker, linestyle (pgfplots-like palette of the 2026 paper)
    "LS": ("Link-State", "red", "s", "-"),
    "MEAR-Full": ("MEAR, full refresh", "black", "D", "--"),
    "MEAR-v1(p80)": ("MEAR [prior, Alg. 1]", "green", "o", "-"),
    "SpecMEAR(t0.25)": ("SpecMEAR (drift gate)", "blue", "^", "-"),
    "SpecMEAR+(t0.25)": ("SpecMEAR+ (proposed)", "darkorange", "p", "-"),
    "SpecMEAR+-Nys(t0.25)": ("SpecMEAR+ Nystr\u00f6m", "purple", "*", ":"),
}
MAIN = list(STYLE)
W1 = 3.45   # IEEE single-column width (in)


def load(name):
    with open(os.path.join(RES, name)) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if v in ("True", "False"):
                r[k] = float(v == "True")
                continue
            try:
                r[k] = float(v) if v != "" else np.nan
            except ValueError:
                pass
    return rows


def per_seed(rows, key, **flt):
    """Average `key` over snapshots within each seed; returns one value per seed."""
    acc = defaultdict(list)
    for r in rows:
        if all(r[k] == v for k, v in flt.items()) and not np.isnan(r.get(key, np.nan)):
            acc[r["seed"]].append(r[key])
    return np.array([np.mean(v) for v in acc.values()])


def ci(x):
    x = np.asarray(x, float)
    return float(np.mean(x)), float(1.96 * np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def styled(ax, key, xs, ys, es=None):
    lab, col, mk, ls = STYLE[key]
    ax.errorbar(xs, ys, yerr=es, label=lab, color=col, marker=mk, linestyle=ls, capsize=2, elinewidth=0.6)


def fig_runtime(e1, sizes, summary):
    fig, ax = plt.subplots(figsize=(W1, 1.95))
    for key in MAIN:
        stats = [ci(per_seed(e1, "time_ms", N=n, method=key)) for n in sizes]
        summary.setdefault("time_ms", {})[key] = stats
        styled(ax, key, sizes, [s[0] for s in stats], [s[1] for s in stats])
    ax.set_xlabel("Constellation size $N$ (satellites)")
    ax.set_ylabel("Controller time per snapshot (ms)")
    ax.set_xticks(sizes, [str(int(n)) for n in sizes])
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
    ax.grid(True)
    ax.legend(loc="upper left", ncol=2)
    fig.savefig(os.path.join(FIG, "fig_runtime.pdf"))
    fig.savefig(os.path.join(FIG, "fig_runtime.png"), dpi=200)
    plt.close(fig)


def fig_tradeoff(e2, summary):
    fig, ax = plt.subplots(figsize=(W1, 1.95))
    series = {
        "MEAR-v1": ([f"MEAR-v1(p{p})" for p in (50, 80, 95)], ["50th", "80th", "95th"], "green", "o"),
        "SpecMEAR": ([f"SpecMEAR(t{t:g})" for t in (0.1, 0.25, 0.5, 1.0, 2.0)],
                     ["0.1", "0.25", "0.5", "1", "2"], "blue", "^"),
    }
    out = {}
    for name, (keys, labels, col, mk) in series.items():
        xs = [100 * ci(per_seed(e2, "refreshed", method=k))[0] for k in keys]
        ys = [100 * ci(per_seed(e2, "cost_gap", method=k))[0] for k in keys]
        out[name] = list(zip(labels, xs, ys))
        lab = "MEAR [prior], $\\theta$ pctl" if name == "MEAR-v1" else "SpecMEAR, $\\tau$"
        ax.plot(xs, ys, color=col, marker=mk, label=lab)
        seen = set()
        for x, y, t in zip(xs, ys, labels):
            if (round(x, 1), round(y, 3)) in seen:
                continue
            seen.add((round(x, 1), round(y, 3)))
            if name == "SpecMEAR" and t == "0.5":
                t = "0.5, 1, 2"
            ax.annotate(t, (x, y), textcoords="offset points", xytext=(3, 3), fontsize=5.5, color=col)
    summary["tradeoff"] = out
    ax.set_ylim(top=ax.get_ylim()[1] * 1.1)
    ax.set_xlabel("Embedding refresh fraction (%)")
    ax.set_ylabel("Mean surrogate cost gap (%)")
    ax.grid(True)
    ax.legend(loc="upper right")
    fig.savefig(os.path.join(FIG, "fig_tradeoff.pdf"))
    fig.savefig(os.path.join(FIG, "fig_tradeoff.png"), dpi=200)
    plt.close(fig)


def fig_churn(e1, sizes, summary):
    keys = ["LS", "MEAR-Full", "MEAR-v1(p80)", "SpecMEAR(t0.25)", "SpecMEAR+(t0.25)"]
    fig, ax = plt.subplots(figsize=(W1, 1.85))
    width = 0.16
    hatches = ["", "////", "", "\\\\\\\\", ""]
    for i, key in enumerate(keys):
        lab, col, _, _ = STYLE[key]
        stats = [ci(100 * per_seed(e1, "churn", N=n, method=key)) for n in sizes]
        summary.setdefault("churn", {})[key] = stats
        xs = np.arange(len(sizes)) + (i - 2) * width
        ax.bar(xs, [s[0] for s in stats], width, yerr=[s[1] for s in stats], label=lab, color=col,
               alpha=0.75, edgecolor="black", linewidth=0.4, hatch=hatches[i], capsize=1.5,
               error_kw={"elinewidth": 0.5})
    ax.set_xticks(np.arange(len(sizes)), [str(int(n)) for n in sizes])
    ax.set_xlabel("Constellation size $N$ (satellites)")
    ax.set_ylabel("Route churn per snapshot (%)")
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02, 1.0, 0.2), mode="expand", ncol=3,
              fontsize=5.6, columnspacing=0.6, handlelength=1.4, handletextpad=0.4, borderaxespad=0.0)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.05)
    fig.savefig(os.path.join(FIG, "fig_churn.pdf"))
    fig.savefig(os.path.join(FIG, "fig_churn.png"), dpi=200)
    plt.close(fig)


def fmt(m, e, d=1):
    return f"{m:.{d}f}$\\pm${e:.{d}f}"


def table_main(e1, sizes, summary):
    labels = {"LS": "Link-State", "MEAR-Full": "MEAR, full refresh", "MEAR-v1(p80)": "MEAR [prior]",
              "SpecMEAR(t0.25)": "SpecMEAR", "SpecMEAR+(t0.25)": "\\textbf{SpecMEAR+}",
              "SpecMEAR+-Nys(t0.25)": "SpecMEAR+ (Nystr\\\"om)"}
    lines = []
    for n in sizes:
        full_t = ci(per_seed(e1, "time_ms", N=n, method="MEAR-Full"))[0]
        lines.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{N = {int(n)}}}}}\\\\")
        for key, lab in labels.items():
            t = ci(per_seed(e1, "time_ms", N=n, method=key))
            ref = ci(100 * per_seed(e1, "refreshed", N=n, method=key))[0]
            dly = ci(per_seed(e1, "delay_ms", N=n, method=key))
            chn = ci(100 * per_seed(e1, "churn", N=n, method=key))
            if key == "LS":
                gap = "--"
            else:
                gap = fmt(*ci(100 * per_seed(e1, "cost_gap", N=n, method=key)), d=2)
            sp = "--" if key == "LS" else f"{full_t / t[0]:.1f}$\\times$"
            refs = "--" if key == "LS" else f"{ref:.1f}"
            lines.append(f"{lab} & {refs} & {fmt(*t)} & {sp} & {gap} & {fmt(*chn)} & {fmt(*dly, d=2)}\\\\")
            summary.setdefault("main", {}).setdefault(str(int(n)), {})[key] = dict(
                refresh=ref, time=t, speedup=full_t / t[0], churn=chn, delay=dly,
                gap=None if key == "LS" else ci(100 * per_seed(e1, "cost_gap", N=n, method=key)),
                agree=None if key == "LS" else ci(100 * per_seed(e1, "agree", N=n, method=key)))
        if n != sizes[-1]:
            lines.append("\\midrule")
    with open(os.path.join(TAB, "main.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def table_cert(e1, sizes, summary):
    key, lines = "SpecMEAR+(t0.25)", []
    for n in sizes:
        rows = [r for r in e1 if r["N"] == n and r["method"] == key and not np.isnan(r.get("cert_p1", np.nan))]
        get = lambda k: np.array([r[k] for r in rows if not np.isnan(r[k])])
        c1, c2, ac = 100 * get("cert_p1").mean(), 100 * get("cert_p2").mean(), 100 * np.mean(get("agree_cert"))
        bh, bm = 100 * get("bound_holds").mean(), 100 * np.median(get("bound_mean"))
        g, gmax = 100 * get("gap_reuse").mean(), 100 * get("gap_reuse_max").max()
        summary.setdefault("cert", {})[str(int(n))] = dict(reuse_snapshots=len(rows), p1=c1, p2=c2, agree_cert=ac,
                                                            bound_holds=bh, bound_median=bm, gap=g, gap_max=gmax)
        lines.append(f"{int(n)} & {len(rows)} & {c1:.1f} & {c2:.1f} & {ac:.0f} & {g:.3f} / {gmax:.2f} & {bm:.1f} & {bh:.0f}\\\\")
    with open(os.path.join(TAB, "cert.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def table_pin(e2, summary):
    keys = [("SpecMEAR(t0.25)", "0 (off)")] + [(f"SpecMEAR+(t0.25,h{h:g})", f"{100 * h:g}") for h in (0.0025, 0.005)] \
        + [("SpecMEAR+(t0.25)", "1")] + [(f"SpecMEAR+(t0.25,h{h:g})", f"{100 * h:g}") for h in (0.02, 0.05)]
    lines = []
    for key, lab in keys:
        chn = ci(100 * per_seed(e2, "churn", method=key))
        gap = ci(100 * per_seed(e2, "cost_gap", method=key))
        dly = ci(per_seed(e2, "delay_ms", method=key))
        summary.setdefault("pin", {})[lab] = dict(churn=chn, gap=gap, delay=dly)
        lines.append(f"{lab} & {fmt(*chn)} & {fmt(*gap, d=2)} & {fmt(*dly, d=2)}\\\\")
    with open(os.path.join(TAB, "pin.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def table_nystrom(e3, summary):
    lines = []
    for pp in sorted({r["per_plane"] for r in e3}):
        rows = [r for r in e3 if r["per_plane"] == pp and r["ok"] == 1]
        nfail = sum(1 for r in e3 if r["per_plane"] == pp and r["ok"] == 0)
        get = lambda k: np.array([r[k] for r in rows])
        s = int(rows[0]["s"]) if rows else 0
        d = dict(s=s, agree=100 * get("agree").mean(), gap=100 * get("cost_gap").mean(),
                 eig_err=float(get("eig_err").mean()), t_nys=float(get("t_nys_ms").mean()),
                 t_full=float(get("t_full_ms").mean()), fallback=nfail)
        summary.setdefault("nystrom", {})[str(int(pp))] = d
        lines.append(f"{int(pp)} & {s} & {d['eig_err']:.3f} & {d['agree']:.1f} & {d['gap']:.2f} & "
                     f"{d['t_nys']:.1f} / {d['t_full']:.1f}\\\\")
    with open(os.path.join(TAB, "nystrom.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)
    e1 = load("e1_records.csv")
    sizes = sorted({r["N"] for r in e1})
    summary = {"sizes": sizes, "seeds": len({r["seed"] for r in e1})}
    fig_runtime(e1, sizes, summary)
    fig_churn(e1, sizes, summary)
    table_main(e1, sizes, summary)
    table_cert(e1, sizes, summary)
    tm = load("e1_timing.csv")
    summary["eig_ms"] = {str(int(n)): ci(per_seed(tm, "t_eig_ms", N=n)) for n in sizes}
    summary["kernel_ms"] = {str(int(n)): ci(per_seed(tm, "t_kernel_ms", N=n)) for n in sizes}
    summary["m_selected"] = {str(int(n)): ci(per_seed(e1, "m", N=n, method="SpecMEAR(t0.25)")) for n in sizes}
    if os.path.exists(os.path.join(RES, "e2_records.csv")):
        e2 = load("e2_records.csv")
        fig_tradeoff(e2, summary)
        table_pin(e2, summary)
    if os.path.exists(os.path.join(RES, "e3_nystrom.csv")):
        table_nystrom(load("e3_nystrom.csv"), summary)
    with open(os.path.join(RES, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1)[:6000])


if __name__ == "__main__":
    main()
