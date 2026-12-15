"""
Stage-6 delayed-neutron plots (works with delayed_neutron_search_v2.py >= v2.1)

Reads the per-chunk files written by Stage 6:
    Delayed_Li9_diagnostic_chunk_*.pkl   (ALL delayed clusters, with passes_cuts / is_selected)
    Delayed_Li9_prompts_chunk_*.pkl      (one row per searched prompt)

Produces, for signal (and background if given):
    1. nHits of the delayed clusters: all / passing cuts / selected
    2. Delta-t histogram (per searched prompt) with an exp + constant fit
    3. 2D map Delta-t vs nHits (clusters passing the cuts)
    4. "Raster": one row per prompt, x = time after the prompt, one dot per delayed cluster
       (colour = nHits, black ring = selected, grey = failed the vertex/overlap cuts)

Example
-------
python3 plot_stage6_delayed.py \
    --signal-glob '/scratch/elena/9Li/results/run*/processed/FV_1/delayed/Delayed_Li9_diagnostic_chunk_*.pkl' \
    --outdir /scratch/elena/9Li/results/plots_stage6
(add --bkg-glob with the *_BKG* files to overlay the background)
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


def load_set(pattern, want_bkg):
    files = sorted(glob.glob(pattern))
    files = [f for f in files if ("_BKG" in os.path.basename(f)) == want_bkg]
    if not files:
        return None, None
    diag = pd.concat([pd.read_pickle(f) for f in files], ignore_index=True)

    prompt_frames = []
    for f in files:
        pf = f.replace("Delayed_Li9_diagnostic_", "Delayed_Li9_prompts_")
        if os.path.exists(pf):
            prompt_frames.append(pd.read_pickle(pf))
    prompts = pd.concat(prompt_frames, ignore_index=True) if prompt_frames else None
    return diag, prompts


def exp_const(t, a, tau, c):
    return a * np.exp(-t / tau) + c


def plot_nhits(sets, outdir, nhits_max):
    fig, axes = plt.subplots(1, len(sets), figsize=(6 * len(sets), 4.5), squeeze=False)
    bins = np.arange(0.5, nhits_max + 1.5, 1.0)
    for ax, (label, diag, prompts) in zip(axes[0], sets):
        ax.hist(diag["delayed_nhits"], bins=bins, histtype="step", color="grey", label="all clusters")
        ok = diag[diag["passes_cuts"]]
        ax.hist(ok["delayed_nhits"], bins=bins, histtype="step", color="C0", label="pass vertex cuts")
        sel = diag[diag["is_selected"]]
        ax.hist(sel["delayed_nhits"], bins=bins, histtype="stepfilled", alpha=0.4, color="C3",
                label="selected (1 per prompt)")
        ax.set_yscale("log")
        ax.set_xlabel("delayed cluster nHits")
        ax.set_ylabel("clusters")
        ax.set_title(f"{label}: median selected nHits = {sel['delayed_nhits'].median():.0f}"
                     if len(sel) else label)
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "delayed_nhits.png"), dpi=150)
    plt.close(fig)


def plot_dt(sets, outdir, search_us, gap_us, bin_us):
    edges = np.arange(gap_us, gap_us + search_us + bin_us, bin_us)
    centers = 0.5 * (edges[:-1] + edges[1:])
    fig, ax = plt.subplots(figsize=(8, 5))
    for k, (label, diag, prompts) in enumerate(sets):
        n_prompts = len(prompts) if prompts is not None else diag[["run", "spill_id", "prompt_index"]].drop_duplicates().shape[0]
        ok = diag[diag["passes_cuts"]]
        counts, _ = np.histogram(ok["delta_t_us"], bins=edges)
        y = counts / n_prompts
        err = np.sqrt(np.maximum(counts, 1)) / n_prompts
        ax.errorbar(centers, y, yerr=err, fmt="o", ms=3, color=f"C{k}", label=f"{label} ({n_prompts} prompts)")
        mask = counts > 0
        try:
            popt, pcov = curve_fit(exp_const, centers[mask], y[mask], sigma=err[mask], absolute_sigma=True,
                                   p0=[y.max(), 64.0, max(y.min(), 1e-6)],
                                   bounds=([0, 5, 0], [np.inf, 500, np.inf]))
            perr = np.sqrt(np.diag(pcov))
            ax.plot(centers, exp_const(centers, *popt), color=f"C{k}", lw=1)
            print(f"[{label}] fit: tau = {popt[1]:.1f} +- {perr[1]:.1f} us, "
                  f"A = {popt[0]:.3g}, C = {popt[2]:.3g} per prompt per {bin_us:g} us bin")
        except Exception as exc:  # fit is only a convenience
            print(f"[{label}] fit failed: {exc!r}")
    ax.set_xlabel(r"$\Delta t$ after prompt [$\mu$s]")
    ax.set_ylabel(f"clusters passing cuts per prompt / {bin_us:g} us")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "delayed_deltat.png"), dpi=150)
    plt.close(fig)


def plot_2d(sets, outdir, search_us, gap_us, nhits_max):
    fig, axes = plt.subplots(1, len(sets), figsize=(6 * len(sets), 4.5), squeeze=False)
    for ax, (label, diag, prompts) in zip(axes[0], sets):
        ok = diag[diag["passes_cuts"]]
        h = ax.hist2d(ok["delta_t_us"], ok["delayed_nhits"],
                      bins=[np.linspace(gap_us, gap_us + search_us, 60), np.arange(9.5, nhits_max + 1.5, 1.0)],
                      cmin=1)
        fig.colorbar(h[3], ax=ax, label="clusters")
        ax.set_xlabel(r"$\Delta t$ [$\mu$s]")
        ax.set_ylabel("nHits")
        ax.set_title(label)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "delayed_deltat_vs_nhits.png"), dpi=150)
    plt.close(fig)


def plot_raster(label, diag, prompts, outdir, n_rows, search_us, gap_us, seed, nhits_max):
    keys = ["run", "spill_id", "prompt_index"]
    if prompts is not None:
        searched = prompts[keys].drop_duplicates()
    else:
        searched = diag[keys].drop_duplicates()
    rng = np.random.default_rng(seed)
    if len(searched) > n_rows:
        searched = searched.iloc[np.sort(rng.choice(len(searched), n_rows, replace=False))]
    searched = searched.reset_index(drop=True)
    searched["row"] = np.arange(len(searched))
    d = diag.merge(searched, on=keys, how="inner")

    fig, ax = plt.subplots(figsize=(9, max(4, 0.07 * len(searched) + 2)))
    bad = d[~d["passes_cuts"]]
    good = d[d["passes_cuts"] & ~d["is_selected"]]
    sel = d[d["is_selected"]]
    ax.scatter(bad["delta_t_us"], bad["row"], s=6, color="lightgrey", label="fail vertex/overlap cuts")
    sc = ax.scatter(good["delta_t_us"], good["row"], s=14, c=good["delayed_nhits"], cmap="viridis",
                    vmin=10, vmax=nhits_max, label="pass cuts")
    if len(sel):
        ax.scatter(sel["delta_t_us"], sel["row"], s=40, c=sel["delayed_nhits"], cmap="viridis",
                   vmin=10, vmax=nhits_max, edgecolors="k", linewidths=1.2, label="selected")
    ax.axvline(gap_us, color="r", ls=":", lw=1)
    ax.set_xlim(0, gap_us + search_us)
    ax.set_ylim(-1, len(searched))
    ax.invert_yaxis()
    ax.set_xlabel(r"time after the prompt [$\mu$s]")
    ax.set_ylabel("searched prompt (random sample)")
    n_with = sel[keys].drop_duplicates().shape[0]
    ax.set_title(f"{label}: {len(searched)} prompts shown, {n_with} with a selected delayed cluster")
    plt.colorbar(sc, ax=ax, label="delayed nHits")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"delayed_raster_{label}.png"), dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--signal-glob", required=True)
    p.add_argument("--bkg-glob", default=None)
    p.add_argument("--outdir", default="plots_stage6")
    p.add_argument("--search-us", type=float, default=500.0)
    p.add_argument("--gap-us", type=float, default=5.0)
    p.add_argument("--bin-us", type=float, default=10.0)
    p.add_argument("--nhits-max", type=int, default=50)
    p.add_argument("--raster-rows", type=int, default=150)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    sets = []
    diag, prompts = load_set(args.signal_glob, want_bkg=False)
    if diag is None:
        raise SystemExit("No signal diagnostic files found.")
    sets.append(("signal", diag, prompts))
    if args.bkg_glob:
        diag_b, prompts_b = load_set(args.bkg_glob, want_bkg=True)
        if diag_b is not None:
            sets.append(("bkg", diag_b, prompts_b))

    for label, diag, prompts in sets:
        print(f"{label}: {len(diag)} clusters, {int(diag['passes_cuts'].sum())} pass cuts, "
              f"{int(diag['is_selected'].sum())} selected, "
              f"{int(diag['overlaps_other_prompt'].sum())} overlap another Stage-5 candidate")

    plot_nhits(sets, args.outdir, args.nhits_max)
    plot_dt(sets, args.outdir, args.search_us, args.gap_us, args.bin_us)
    plot_2d(sets, args.outdir, args.search_us, args.gap_us, args.nhits_max)
    for label, diag, prompts in sets:
        plot_raster(label, diag, prompts, args.outdir, args.raster_rows, args.search_us, args.gap_us,
                    args.seed, args.nhits_max)
    print(f"Plots written to {args.outdir}")


if __name__ == "__main__":
    main()
