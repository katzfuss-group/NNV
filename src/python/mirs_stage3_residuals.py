"""
Section 4 and supplement Section S7 (Figure S9): Stage-3 row residuals
1 - V_ii L_ii (Proposition 1) and the diagonal shift of IC0 in the TPW
application, with the final settings of
run_application.sh (exponential Sigma_{1|0} and Q_t, THETA below, random
hold-outs, NNV rho = 5). Stage 2 on the pattern of U U^T (as in Section 4)
and, for comparison, on S_rho (as in Section 3).

  --mode run   runs the filter for each Stage-2 pattern and writes, per
               time point, the IC0 shift, residual summaries and held-out
               scores (stage3_residuals_<pattern>.csv), and the residual
               maps at all time points (residual_maps_<pattern>.npz)
  --mode plot  Figure S9, application-residuals.pdf: residual maps
               of NNV (Stage 2 on U U^T) at t = 1, 6, 11 and the training
               observations at the same times

Usage (from the repository root):
  python src/python/mirs_stage3_residuals.py --mode=run --rho=5 --patterns=UUT,Srho
  python src/python/mirs_stage3_residuals.py --mode=plot
Outputs: application_mirs/residuals/, figures/application-residuals.pdf
"""
import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import large_n as ln
from mirs_estimate7 import (load, make_nnv, matern_table, evolution,
                            stage1_prior_tab, stage1_forecast_tab)
from scipy.stats import norm


def gaussian_scores(z, mean, sd):
    """Held-out scores, as in mirs_filter.gaussian_scores (without its torch
    import)."""
    u = (z - mean) / sd
    crps = sd * (u * (2 * norm.cdf(u) - 1) + 2 * norm.pdf(u) - 1 / np.sqrt(np.pi))
    return {"rmspe": np.sqrt(np.mean((z - mean) ** 2)), "crps": np.mean(crps),
            "logscore": -np.mean(norm.logpdf(z, mean, sd)),
            "picp95": np.mean(np.abs(u) <= norm.ppf(0.975)),
            "mpiw95": np.mean(2 * norm.ppf(0.975) * sd)}


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "application_mirs" / "residuals"
# var0, varQ, range, smoothness, tau^2, diffusion, advection (run_application.sh)
THETA = (54.0, 10.0, 0.2, 0.5, 0.0696949381771818, 4.366135371198055e-08,
         0.0001599539794219)
TIMES = (1, 6, 11)


def run(args):
    OUT.mkdir(parents=True, exist_ok=True)
    data = np.load(args.data_dir / "data.npz")
    side, G, an, coef = load(args.data_dir, scheme="random")
    design = np.column_stack([np.ones(G.shape[0]), G / side])
    trend = design @ coef
    test = data["split"] == 2
    Y = data["Y"]
    var0, varQ, range_, nu, noise, dif, adv = THETA
    for pattern in args.patterns.split(","):
        m = make_nnv(side, G, args.rho, stage2_uut=(pattern == "UUT"))
        print(f"{pattern}: rho {args.rho}, K mean {m.cond_mean:.1f}, nnz/row L "
              f"{m.nnz_per_row:.1f}, Stage-2 entries/col "
              f"{m.info.get('K2_mean', m.cond_mean):.1f}", flush=True)
        tab = matern_table(side, range_, nu)
        Ho = evolution(side, G, m.order, dif, adv)
        n = m.n
        mean, L, recs, maps = np.zeros(n), None, [], {}
        for t in range(an.shape[0]):
            t0 = time.perf_counter()
            z = an[t, m.order]
            if L is None:
                pm = np.zeros(n)
                u = stage1_prior_tab(m.Kptr, m.Kidx, m.Go, var0, tab, m.bounds)
            else:
                pm = Ho @ mean
                F = (Ho @ L).tocsr()
                F.sort_indices()
                u = stage1_forecast_tab(m.Kptr, m.Kidx, F.indptr.astype(np.int64),
                                        F.indices.astype(np.int64), F.data,
                                        m.Go, varQ, tab, m.bounds, n)
            mean, V, L, diag = ln.update(m, u, pm, z, "gaussian", noise)
            elapsed = time.perf_counter() - t0
            res = 1 - V.tocsr().diagonal() * L.diagonal()
            var = np.asarray(L.multiply(L).sum(axis=1)).ravel()
            grid_res, mu, sd = np.empty(n), np.empty(n), np.empty(n)
            grid_res[m.order], mu[m.order], sd[m.order] = res, mean, np.sqrt(var)
            maps[f"t{t + 1}"] = grid_res.astype(np.float32)
            obs = ~np.isnan(an[t])
            k = test[t]
            rec = {"t": t + 1, "pattern": pattern, "rho": args.rho,
                   "ic_shift": diag["ic_shift"], "cg_iters": diag["cg_iters"],
                   "res_median": np.median(res), "res_q99": np.quantile(res, .99),
                   "res_max": res.max(), "eps2": res.sum(),
                   "res_median_obs": np.median(grid_res[obs]),
                   "res_median_unobs": np.median(grid_res[~obs]),
                   "seconds": elapsed,
                   **gaussian_scores(Y[t, k], mu[k] + trend[k], np.sqrt(sd[k] ** 2 + noise))}
            recs.append(rec)
            print({k_: (round(v, 6) if isinstance(v, float) else v)
                   for k_, v in rec.items()}, flush=True)
            pd.DataFrame(recs).to_csv(OUT / f"stage3_residuals_{pattern}.csv", index=False)
        np.savez_compressed(OUT / f"residual_maps_{pattern}.npz", **maps)


def plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    FIGURE_DIR = ROOT / "figures"   # as in plot_results.py (without its torch import)
    plt.rcParams.update({"font.size": 12})

    def _map_axes(ax):   # as in mirs_app_plot.py
        ax.set_xticks([-120, -105, -90])
        ax.set_yticks([25, 35, 45])
    grid = pd.read_csv(args.data_dir / "grid.csv")
    side = int(np.sqrt(len(grid)))
    lon = grid["lon"].to_numpy().reshape(side, side)
    lat = grid["lat"].to_numpy().reshape(side, side)
    split = np.load(args.data_dir / "data.npz")["split"]
    maps = np.load(OUT / f"residual_maps_{args.pattern}.npz")
    fig, axes = plt.subplots(1, len(TIMES), figsize=(12.5, 3.9), layout="constrained",
                             sharey=True)
    for c, t in enumerate(TIMES):
        ax = axes[c]
        r = np.maximum(maps[f"t{t}"], 1e-12).reshape(side, side)
        im = ax.pcolormesh(lon, lat, r, norm=LogNorm(1e-8, 1e-3), cmap="viridis",
                           shading="nearest", rasterized=True)
        # outline of the observed cells at time t (training and held-out)
        obs = (split[t - 1] > 0).reshape(side, side).astype(float)
        ax.contour(lon, lat, obs, levels=[0.5], colors="white", linewidths=0.6)
        ax.set_title(f"$t={t}$")
        ax.set_xlabel("longitude")
        _map_axes(ax)
    axes[0].set_ylabel("latitude")
    fig.colorbar(im, ax=axes, shrink=0.9, extend="both").set_label(
        r"$1-V_{ii}\widehat L_{ii}$")
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / "application-residuals.pdf", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["run", "plot"], required=True)
    p.add_argument("--data-dir", type=Path, default=ROOT / "application_mirs")
    p.add_argument("--rho", type=float, default=5.0)
    p.add_argument("--patterns", default="UUT,Srho")
    p.add_argument("--pattern", default="UUT", help="Pattern of the plotted maps.")
    a = p.parse_args()
    {"run": run, "plot": plot}[a.mode](a)


if __name__ == "__main__":
    main()
