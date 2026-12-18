"""
Supplement Section S6.2 (Table S1): spatial-only NNV at n = 1,600 with Stage 2
(IC0) on S_rho, as in Figure 4, and on the larger pattern of U U^T, as in
Section 4. For each pattern: NNV (Stages 1-3), NNV + IC0 (exact Stage 3) and,
once, the Stage-1 approximation alone. Same data sets, levels and scores as
sim_sparsity.py --study=spatial. Also records the diagonal shift of IC0.

Usage (from the repository root):
  python src/python/sim_stage2_pattern.py --levels=2,3,4,5,6 --n-datasets=10
  python src/python/sim_stage2_pattern.py --table-only   # Table S1 from the CSV
Outputs: results_sparsity/spatial_stage2_pattern.csv,
         results_sparsity/table_stage2_pattern.tex (Table S1)
"""
import argparse
import math
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from mirs_sparse import stage1_prior
import large_n as ln
from large_n_spatial import warm_up
from sim_sparsity import LEVELS, dense_laplace, neg_log_density_W

ROOT = Path(__file__).resolve().parents[2]
MODELS = ["gaussian", "logistic", "poisson", "gamma"]


def write_table(csv, out):
    """Table S1: dLS of NNV and NNV + IC0 minus that of the Stage-1
    approximation (paired by data set), averaged over data sets."""
    d = pd.read_csv(csv)
    s1 = d[d.method == "NNV-stage1"][["model", "dataset", "level", "dLS"]]
    x = d[d.method != "NNV-stage1"].merge(s1, on=["model", "dataset", "level"],
                                           suffixes=("", "_s1"))
    x["diff"] = x["dLS"] - x["dLS_s1"]
    x["nnz"] = x["level"].map({lev: 20 * lev for lev in range(2, 7)})
    tab = x.groupby(["method", "pattern", "nnz", "model"])["diff"].mean().unstack("model")
    blocks = [("NNV-exact-S3", "S_rho", r"\NNV{}~+ IC0, $\Srho$", 2),
              ("NNV", "S_rho", r"\NNV{}, $\Srho$", 2),
              ("NNV-exact-S3", "UU^T", r"\NNV{}~+ IC0, $\hU\hU^\top$", 3),
              ("NNV", "UU^T", r"\NNV{}, $\hU\hU^\top$", 2)]
    lines = []
    for b, (method, pattern, title, digits) in enumerate(blocks):
        if (method, pattern) not in tab.index.droplevel("nnz"):
            continue
        if b:
            lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{5}}{{l}}{{{title}}}\\")
        for nnz, row in tab.loc[(method, pattern)].iterrows():
            vals = [f"{row.get(mo, np.nan):.{digits}f}" for mo in MODELS]
            vals = [v.lstrip("-") if float(v) == 0 else v for v in vals]   # no "-0.00"
            lines.append(rf"\quad ${nnz}$ & {' & '.join(vals)} \\")
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default=",".join(ln.DATA_MODELS))
    p.add_argument("--n-datasets", type=int, default=10)
    p.add_argument("--levels", default="2,3,4,5,6")
    p.add_argument("--out", type=Path,
                   default=ROOT / "results_sparsity" / "spatial_stage2_pattern.csv")
    p.add_argument("--table-only", action="store_true",
                   help="Only write Table S1 from an existing --out CSV.")
    a = p.parse_args()
    table = a.out.with_name("table_stage2_pattern.tex")
    if a.table_only:
        write_table(a.out, table)
        return
    a.out.parent.mkdir(parents=True, exist_ok=True)
    levels = [int(v) for v in a.levels.split(",")]
    warm_up()
    noise, recs, methods, P = 0.2, [], None, None
    for model in a.models.split(","):
        for d in range(1, a.n_datasets + 1):
            df = pd.read_csv(ROOT / f"simulation_{model}" /
                             f"{model}_seed{d}_domain1_dim2_n1600_smooth0.5_range0.15.csv")
            X = df[["x1", "x2"]].to_numpy()
            x, z = df["y"].to_numpy(), df["z"].to_numpy()
            n = x.size
            if methods is None:
                methods = []
                for lev in levels:
                    rho = LEVELS[lev - 1][0]
                    for pat in ["S_rho", "UU^T"]:
                        m = ln.nn_method(X, rho)
                        if pat == "UU^T":
                            ln.add_stage2_uut_pattern(m)
                        m.info.update(level=lev, param=rho, pattern=pat)
                        m.Xo = np.ascontiguousarray(X[m.order])
                        methods.append(m)
                P = np.linalg.inv(ln.matern_dense(X, 1.0, 0.15, 0.5))
                P = (P + P.T) / 2
            mu_e, W_e = dense_laplace(P, np.zeros(n), z, model, noise)
            ls_e = neg_log_density_W(x, mu_e, W_e)
            for m in methods:
                xo, zo = x[m.order], z[m.order]
                u = stage1_prior(m.Kptr, m.Kidx, m.Xo, 1.0, 0.15, 0.5, m.bounds)
                nu, V, L, diag = ln.update(m, u, np.zeros(n), zo, model, noise)
                base = {"model": model, "dataset": d, "level": m.info["level"],
                        "rho": m.info["param"], "pattern": m.info["pattern"],
                        "nnz_per_row": m.nnz_per_row, "ic_shift": diag["ic_shift"]}
                recs.append({**base, "method": "NNV",
                             "dLS": ln.neg_log_density_L(xo, nu, L) - ls_e})
                recs.append({**base, "method": "NNV-exact-S3",
                             "dLS": ln.neg_log_density_V(xo, nu, V) - ls_e})
                if m.info["pattern"] == "S_rho":
                    U = sp.csc_matrix((u, m.Kidx, m.Kptr), shape=(n, n)).toarray()
                    mu1, W1 = dense_laplace(U @ U.T, np.zeros(n), zo, model, noise)
                    recs.append({**base, "pattern": "-", "method": "NNV-stage1",
                                 "dLS": neg_log_density_W(xo, mu1, W1) - ls_e})
            print(model, d, flush=True)
            pd.DataFrame(recs).to_csv(a.out, index=False)
    write_table(a.out, table)


if __name__ == "__main__":
    main()
