"""Side-by-side certificate results, seeds 110-114: 2022, within-2024, and 2022 models tested on 2024.
Run from the ORIGINAL folder:  python scripts/compare_years.py ../noharm-fl-2024"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
COPY = Path(sys.argv[1]).resolve()
SEEDS = [110, 111, 112, 113, 114]
RUNS = {"2022": (ROOT, "cert_full_seed{}.csv"),
        "2024": (COPY, "cert_full_seed{}.csv"),
        "2022->2024": (ROOT, "temporal_2024_seed{}.csv")}


def harm(r, pre, eps, delta):
    diff, se = r[f"{pre}__diff"].values, r[f"{pre}__se"].values
    z = np.where(se > 0, (diff - eps) / np.where(se > 0, se, 1), -np.inf)
    lm = multipletests(1 - stats.norm.cdf(z), alpha=0.05, method="holm")[0]
    cm = r[f"{pre}__gaplb"].values > delta
    return lm.sum(), cm.sum()


out = []
for run, (root, pat) in RUNS.items():
    files = [root / "outputs/tables" / pat.format(s) for s in SEEDS]
    files = [f for f in files if f.exists()]
    if not files:
        print(f"{run}: no result files yet, skipped")
        continue
    for eps, delta in [(0.005, 0.01), (0.01, 0.015), (0.02, 0.02)]:
        for label, pre in [("pooled", "pool_full"), ("fine-tuned", "ft_full"),
                           ("certified pooled", f"cert_pool_e{eps}_d{delta}"),
                           ("certified fine-tuned", f"cert_ft_e{eps}_d{delta}")]:
            v = []
            for f in files:
                r = pd.read_csv(f)
                lh, ch = harm(r, pre, eps, delta)
                nl = (r[f"{pre}__blend"] > 0).sum() if pre.startswith("cert") else np.nan
                v.append((len(r), lh, ch, nl, r[f"{pre}__diff"].mean(), (r[f"{pre}__auroc"] - r["local__auroc"]).mean()))
            m = np.array(v, float).mean(axis=0)
            out.append((run, len(files), eps, delta, label, *m))

res = pd.DataFrame(out, columns=["run", "seeds", "eps", "delta", "method", "hospitals", "loss_harmed",
                                 "calib_harmed", "given_nonlocal", "mean_loss_diff", "auroc_gain"]).round(5)
res.to_csv(ROOT / "outputs/tables/compare_2022_2024.csv", index=False)
print(res.to_string(index=False))
