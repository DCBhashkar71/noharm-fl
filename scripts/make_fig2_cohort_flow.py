"""Figure 2: cohort flow for SPARCS 2022 and SPARCS 2024.
Run:  python make_fig2_cohort_flow.py C:\\noharm-fl  Fig02_cohort_flow
Writes Fig02_cohort_flow.pdf and .png. The 2024 adult-cohort and >=100-death rows are computed from the prepared parquet file."""
import sys
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root, out = Path(sys.argv[1]), sys.argv[2]
d = pd.read_parquet(root / "data/interim/sparcs_2024_adults.parquet", columns=["permanent_facility_id", "y"])
h = d.groupby("permanent_facility_id")["y"].agg(["size", "sum"])
k = h[h["sum"] >= 100]
f = lambda v: f"{int(v):,}"
Y22 = [("SPARCS 2022 inpatient discharges (raw)", "n = 2,103,433; deaths = 59,406"),
       ("With a facility ID", "n = 2,098,043; deaths = 59,339; hospitals = 206"),
       ("Excluding palliative facilities (Calvary, 2 IDs)", "n = 2,095,793; deaths = 57,403; hospitals = 204"),
       ("Adults 18+, sex F or M (analysis cohort)", "n = 1,794,116; deaths = 56,609; hospitals = 204"),
       ("Hospitals with $\\geq$100 deaths (main experiments)", "n = 1,653,315; deaths = 54,660; hospitals = 126")]
R22 = ["no facility ID (n = 5,390)", "palliative facility (n = 2,250)", "age under 18 or sex unknown (n = 301,677)",
       "hospitals with < 100 deaths (78 hospitals, n = 140,801)"]
Y24 = [("SPARCS 2024 inpatient discharges (raw)", "n = 2,196,737"),
       ("With a facility ID", "n = 2,191,442"),
       ("Excluding palliative facilities (Calvary)", "n = 2,188,699"),
       ("Adults 18+, sex F or M (analysis cohort)", f"n = {f(len(d))}; deaths = {f(d['y'].sum())}; hospitals = {len(h)}"),
       ("Hospitals with $\\geq$100 deaths (main experiments)", f"n = {f(k['size'].sum())}; deaths = {f(k['sum'].sum())}; hospitals = {len(k)}")]
R24 = ["no facility ID (n = 5,295)", "palliative facility (n = 2,743)", "age under 18 or sex unknown (n = 301,364)",
       f"hospitals with < 100 deaths ({len(h) - len(k)} hospitals, n = {f(len(d) - k['size'].sum())})"]

fig, axs = plt.subplots(1, 2, figsize=(9.2, 5.6))
for ax, title, Y, R in ((axs[0], "(a) SPARCS 2022", Y22, R22), (axs[1], "(b) SPARCS 2024", Y24, R24)):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off"); ax.set_title(title, fontsize=10, fontweight="bold")
    ys = [0.90 - 0.205 * i for i in range(5)]
    for i, ((a, b), y) in enumerate(zip(Y, ys)):
        ax.text(0.30, y, f"{a}\n{b}", ha="center", va="center", fontsize=6.6, bbox=dict(boxstyle="round,pad=0.45", fc="#eaf2fb", ec="#3b6ea5"))
        if i < 4:
            ax.annotate("", xy=(0.30, ys[i + 1] + 0.06), xytext=(0.30, y - 0.06), arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8))
            ax.text(0.80, (y + ys[i + 1]) / 2, "Removed: " + R[i], ha="center", va="center", fontsize=6.2, wrap=True,
                    bbox=dict(boxstyle="round,pad=0.4", fc="#fdecec", ec="#c0504d"))
fig.tight_layout()
fig.savefig(f"{out}.pdf", bbox_inches="tight"); fig.savefig(f"{out}.png", dpi=300, bbox_inches="tight")
print("saved", out)
