"""
07_paper_assets.py
==================
STEP 7: create the figures and extra numbers for the IEEE paper (paper/ folder).

The PNG charts from scripts 03-05 are designed for a screen. An IEEE paper is
printed in two narrow columns (3.5 inches wide each), so this script redraws the
results as small VECTOR figures (PDF) with Times-style fonts at 8 pt, which stay
sharp at any zoom. Lines also differ in style (solid/dashed/dotted), not only in
colour, so the figures still work when printed in black and white.

It also computes three extra analyses reported in the paper:
  1. descriptive statistics of both datasets,
  2. error (MAE) per season (winter, pre-monsoon, monsoon, post-monsoon),
  3. an autocorrelation check for the daily paired t-tests. The t-test assumes
     the 365 daily error differences are independent. If neighbouring days were
     correlated, they would be worth fewer than 365 independent samples. The
     "effective sample size" is
         n_eff = n (1 - r1) / (1 + r1)
     where r1 is the lag-1 autocorrelation of the daily error differences.

Nothing is trained here. Everything is read from results/ and data/.

Run:   python 07_paper_assets.py          (after scripts 01-05)
Makes: paper/figures/*.pdf, paper/paper_numbers.json
"""

import importlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

utils = importlib.import_module("02_model_and_utils")

PAPER_DIR = utils.PROJECT_DIR / "paper"
FIG_DIR = PAPER_DIR / "figures"

# IEEE column widths in inches
ONE_COL, TWO_COL = 3.5, 7.16
INK, GRID = "#2b2a28", "#dddcd7"
C = {"Actual": INK, "1D-CNN": "#2a78d6", "MLP": "#eb6834", "Ridge": "#1baf7a", "Persistence": "#8c8b86",
     "Patiala": "#2a78d6", "Mumbai": "#eb6834", "Delhi": "#1baf7a"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "lines.linewidth": 1.0,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "pdf.fonttype": 42,  # embed TrueType fonts (required by IEEE PDF eXpress)
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

SEASONS = {"Winter (DJF)": [12, 1, 2], "Pre-monsoon (MAM)": [3, 4, 5],
           "Monsoon (JJAS)": [6, 7, 8, 9], "Post-monsoon (ON)": [10, 11]}


def load(name):
    return json.loads((utils.RESULTS_DIR / name).read_text(encoding="utf-8"))


def save(fig, name):
    fig.savefig(FIG_DIR / name)
    plt.close(fig)
    print(f"   figures/{name}")


def autocorr_corrected_ttest(a, b):
    """Paired t-test on a-b, plus the same test with an effective sample size."""
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    t, p = stats.ttest_rel(a, b)
    r1 = np.corrcoef(d[:-1], d[1:])[0, 1]                  # lag-1 autocorrelation
    n_eff = n * (1 - r1) / (1 + r1) if r1 > 0 else n
    t_adj = d.mean() / (d.std(ddof=1) / np.sqrt(n_eff))
    p_adj = 2 * stats.t.sf(abs(t_adj), df=n_eff - 1)
    return {"t": t, "p": p, "r1": r1, "n_eff": n_eff, "t_adj": t_adj, "p_adj": p_adj, "mean_diff": d.mean()}


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    S, A, X = load("stats_results.json"), load("ablation_results.json"), load("cross_dataset_results.json")
    patiala, mumbai, delhi = utils.load_city("patiala"), utils.load_city("mumbai"), utils.load_city("delhi")
    numbers = {}

    # ------------------------------------------------------------------
    # 1. Descriptive statistics of both datasets
    # ------------------------------------------------------------------
    desc = {}
    for name, df in [("Patiala", patiala), ("Mumbai", mumbai), ("Delhi", delhi)]:
        desc[name] = {f: {"mean": df[f].mean(), "std": df[f].std(), "min": df[f].min(), "max": df[f].max()}
                      for f in utils.ALL_FEATURES}
        desc[name]["change_std"] = float(np.std(np.diff(df["temperature_max"])))
        desc[name]["lag1_autocorr_temp"] = float(df["temperature_max"].autocorr(1))
    numbers["descriptive"] = desc

    # ------------------------------------------------------------------
    # 2. Seasonal MAE on the Patiala 2025 test year (seed-42 neural models)
    # ------------------------------------------------------------------
    dates = pd.to_datetime(S["dates"])
    actual = np.array(S["actual"])
    seasonal = {}
    for season, months in SEASONS.items():
        mask = dates.month.isin(months)
        seasonal[season] = {"days": int(mask.sum())}
        for model, pred in S["predictions"].items():
            seasonal[season][model] = float(np.mean(np.abs(actual[mask] - np.array(pred)[mask])))
    numbers["seasonal_mae"] = seasonal

    # ------------------------------------------------------------------
    # 3. Daily paired t-tests with autocorrelation correction
    # ------------------------------------------------------------------
    err = {k: np.array(v) for k, v in S["daily_abs_error"].items()}
    numbers["daily_tests_corrected"] = {
        f"1D-CNN vs {b}": autocorr_corrected_ttest(err["1D-CNN"], err[b]) for b in ["MLP", "Ridge", "Persistence"]}

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------
    print("Writing figures:")
    years = patiala["date"]
    test_start = pd.Timestamp(utils.TEST_START)

    # Fig. data: max temperature and surface pressure of both cities
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 2.0))
    for ax, feature, label in [(axes[0], "temperature_max", "Daily max. temperature (°C)"),
                               (axes[1], "pressure", "Surface pressure (hPa)")]:
        ax.axvspan(test_start, years.iloc[-1], color="#2a78d6", alpha=0.08, lw=0)
        ax.plot(years, patiala[feature], color=C["Patiala"], lw=0.6, label="Patiala (Dataset A)")
        ax.plot(years, mumbai[feature], color=C["Mumbai"], lw=0.6, ls=(0, (4, 1.5)), label="Mumbai (Dataset B)")
        ax.plot(years, delhi[feature], color=C["Delhi"], lw=0.6, ls=(0, (1, 1)), label="New Delhi (Dataset C)")
        ax.set_ylabel(label)
        ax.text(test_start + pd.Timedelta(days=8), ax.get_ylim()[1], "test", va="top", fontsize=7, color=INK)
    axes[0].set_title("(a) Maximum temperature", loc="left")
    axes[1].set_title("(b) Surface pressure", loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, handlelength=2.5, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_data.pdf")

    # Fig. forecast: full test year (a) and pre-monsoon zoom (b)
    pred = {k: np.array(v) for k, v in S["predictions"].items()}
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 2.1), gridspec_kw={"width_ratios": [1.6, 1]})
    axes[0].plot(dates, actual, color=INK, lw=1.0, label="Observed")
    axes[0].plot(dates, pred["1D-CNN"], color=C["1D-CNN"], lw=0.8, ls=(0, (3, 1)), label="1D-CNN")
    axes[0].set_title("(a) Patiala test year 2025", loc="left")
    axes[0].set_ylabel("Max. temperature (°C)")
    axes[0].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    zoom = (dates >= "2025-04-15") & (dates <= "2025-06-15")
    axes[1].plot(dates[zoom], actual[zoom], color=INK, lw=1.1, marker="o", ms=1.8, label="Observed")
    axes[1].plot(dates[zoom], pred["1D-CNN"][zoom], color=C["1D-CNN"], lw=0.9, ls=(0, (3, 1)), label="1D-CNN")
    axes[1].plot(dates[zoom], pred["Persistence"][zoom], color=C["Persistence"], lw=0.9, ls=":", label="Persistence")
    axes[1].set_title("(b) Detail, 15 Apr – 15 Jun", loc="left")
    axes[1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
    axes[1].xaxis.set_major_locator(matplotlib.dates.DayLocator(bymonthday=[1, 15]))
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, handlelength=2.5, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_forecast.pdf")

    # Fig. seeds: RMSE of every run
    seed_df = pd.DataFrame(S["seed_results"])
    fig, ax = plt.subplots(figsize=(ONE_COL, 1.75))
    rows = [("1D-CNN", "o"), ("MLP", "s")]
    for k, (name, marker) in enumerate(rows):
        v = seed_df[seed_df["model"] == name]["RMSE"].to_numpy()
        ax.scatter(v, np.full(len(v), k), color=C[name], marker=marker, s=22, edgecolor="white", lw=0.5, zorder=3)
        ax.errorbar(v.mean(), k + 0.28, xerr=v.std(ddof=1), fmt="|", color=INK, ms=8, capsize=2.5, lw=0.8)
    for name, ls in [("Ridge", "--"), ("Persistence", ":")]:
        ax.axvline(S["summary"][name]["RMSE"], color=C[name], ls=ls, lw=1.1)
        ax.text(S["summary"][name]["RMSE"], 1.62, f" {name}", fontsize=7, va="top", ha="left" if name == "Ridge" else "right")
    ax.set_yticks([0, 1], [r[0] for r in rows])
    ax.set_ylim(-0.5, 1.7)
    ax.set_xlabel("Test RMSE (°C)")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_seeds.pdf")

    # Fig. ablation: delta RMSE against seed noise
    variants = A["variants"][1:]
    fig, ax = plt.subplots(figsize=(ONE_COL, 1.75))
    noise = A["seed_noise"]
    ax.axvspan(-noise, noise, color="#8c8b86", alpha=0.18, lw=0)
    y = np.arange(len(variants))[::-1]
    for yi, v in zip(y, variants):
        d = v["delta_RMSE"]
        sd = np.std(np.array(v["rmse_per_seed"]) - np.array(A["variants"][0]["rmse_per_seed"]), ddof=1)
        ax.barh(yi, d, height=0.5, color=C["MLP"] if d > 0 else C["1D-CNN"], hatch="" if d > 0 else "////",
                edgecolor="white", lw=0)
        ax.errorbar(d, yi, xerr=sd, fmt="none", ecolor=INK, capsize=2.5, lw=0.7)
        ax.text(max(d + sd, noise) + 0.0015, yi, f"p = {v['p_value_vs_full']:.2f}", va="center", fontsize=7)
    ax.axvline(0, color=INK, lw=0.7)
    labels = {"Abl. 1: 1 conv layer": "A1: one conv layer", "Abl. 2: no Humidity/Pressure": "A2: no RH & pressure",
              "Abl. 3: 3-day window": "A3: 3-day window"}
    ax.set_yticks(y, [labels.get(v["variant"], v["variant"]) for v in variants])
    lim = max(noise, max(abs(v["delta_RMSE"]) for v in variants)) * 2.6
    ax.set_xlim(-lim, lim)
    ax.set_xlabel(r"$\Delta$RMSE vs. full model (°C)")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_ablation.pdf")

    # Fig. cross-dataset: per-seed RMSE of zero-shot vs in-domain for each target (a, b) + input shift (c)
    targets = [("delhi", "New Delhi (C)", C["Ridge"]), ("mumbai", "Mumbai (B)", C["Mumbai"])]
    fig, axes = plt.subplots(1, 3, figsize=(TWO_COL, 2.1), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    for ax, (key, label, color), tag in zip(axes[:2], targets, "ab"):
        t = X["targets"][key]
        for k, (mode, mcolor, marker) in enumerate([("Zero-shot", C["Patiala"], "o"), ("In-domain", color, "s")]):
            v = np.array(t["rmse_per_seed"][mode])
            ax.scatter(v, np.full(len(v), k), color=mcolor, marker=marker, s=20, edgecolor="white", lw=0.5, zorder=3)
            ax.errorbar(v.mean(), k + 0.3, xerr=v.std(ddof=1), fmt="|", color=INK, ms=7, capsize=2.5, lw=0.8)
        ax.axvline(t["metrics"]["Persistence"]["RMSE"], color=C["Persistence"], ls=":", lw=1.1)
        ax.text(t["metrics"]["Persistence"]["RMSE"], 1.66, "Persistence ", fontsize=6.5, ha="right", va="top")
        ax.set_yticks([0, 1], ["Zero-shot\n(trained on A)", "In-domain"])
        ax.set_ylim(-0.6, 1.7)
        ax.set_xlabel("Test RMSE (°C)")
        ax.set_title(f"({tag}) {label}: p = {t['ttest']['p']:.3f}", loc="left")
        ax.grid(axis="y", visible=False)
    pretty = {"temperature_max": "Temperature", "humidity": "Humidity", "wind_speed": "Wind speed",
              "pressure": "Pressure", "precipitation": "Precipitation"}
    feats = list(X["targets"]["mumbai"]["input_shift"])[::-1]
    for (key, label, color), off, marker in zip(targets, [-0.17, 0.17], ["o", "s"]):
        vals = [X["targets"][key]["input_shift"][f] for f in feats]
        axes[2].barh(np.arange(len(feats)) + off, vals, height=0.32, color=color, label=label.split(" (")[0])
    axes[2].axvline(0, color=INK, lw=0.6)
    axes[2].set_yticks(range(len(feats)), [pretty[f] for f in feats])
    axes[2].set_xlabel(r"Shift of 2025 mean ($\sigma_A$ units)")
    axes[2].set_title("(c) Input covariate shift", loc="left")
    axes[2].legend(loc="lower right", frameon=False)
    axes[2].grid(axis="y", visible=False)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_cross.pdf")

    # Fig. architecture: block diagram of the 1D-CNN (shapes from the real model)
    fig, ax = plt.subplots(figsize=(TWO_COL, 1.35))
    ax.set_xlim(0, 100); ax.set_ylim(0, 20); ax.axis("off")
    blocks = [("Input\n" + r"$\mathbf{X}_t$", "7 × 5", "#eef0f3", 8.5),
              ("Conv1D, k = 3\n32 filters, ReLU", "32 × 7", "#dbe8fa", 14),
              ("Conv1D, k = 3\n64 filters, ReLU", "64 × 7", "#dbe8fa", 14),
              ("MaxPool1D\nsize 2", "64 × 3", "#e8e4fb", 10.5),
              ("Flatten", "192", "#eef0f3", 8.5),
              ("Dense 32\nReLU", "32", "#fde6dc", 9),
              ("Dense 1", r"$\Delta\hat{T}_{t+1}$", "#fde6dc", 8.5)]
    gap, x = 2.3, 0.5
    for k, (text, shape, color, w) in enumerate(blocks):
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x, 7), w, 10, boxstyle="round,pad=0.02,rounding_size=1.2",
                                                       fc=color, ec=INK, lw=0.6))
        ax.text(x + w / 2, 12, text, ha="center", va="center", fontsize=6.8)
        ax.text(x + w / 2, 4.2, shape, ha="center", va="center", fontsize=7, color="#4d5562")
        if k < len(blocks) - 1:
            ax.annotate("", xy=(x + w + gap - 0.2, 12), xytext=(x + w + 0.2, 12),
                        arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK, mutation_scale=7))
        x += w + gap
    x0, xe = 0.5, x - gap
    ax.annotate("", xy=(xe + 3.2, 12), xytext=(xe + 0.2, 12), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK, mutation_scale=7))
    ax.text(xe + 3.6, 12, r"$+\,T_t \;\rightarrow\; \hat{T}_{t+1}$", ha="left", va="center", fontsize=7.5)
    ax.text(x0, 0.6, "Output shapes (channels × time) shown below each block; batch dimension omitted. "
            "Total trainable parameters: 12,929.", fontsize=6.5, color="#4d5562")
    save(fig, "fig_arch.pdf")

    # ------------------------------------------------------------------
    # Save and print the extra numbers
    # ------------------------------------------------------------------
    utils.save_json(numbers, PAPER_DIR / "paper_numbers.json")
    print("\nSeasonal MAE (°C), Patiala 2025, seed-42 neural models:")
    print(f"{'Season':<20}{'days':>5}" + "".join(f"{m:>13}" for m in S["predictions"]))
    for season, row in seasonal.items():
        print(f"{season:<20}{row['days']:>5}" + "".join(f"{row[m]:>13.3f}" for m in S["predictions"]))
    print("\nDaily paired t-tests with autocorrelation correction:")
    for name, r in numbers["daily_tests_corrected"].items():
        print(f"{name:<24} t = {r['t']:+.3f} p = {r['p']:.4f} | r1 = {r['r1']:.3f}  n_eff = {r['n_eff']:.0f}  "
              f"t_adj = {r['t_adj']:+.3f}  p_adj = {r['p_adj']:.4f}")
    print("\nDescriptive statistics (mean ± std, [min, max]):")
    for city, d in desc.items():
        print(f"  {city}: " + "; ".join(f"{f} {v['mean']:.1f}±{v['std']:.1f} [{v['min']:.1f},{v['max']:.1f}]"
                                        for f, v in d.items() if isinstance(v, dict)))
        print(f"     std of day-to-day change {d['change_std']:.2f} °C, lag-1 autocorrelation {d['lag1_autocorr_temp']:.3f}")
    print(f"\nSaved {(PAPER_DIR / 'paper_numbers.json').relative_to(utils.PROJECT_DIR)}")


if __name__ == "__main__":
    main()
