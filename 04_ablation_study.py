"""
04_ablation_study.py
====================
STEP 4: ABLATION STUDY. Which parts of the model actually matter?

"Ablation" means removing one part at a time and measuring how much worse
(or better) the model becomes. If removing a part makes the error go UP, that
part was helping. If the error does not change, that part was not needed.

Variants (all tested on the SAME 2025 Patiala test days)
--------------------------------------------------------
  Full 1D-CNN          : 5 features, 2 conv layers, 7-day window
  Ablation 1 (Arch.)   : only 1 conv layer (shallow CNN)
  Ablation 2 (Features): no Humidity and no Pressure (Temp, Wind, Rain only)
  Ablation 3 (Window)  : look back 3 days instead of 7

Each variant is trained with the same 5 seeds as script 03, so a difference
caused by a lucky seed does not fool us. We report mean ± std, the change
Δ RMSE = RMSE(variant) - RMSE(full), and a paired t-test p-value against the
Full model.  Δ RMSE > 0 means the variant is WORSE, so the removed part helped.

Run:   python 04_ablation_study.py      (about 1-2 minutes on a CPU)
Makes: results/ablation_results.csv, results/ablation_study.png
"""

import importlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

utils = importlib.import_module("02_model_and_utils")

# name -> (features, window, number of conv layers)
VARIANTS = {
    "Full 1D-CNN": (utils.ALL_FEATURES, 7, 2),
    "Abl. 1: 1 conv layer": (utils.ALL_FEATURES, 7, 1),
    "Abl. 2: no Humidity/Pressure": (["temperature_max", "wind_speed", "precipitation"], 7, 2),
    "Abl. 3: 3-day window": (utils.ALL_FEATURES, 3, 2),
}

BLUE, ORANGE, INK, GRID = "#2a78d6", "#eb6834", "#3b3a38", "#e4e3df"


def main():
    utils.RESULTS_DIR.mkdir(exist_ok=True)
    df = utils.load_city("patiala")

    # ------------------------------------------------------------------
    # Train every variant with every seed
    # ------------------------------------------------------------------
    scores = {}  # variant -> {"RMSE": [5 values], "MAE": [5 values]}
    for name, (features, window, n_conv) in VARIANTS.items():
        data = utils.prepare_data(df, features=features, window=window)
        rmse, mae = [], []
        for seed in utils.SEEDS:
            _, _, m = utils.run_experiment(data, "cnn", seed, n_conv_layers=n_conv)
            rmse.append(m["RMSE"])
            mae.append(m["MAE"])
        scores[name] = {"RMSE": np.array(rmse), "MAE": np.array(mae)}
        print(f"done: {name:<30} ({len(features)} features, {window}-day window, "
              f"{n_conv} conv layer{'s' if n_conv > 1 else ''}, {len(data['y_test_true'])} test days)")

    # ------------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------------
    full = scores["Full 1D-CNN"]
    rows = []
    for name, s in scores.items():
        delta = s["RMSE"].mean() - full["RMSE"].mean()
        # Paired t-test across seeds vs the Full model (not defined for Full vs itself).
        p_value = np.nan if name == "Full 1D-CNN" else stats.ttest_rel(s["RMSE"], full["RMSE"]).pvalue
        rows.append({"variant": name,
                     "RMSE_mean": s["RMSE"].mean(), "RMSE_std": s["RMSE"].std(ddof=1),
                     "MAE_mean": s["MAE"].mean(), "MAE_std": s["MAE"].std(ddof=1),
                     "delta_RMSE": delta, "delta_RMSE_pct": 100 * delta / full["RMSE"].mean(),
                     "p_value_vs_full": p_value})
    table = pd.DataFrame(rows)
    table.to_csv(utils.RESULTS_DIR / "ablation_results.csv", index=False, float_format="%.4f")

    print("\n" + "=" * 92)
    print("ABLATION STUDY - Patiala, test year 2025, mean ± std over 5 seeds")
    print("=" * 92)
    print(f"{'Variant':<30}{'RMSE (°C)':>16}{'MAE (°C)':>16}{'Δ RMSE':>11}{'Δ %':>9}{'p vs Full':>10}")
    print("-" * 92)
    for r in rows:
        p_text = "-" if np.isnan(r["p_value_vs_full"]) else f"{r['p_value_vs_full']:.3f}"
        print(f"{r['variant']:<30}{r['RMSE_mean']:>9.3f} ± {r['RMSE_std']:.3f}"
              f"{r['MAE_mean']:>9.3f} ± {r['MAE_std']:.3f}"
              f"{r['delta_RMSE']:>+11.3f}{r['delta_RMSE_pct']:>+8.1f}%{p_text:>10}")
    print("-" * 92)
    print("Δ RMSE > 0: removing the component made the model WORSE (the component helps).")
    print("Δ RMSE < 0: removing it made the model slightly BETTER (the component was not needed).")
    print("p < 0.05 : the change is statistically significant across the 5 seeds.\n")

    for r in rows[1:]:
        significant = r["p_value_vs_full"] < 0.05
        direction = "worse" if r["delta_RMSE"] > 0 else "better"
        verdict = "significant" if significant else "NOT significant (within seed-to-seed noise)"
        print(f"* {r['variant']}: {abs(r['delta_RMSE']):.3f} °C {direction} -> {verdict}")

    # ------------------------------------------------------------------
    # Chart: (a) RMSE of every variant, (b) Δ RMSE against the Full model
    # ------------------------------------------------------------------
    names = list(scores)
    labels = [n.replace(": ", ":\n") for n in names]
    x = np.arange(len(names))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"wspace": 0.25})

    # (a) bars start at 0 so their heights are honest; error bars = ±1 std over seeds
    ax1.bar(x, table["RMSE_mean"], yerr=table["RMSE_std"], color=BLUE, width=0.6,
            capsize=5, error_kw={"ecolor": INK, "linewidth": 1.2})
    for xi, v in zip(x, table["RMSE_mean"]):
        ax1.text(xi, v + 0.05, f"{v:.3f}", ha="center", va="bottom", fontsize=10, color=INK)
    ax1.set_xticks(x, labels, fontsize=9)
    ax1.set_ylabel("Test RMSE (°C)")
    ax1.set_ylim(0, table["RMSE_mean"].max() * 1.15)
    ax1.set_title("(a) Test RMSE of each variant (mean ± std, 5 seeds)", loc="left", fontsize=12)

    # (b) change against the Full model; orange = worse, blue = better
    deltas = table["delta_RMSE"].to_numpy()[1:]
    colors = [ORANGE if d > 0 else BLUE for d in deltas]
    # Grey band = ±1 std of the Full model across seeds, i.e. normal run-to-run noise.
    # A bar that stays inside the band is too small to mean anything.
    noise = full["RMSE"].std(ddof=1)
    ax2.axhspan(-noise, noise, color=GRID, alpha=0.7, zorder=0)
    ax2.text(len(names) - 0.45, noise, f"seed noise (±1 std of Full = {noise:.3f})",
             ha="right", va="bottom", fontsize=9, color=INK)
    ax2.bar(x[1:], deltas, color=colors, width=0.6)
    ax2.axhline(0, color=INK, linewidth=1)
    span = max(abs(deltas).max(), noise, 0.01)
    for xi, d, p in zip(x[1:], deltas, table["p_value_vs_full"].to_numpy()[1:]):
        ax2.text(xi, d + (0.04 * span if d >= 0 else -0.04 * span), f"{d:+.3f} °C\np = {p:.3f}",
                 ha="center", va="bottom" if d >= 0 else "top", fontsize=9, color=INK)
    ax2.set_xticks(x[1:], labels[1:], fontsize=9)
    ax2.set_xlim(0.4, len(names) - 0.4)
    ax2.set_ylim(-span * 1.6, span * 1.6)
    ax2.set_ylabel("Δ RMSE vs Full model (°C)")
    ax2.set_title("(b) Δ RMSE: above 0 = removed part was helping", loc="left", fontsize=12)

    for a in (ax1, ax2):
        a.grid(axis="y", color=GRID, linewidth=0.8)
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)

    out = utils.RESULTS_DIR / "ablation_study.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nSaved {out.relative_to(utils.PROJECT_DIR)}")
    print(f"Saved {(utils.RESULTS_DIR / 'ablation_results.csv').relative_to(utils.PROJECT_DIR)}")

    # Save every number for the dashboard (06_build_dashboard.py)
    json_path = utils.RESULTS_DIR / "ablation_results.json"
    utils.save_json({
        "variants": [{**r, "p_value_vs_full": None if np.isnan(r["p_value_vs_full"]) else r["p_value_vs_full"],
                      "features": VARIANTS[r["variant"]][0], "window": VARIANTS[r["variant"]][1],
                      "conv_layers": VARIANTS[r["variant"]][2], "rmse_per_seed": scores[r["variant"]]["RMSE"]}
                     for r in rows],
        "seed_noise": noise,
    }, json_path)
    print(f"Saved {json_path.relative_to(utils.PROJECT_DIR)} (numbers for the dashboard)")


if __name__ == "__main__":
    main()
