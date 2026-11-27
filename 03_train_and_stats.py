"""
03_train_and_stats.py
=====================
STEP 3: train the models and test whether the 1D-CNN is REALLY better.

Why 5 random seeds?
-------------------
A neural network starts from random weights and sees the training data in a
random order. Train it twice and you get two slightly different models. A
single lucky run proves nothing, so we train each model 5 times (seeds 42, 101,
202, 303, 404) and report Mean ± Standard Deviation.

Why a paired t-test?
--------------------
For each seed we get one CNN score and one MLP score. They are PAIRED because
both used the same seed and the same data. The paired t-test asks:
    "Is the average difference (CNN - MLP) far enough from 0 that it is
     unlikely to be just random luck?"
If p < 0.05, there is less than a 5% chance of seeing a difference this
large when the true difference is zero, so we call the result "statistically
significant".

Models compared
---------------
  * 1D-CNN       - the main model (2 convolution layers)
  * MLP baseline - same training, but no convolution (just flattens the window)
  * Ridge        - linear regression (deterministic: same result every seed)
  * Persistence  - "tomorrow = today" (no learning at all)

Run:   python 03_train_and_stats.py        (takes about 1-2 minutes on a CPU)
Needs: data/patiala.csv  (from 01_fetch_data.py)
Makes: models/cnn_patiala.pt, results/seed_results.csv, results/statistical_comparison.png
"""

import importlib

import matplotlib
matplotlib.use("Agg")  # draw charts straight to PNG files (no pop-up window)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

utils = importlib.import_module("02_model_and_utils")

# Colours for the charts (one fixed colour per model, used in every plot).
COLORS = {"Actual": "#3b3a38", "1D-CNN": "#2a78d6", "MLP": "#eb6834",
          "Ridge": "#1baf7a", "Persistence": "#8c8b86"}


def describe_significance(p_value, cnn_mean, baseline_mean, name):
    """Turn a p-value into a plain-English conclusion."""
    if p_value >= 0.05:
        return (f"p = {p_value:.4f} >= 0.05 -> NOT statistically significant. "
                f"The difference between 1D-CNN and {name} could be due to random chance.")
    better = "1D-CNN" if cnn_mean < baseline_mean else name
    return (f"p = {p_value:.4f} < 0.05 -> statistically SIGNIFICANT. "
            f"{better} has lower error, and this is unlikely to be random chance.")


def main():
    utils.MODELS_DIR.mkdir(exist_ok=True)
    utils.RESULTS_DIR.mkdir(exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Data: Patiala, 5 features, 7-day window. Train 2021-24, test 2025.
    # ------------------------------------------------------------------
    data = utils.prepare_data(utils.load_city("patiala"))
    y_true = data["y_test_true"]
    print(f"Patiala: {len(data['X_train'])} training windows, {len(y_true)} test days (2025)\n")

    # ------------------------------------------------------------------
    # 2. Train the 1D-CNN and the MLP baseline with each of the 5 seeds.
    # ------------------------------------------------------------------
    rows = []                                # one row of metrics per (model, seed)
    preds = {"1D-CNN": [], "MLP": []}        # test predictions of every run
    for seed in utils.SEEDS:
        for name, model_type in [("1D-CNN", "cnn"), ("MLP", "mlp")]:
            model, y_pred, metrics = utils.run_experiment(data, model_type, seed)
            preds[name].append(y_pred)
            rows.append({"model": name, "seed": seed, **metrics})
            print(f"seed {seed:>3}  {name:<6}  RMSE {metrics['RMSE']:.3f}  "
                  f"MAE {metrics['MAE']:.3f}  R2 {metrics['R2']:.3f}")
            # Keep the seed-42 CNN as "the" Patiala model for script 05.
            if name == "1D-CNN" and seed == 42:
                utils.save_model(model, data, utils.MODELS_DIR / "cnn_patiala.pt")

    # Ridge and Persistence have no randomness: one run each is enough.
    ridge_pred = utils.ridge_baseline(data)
    persistence_pred = utils.persistence_baseline(data)
    ridge = utils.evaluate(y_true, ridge_pred)
    persistence = utils.evaluate(y_true, persistence_pred)

    seed_results = pd.DataFrame(rows)
    seed_results.to_csv(utils.RESULTS_DIR / "seed_results.csv", index=False, float_format="%.4f")

    # ------------------------------------------------------------------
    # 3. Mean ± Standard Deviation over the 5 seeds
    # ------------------------------------------------------------------
    print("\n" + "=" * 66)
    print("RESULTS ON THE 2025 TEST SET (Patiala), 5 seeds")
    print("=" * 66)
    print(f"{'Model':<14}{'RMSE (°C)':>18}{'MAE (°C)':>18}{'R²':>14}")
    print("-" * 66)
    for name in ["1D-CNN", "MLP"]:
        r = seed_results[seed_results["model"] == name]
        print(f"{name:<14}{r['RMSE'].mean():>9.3f} ± {r['RMSE'].std():.3f}"
              f"{r['MAE'].mean():>11.3f} ± {r['MAE'].std():.3f}{r['R2'].mean():>14.3f}")
    for name, m in [("Ridge", ridge), ("Persistence", persistence)]:
        print(f"{name:<14}{m['RMSE']:>9.3f} ± 0.000{m['MAE']:>11.3f} ± 0.000{m['R2']:>14.3f}")
    print("(Ridge and Persistence are deterministic, so their std is 0.)")

    # ------------------------------------------------------------------
    # 4. Paired t-test across seeds: 1D-CNN vs MLP baseline
    # ------------------------------------------------------------------
    cnn = seed_results[seed_results["model"] == "1D-CNN"].sort_values("seed")
    mlp = seed_results[seed_results["model"] == "MLP"].sort_values("seed")

    print("\n" + "=" * 66)
    print("PAIRED t-TEST across the 5 seeds: 1D-CNN vs MLP baseline")
    print("=" * 66)
    summary = {}
    for metric in ["RMSE", "MAE"]:
        t_stat, p_value = stats.ttest_rel(cnn[metric].to_numpy(), mlp[metric].to_numpy())
        print(f"{metric}: t = {t_stat:+.3f}, p = {p_value:.4f}")
        print("   " + describe_significance(p_value, cnn[metric].mean(), mlp[metric].mean(), "MLP"))
        summary[metric] = (t_stat, p_value)
    print("(A negative t means the CNN error is LOWER than the MLP error.)")

    # ------------------------------------------------------------------
    # 5. Extra check: paired t-test on the 365 DAILY errors
    #    For each test day we take the absolute error |actual - predicted|,
    #    averaged over the 5 seeds for the neural models. Then we compare the
    #    CNN with every baseline, day by day. More data points = more power,
    #    but the test assumes the daily differences are independent. Script 07
    #    checks this: their lag-1 autocorrelation is close to 0, so the
    #    assumption holds and the p-values can be trusted.
    # ------------------------------------------------------------------
    daily_abs_error = {
        "1D-CNN": np.mean([np.abs(y_true - p) for p in preds["1D-CNN"]], axis=0),
        "MLP": np.mean([np.abs(y_true - p) for p in preds["MLP"]], axis=0),
        "Ridge": np.abs(y_true - ridge_pred),
        "Persistence": np.abs(y_true - persistence_pred),
    }
    print("\n" + "=" * 66)
    print("EXTRA: PAIRED t-TEST on the 365 daily absolute errors")
    print("=" * 66)
    daily_tests = {}
    for name in ["MLP", "Ridge", "Persistence"]:
        t_stat, p_value = stats.ttest_rel(daily_abs_error["1D-CNN"], daily_abs_error[name])
        print(f"1D-CNN vs {name:<12} mean |error| {daily_abs_error['1D-CNN'].mean():.3f} vs "
              f"{daily_abs_error[name].mean():.3f}   t = {t_stat:+.3f}, p = {p_value:.4f}")
        print("   " + describe_significance(p_value, daily_abs_error["1D-CNN"].mean(),
                                            daily_abs_error[name].mean(), name))
        daily_tests[name] = {"t": t_stat, "p": p_value, "cnn_mae": daily_abs_error["1D-CNN"].mean(),
                             "baseline_mae": daily_abs_error[name].mean()}

    # ------------------------------------------------------------------
    # 6. Plot: forecast vs actual (top) + two error box plots (bottom)
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(14, 9))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.1, 1], hspace=0.35, wspace=0.22)

    # (a) Time series: actual vs predicted for 2025 (seed-42 models)
    ax = fig.add_subplot(grid[0, :])
    dates = data["test_dates"]
    ax.plot(dates, y_true, color=COLORS["Actual"], linewidth=2, label="Actual")
    ax.plot(dates, preds["1D-CNN"][0], color=COLORS["1D-CNN"], linewidth=1.4, label="1D-CNN (seed 42)")
    ax.plot(dates, preds["MLP"][0], color=COLORS["MLP"], linewidth=1.4, alpha=0.85, label="MLP (seed 42)")
    ax.set_title("(a) Next-day maximum temperature, Patiala test year 2025", loc="left", fontsize=12)
    ax.set_ylabel("Max temperature (°C)")
    ax.legend(loc="lower center", ncol=3, frameon=False)

    # (b) RMSE over 5 seeds: box plot per neural model, lines for deterministic baselines
    ax = fig.add_subplot(grid[1, 0])
    box = ax.boxplot([cnn["RMSE"], mlp["RMSE"]], tick_labels=["1D-CNN", "MLP"],
                     patch_artist=True, widths=0.5, medianprops={"color": COLORS["Actual"]})
    for patch, name in zip(box["boxes"], ["1D-CNN", "MLP"]):
        patch.set_facecolor(COLORS[name])
        patch.set_alpha(0.55)
    for values, x in [(cnn["RMSE"], 1), (mlp["RMSE"], 2)]:  # show each seed as a dot
        ax.scatter(np.full(len(values), x), values, color=COLORS["Actual"], s=18, zorder=3)
    for name, m, style in [("Ridge", ridge, "--"), ("Persistence", persistence, ":")]:
        ax.axhline(m["RMSE"], color=COLORS[name], linestyle=style, linewidth=2)
        ax.text(3.05, m["RMSE"], f"{name} {m['RMSE']:.3f}", ha="right", va="bottom",
                fontsize=9, color=COLORS["Actual"])
    ax.set_xlim(0.5, 3.1)
    ax.set_ylabel("Test RMSE (°C)")
    ax.set_title(f"(b) RMSE over 5 seeds  (paired t-test p = {summary['RMSE'][1]:.3f})",
                 loc="left", fontsize=12)

    # (c) Daily absolute errors of all 4 models
    ax = fig.add_subplot(grid[1, 1])
    names = ["1D-CNN", "MLP", "Ridge", "Persistence"]
    box = ax.boxplot([daily_abs_error[n] for n in names], tick_labels=names,
                     patch_artist=True, widths=0.5, showfliers=False, showmeans=True,
                     medianprops={"color": COLORS["Actual"]},
                     meanprops={"marker": "D", "markerfacecolor": "white",
                                "markeredgecolor": COLORS["Actual"], "markersize": 7})
    for patch, name in zip(box["boxes"], names):
        patch.set_facecolor(COLORS[name])
        patch.set_alpha(0.55)
    ax.set_ylabel("Daily |error| (°C)")
    ax.set_title("(c) Daily absolute error, 2025 (◇ = mean, outliers hidden)", loc="left", fontsize=12)

    for a in fig.axes:  # light, recessive grid and no top/right frame lines
        a.grid(axis="y", color="#e4e3df", linewidth=0.8)
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)

    out = utils.RESULTS_DIR / "statistical_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nSaved {out.relative_to(utils.PROJECT_DIR)}")
    print(f"Saved {(utils.RESULTS_DIR / 'seed_results.csv').relative_to(utils.PROJECT_DIR)}")
    model_path = (utils.MODELS_DIR / "cnn_patiala.pt").relative_to(utils.PROJECT_DIR)
    print(f"Saved {model_path} (seed-42 1D-CNN, used by script 05)")

    # ------------------------------------------------------------------
    # 7. Save every number for the dashboard (06_build_dashboard.py)
    # ------------------------------------------------------------------
    summary_table = {}
    for name in ["1D-CNN", "MLP"]:
        r = seed_results[seed_results["model"] == name]
        summary_table[name] = {"RMSE": r["RMSE"].mean(), "RMSE_std": r["RMSE"].std(),
                               "MAE": r["MAE"].mean(), "MAE_std": r["MAE"].std(), "R2": r["R2"].mean()}
    for name, m in [("Ridge", ridge), ("Persistence", persistence)]:
        summary_table[name] = {"RMSE": m["RMSE"], "RMSE_std": 0.0, "MAE": m["MAE"], "MAE_std": 0.0, "R2": m["R2"]}

    json_path = utils.RESULTS_DIR / "stats_results.json"
    utils.save_json({
        "n_train": len(data["X_train"]),
        "dates": [str(d)[:10] for d in data["test_dates"]],
        "actual": y_true,
        "predictions": {"1D-CNN": preds["1D-CNN"][0], "MLP": preds["MLP"][0],  # seed 42
                        "Ridge": ridge_pred, "Persistence": persistence_pred},
        # average absolute error per day over the 5 seeds (used by the daily t-tests)
        # (.tolist() keeps full precision so script 07 reproduces the exact t-tests)
        "daily_abs_error": {k: v.tolist() for k, v in daily_abs_error.items()},
        "seed_results": rows,
        "summary": summary_table,
        "ttest_seeds": {m: {"t": t, "p": p} for m, (t, p) in summary.items()},
        "ttest_daily": daily_tests,
    }, json_path)
    print(f"Saved {json_path.relative_to(utils.PROJECT_DIR)} (numbers for the dashboard)")


if __name__ == "__main__":
    main()
