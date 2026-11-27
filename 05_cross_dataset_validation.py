"""
05_cross_dataset_validation.py
==============================
STEP 5: CROSS-DATASET VALIDATION. Does the model work in other cities?

The CNN trained ONLY on Patiala (Dataset A) is tested on two new cities:
  * Dataset B - Mumbai   : coastal, sea level, very different climate ("far" transfer)
  * Dataset C - New Delhi: inland, ~250 km from Patiala, similar climate ("near" transfer)
Testing on both shows how the error depends on HOW DIFFERENT the new city is.

Patiala (inland Punjab, 257 m altitude) has hot summers (up to ~46 °C), cool
winters (~12-15 °C) and big day-to-day swings. Delhi (214 m) lies on the same
Indo-Gangetic plain and has a similar climate. Mumbai (sea level) stays mostly
between about 27 and 37 °C all year, and the sea keeps temperature changes small.

For each target city we compare, on the SAME 2025 test days:
  1. ZERO-SHOT  : the Patiala-trained CNN used WITHOUT any retraining. It even uses
                  Patiala's scaling statistics, because in a true zero-shot setting
                  we know nothing about the new city.
  2. IN-DOMAIN  : an identical CNN trained on that city's own 2021-2024 data.
  3. PERSISTENCE: "tomorrow = today", the minimum bar.
The difference between 1 and 2 is the DOMAIN-SHIFT GAP: the price of using a model
outside the climate it was trained on.

Like script 03, every model is trained with the 5 seeds (42, 101, 202, 303, 404):
the Patiala model of seed s is compared with the target-city model of seed s, and
a paired t-test tells us whether the gap is real or just seed-to-seed noise.
The seed-42 Patiala model is loaded from models/cnn_patiala.pt (saved by script 03);
the script checks that retraining seed 42 reproduces it exactly.

Run:   python 05_cross_dataset_validation.py       (about 1 minute on a CPU)
Needs: models/cnn_patiala.pt (from 03_train_and_stats.py), data/mumbai.csv, data/delhi.csv
Makes: models/cnn_mumbai.pt, models/cnn_delhi.pt (seed 42),
       results/cross_dataset_validation.png, results/cross_dataset_results.json
"""

import importlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

utils = importlib.import_module("02_model_and_utils")

TARGETS = {"mumbai": "Mumbai", "delhi": "Delhi"}
INK, GRID = "#3b3a38", "#e4e3df"
ZERO_COLOR, IN_COLOR = "#eb6834", "#2a78d6"


def summarise(metric_list):
    """Mean and standard deviation of RMSE, MAE and R² over the seeds."""
    out = {}
    for m in ["RMSE", "MAE", "R2"]:
        values = np.array([r[m] for r in metric_list])
        out[m], out[m + "_std"] = float(values.mean()), float(values.std(ddof=1))
    return out


def evaluate_target(key, patiala_models, patiala_scaler, ckpt):
    """Run zero-shot, in-domain and persistence on one target city, for every seed."""
    df = utils.load_city(key)

    # Scale the new city with PATIALA's mean/std for zero-shot (what the Patiala model expects),
    # and with its OWN mean/std for the in-domain model.
    zero_data = utils.prepare_data(df, ckpt["features"], ckpt["window"], scaler=patiala_scaler)
    own_data = utils.prepare_data(df)
    y_true = zero_data["y_test_true"]
    assert np.allclose(own_data["y_test_true"], y_true)  # same test days for both models

    runs = {"Zero-shot": [], "In-domain": []}   # metrics of every seed
    preds = {}
    for seed in utils.SEEDS:
        pred_zero = utils.predict(patiala_models[seed], zero_data["X_test"], zero_data["today_temp_test"])
        model, pred_in, _ = utils.run_experiment(own_data, "cnn", seed=seed)
        runs["Zero-shot"].append(utils.evaluate(y_true, pred_zero))
        runs["In-domain"].append(utils.evaluate(y_true, pred_in))
        if seed == 42:  # keep the seed-42 model and predictions for plots and the live dashboard
            utils.save_model(model, own_data, utils.MODELS_DIR / f"cnn_{key}.pt")
            preds = {"Zero-shot": pred_zero, "In-domain": pred_in, "Persistence": zero_data["today_temp_test"]}

    persistence = utils.evaluate(y_true, zero_data["today_temp_test"])
    metrics = {"Zero-shot": summarise(runs["Zero-shot"]), "In-domain": summarise(runs["In-domain"]),
               "Persistence": {**persistence, "RMSE_std": 0.0, "MAE_std": 0.0, "R2_std": 0.0}}

    # Paired t-test: Patiala model of seed s vs target-city model of seed s
    rmse_zero = np.array([r["RMSE"] for r in runs["Zero-shot"]])
    rmse_in = np.array([r["RMSE"] for r in runs["In-domain"]])
    t_stat, p_value = stats.ttest_rel(rmse_zero, rmse_in)

    # How different are this city's 2025 inputs? Measured in Patiala standard deviations:
    # 0 = typical Patiala value, +2 = two Patiala standard deviations higher.
    x_mean, x_std = patiala_scaler
    test_mean = df[df["date"] >= utils.TEST_START][ckpt["features"]].mean().to_numpy()
    shift = (test_mean - x_mean) / x_std

    gap = metrics["Zero-shot"]["RMSE"] - metrics["In-domain"]["RMSE"]
    return {
        "metrics": metrics,
        "rmse_per_seed": {"Zero-shot": rmse_zero, "In-domain": rmse_in},
        "ttest": {"t": t_stat, "p": p_value},
        "gap": gap,
        "gap_pct": 100 * gap / metrics["In-domain"]["RMSE"],
        "input_shift": dict(zip(ckpt["features"], shift)),
        "change_std": float(np.std(np.diff(df[utils.TARGET]))),
        "dates": [str(d)[:10] for d in zero_data["test_dates"]],
        "actual": y_true,
        "predictions": preds,  # seed 42
        "metrics_seed42": {k: utils.evaluate(y_true, v) for k, v in preds.items()},
    }


def explain(name, r, patiala_change_std, features):
    """Plain-English explanation of one city's result (numbers filled in automatically)."""
    zero, inside, persist = r["metrics"]["Zero-shot"], r["metrics"]["In-domain"], r["metrics"]["Persistence"]
    print(f"\nWHAT THIS MEANS FOR {name.upper()}")
    print(f"* Without retraining, the Patiala model forecasts {name} with RMSE {zero['RMSE']:.2f} °C; "
          f"a model trained on {name} itself gets {inside['RMSE']:.2f} °C "
          f"(gap {r['gap']:+.2f} °C, {r['gap_pct']:+.1f}%; mean of 5 seeds).")
    p = r["ttest"]["p"]
    if p >= 0.05:
        print(f"  Paired t-test over seeds: p = {p:.3f} -> the gap is NOT significant (within seed-to-seed noise).")
    elif r["gap"] > 0:
        print(f"  Paired t-test over seeds: p = {p:.3f} -> the gap is SIGNIFICANT: local training helps.")
    else:
        print(f"  Paired t-test over seeds: p = {p:.3f} -> the Patiala model is SIGNIFICANTLY better than local "
              "training: Patiala's weather is a good teacher for this city.")
    if zero["RMSE"] < persist["RMSE"]:
        print(f"* The zero-shot model beats 'tomorrow = today' ({persist['RMSE']:.2f} °C): what it learned in "
              "Patiala carries over.")
    else:
        print(f"* The zero-shot model does NOT beat 'tomorrow = today' ({persist['RMSE']:.2f} °C): what it "
              "learned in Patiala does not help here without local training.")
    shift = np.array([r["input_shift"][f] for f in features])
    biggest = int(np.argmax(np.abs(shift)))
    print(f"* Biggest input shift: '{features[biggest]}' ({shift[biggest]:+.1f} Patiala standard deviations).")
    if features[biggest] == "pressure" and abs(shift[biggest]) > 2:
        print("  Surface pressure depends on ALTITUDE: this city is much lower than Patiala (257 m), so its air "
              "pressure is always higher, even on an ordinary day.")
    print(f"* Day-to-day temperature changes: std {r['change_std']:.2f} °C here vs {patiala_change_std:.2f} °C in "
          "Patiala. Calmer weather means smaller errors (lower RMSE) but also a lower R², because R² compares the "
          "error with how much the temperature varies.")


def make_figure(results):
    """One row per target city: zero-shot parity, in-domain parity, and the 2025 forecast (seed 42)."""
    fig = plt.figure(figsize=(16, 4.6 * len(results)))
    grid = fig.add_gridspec(len(results), 3, width_ratios=[1, 1, 2.2], hspace=0.42, wspace=0.28)
    for row, (key, r) in enumerate(results.items()):
        name = TARGETS[key]
        y = np.array(r["actual"])
        preds = {k: np.array(v) for k, v in r["predictions"].items()}
        lo = np.floor(min(y.min(), preds["Zero-shot"].min(), preds["In-domain"].min())) - 1
        hi = np.ceil(max(y.max(), preds["Zero-shot"].max(), preds["In-domain"].max())) + 1
        for col, (label, color) in enumerate([("Zero-shot", ZERO_COLOR), ("In-domain", IN_COLOR)]):
            ax = fig.add_subplot(grid[row, col])
            m = r["metrics_seed42"][label]
            ax.plot([lo, hi], [lo, hi], color=INK, linewidth=1, linestyle="--")
            ax.scatter(y, preds[label], s=10, alpha=0.6, color=color, edgecolors="none")
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal")
            ax.set_xlabel("Actual max temperature (°C)")
            ax.set_ylabel("Predicted (°C)")
            source = "Patiala" if label == "Zero-shot" else name
            ax.set_title(f"{name}: {label} (trained on {source}, seed 42)\nRMSE {m['RMSE']:.3f}  "
                         f"MAE {m['MAE']:.3f}  R² {m['R2']:.3f}", loc="left", fontsize=11)
        ax = fig.add_subplot(grid[row, 2])
        dates = np.array(r["dates"], dtype="datetime64[D]")
        ax.plot(dates, y, color=INK, linewidth=1.8, label="Actual")
        ax.plot(dates, preds["Zero-shot"], color=ZERO_COLOR, linewidth=1.1, label="Zero-shot (Patiala model)")
        ax.plot(dates, preds["In-domain"], color=IN_COLOR, linewidth=1.1, alpha=0.85, label=f"In-domain ({name} model)")
        ax.set_ylabel("Max temperature (°C)")
        ax.set_title(f"{name} next-day maximum temperature, 2025   (5-seed gap {r['gap']:+.3f} °C, "
                     f"{r['gap_pct']:+.1f}%, p = {r['ttest']['p']:.3f})", loc="left", fontsize=11)
        ax.legend(loc="lower center", ncol=3, frameon=False, fontsize=9)
    for a in fig.axes:
        a.grid(color=GRID, linewidth=0.8)
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
    out = utils.RESULTS_DIR / "cross_dataset_validation.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    return out


def main():
    model_path = utils.MODELS_DIR / "cnn_patiala.pt"
    if not model_path.exists():
        raise SystemExit("models/cnn_patiala.pt not found. Run 03_train_and_stats.py first.")
    saved_model, patiala_scaler, ckpt = utils.load_model(model_path)

    # ------------------------------------------------------------------
    # 1. The Patiala model of every seed. Seed 42 is the saved model from script 03;
    #    the others are retrained (training is deterministic, so this reproduces 03).
    # ------------------------------------------------------------------
    patiala_df = utils.load_city("patiala")
    home_data = utils.prepare_data(patiala_df)
    patiala_models, home_runs = {}, []
    print("Preparing the Patiala models (5 seeds) ...")
    for seed in utils.SEEDS:
        if seed == 42:
            patiala_models[seed] = saved_model
            retrained, _, _ = utils.run_experiment(home_data, "cnn", seed=42)
            sample = home_data["X_test"][:50]
            same = np.allclose(utils.predict(saved_model, sample, 0), utils.predict(retrained, sample, 0), atol=1e-5)
            print(f"   reproducibility check - retrained seed 42 equals the saved model: {same}")
        else:
            patiala_models[seed], _, _ = utils.run_experiment(home_data, "cnn", seed=seed)
        home_runs.append(utils.evaluate(home_data["y_test_true"], utils.predict(
            patiala_models[seed], home_data["X_test"], home_data["today_temp_test"])))
    home = summarise(home_runs)
    patiala_change_std = float(np.std(np.diff(patiala_df[utils.TARGET])))

    # ------------------------------------------------------------------
    # 2. Every target city
    # ------------------------------------------------------------------
    results = {}
    for key in TARGETS:
        print(f"Training and evaluating {TARGETS[key]} (5 seeds) ...")
        results[key] = evaluate_target(key, patiala_models, patiala_scaler, ckpt)

    # ------------------------------------------------------------------
    # 3. Summary table
    # ------------------------------------------------------------------
    print("\n" + "=" * 86)
    print("CROSS-DATASET VALIDATION - test year 2025 (source: Patiala), mean ± std over 5 seeds")
    print("=" * 86)
    print(f"{'Scenario':<44}{'RMSE (°C)':>16}{'MAE (°C)':>12}{'R²':>10}")
    print("-" * 86)
    print(f"{'Patiala model on Patiala (home reference)':<44}{home['RMSE']:>9.3f} ± {home['RMSE_std']:.3f}"
          f"{home['MAE']:>12.3f}{home['R2']:>10.3f}")
    for key, r in results.items():
        name = TARGETS[key]
        print("-" * 86)
        for label, text in [("Zero-shot", f"Zero-shot: Patiala model on {name}"),
                            ("In-domain", f"In-domain: {name} model on {name}"),
                            ("Persistence", f"Persistence on {name}")]:
            m = r["metrics"][label]
            print(f"{text:<44}{m['RMSE']:>9.3f} ± {m['RMSE_std']:.3f}{m['MAE']:>12.3f}{m['R2']:>10.3f}")
        print(f"  -> domain-shift gap {r['gap']:+.3f} °C ({r['gap_pct']:+.1f}%),  paired t-test over seeds: "
              f"t = {r['ttest']['t']:+.2f}, p = {r['ttest']['p']:.4f}")
    print("-" * 86)

    print("\nInput shift: 2025 average of each city, in units of Patiala standard deviations")
    print(f"   {'feature':<16}" + "".join(f"{TARGETS[k]:>10}" for k in results))
    for f in ckpt["features"]:
        print(f"   {f:<16}" + "".join(f"{results[k]['input_shift'][f]:>+10.2f}" for k in results))

    for key, r in results.items():
        explain(TARGETS[key], r, patiala_change_std, ckpt["features"])

    near, far = results["delhi"], results["mumbai"]
    print("\nNEAR vs FAR TRANSFER")
    print(f"* Delhi (similar inland climate, input shift at most {max(abs(v) for v in near['input_shift'].values()):.1f} "
          f"std): gap {near['gap_pct']:+.1f}%.")
    print(f"* Mumbai (coastal, sea level, input shift up to {max(abs(v) for v in far['input_shift'].values()):.1f} "
          f"std): gap {far['gap_pct']:+.1f}%.")
    print("  The closer a city's climate is to the training city, the better the model transfers.")

    # ------------------------------------------------------------------
    # 4. Figure and JSON for the dashboard (06) and the paper (07)
    # ------------------------------------------------------------------
    out = make_figure(results)
    print(f"\nSaved {out.relative_to(utils.PROJECT_DIR)}")
    for key in TARGETS:
        print(f"Saved {(utils.MODELS_DIR / f'cnn_{key}.pt').relative_to(utils.PROJECT_DIR)} (seed 42)")
    json_path = utils.RESULTS_DIR / "cross_dataset_results.json"
    utils.save_json({"source": "patiala", "home": home, "patiala_change_std": patiala_change_std,
                     "targets": results}, json_path)
    print(f"Saved {json_path.relative_to(utils.PROJECT_DIR)} (numbers for the dashboard)")


if __name__ == "__main__":
    main()
