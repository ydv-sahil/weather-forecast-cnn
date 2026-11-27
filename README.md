# Weather Forecasting with a 1D Convolutional Neural Network (1D-CNN)

Predict **tomorrow's maximum temperature** from the **past 7 days** of 5 weather measurements
(temperature, humidity, wind speed, surface pressure, precipitation), using a small PyTorch 1D-CNN.
The project then tests the model three ways:

1. **Statistical analysis**: 5 random seeds, Mean ± Std, paired t-tests against baselines
2. **Ablation study**: remove one part at a time and measure the effect
3. **Cross-dataset validation**: train on Patiala, then test without retraining on **New Delhi** (similar inland climate)
   and **Mumbai** (coastal, sea level)

It also includes an **interactive dashboard** (`dashboard.html`) with a **Live Forecast** tab. That tab shows today's weather
for any Indian city and runs the trained CNN in the browser to forecast today's and tomorrow's maximum temperature.

The data is real: 5 years (2021–2025) of daily weather from the free
[Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api). No API key is needed.

For the full explanation and viva preparation, read **[PROJECT_EXPLANATION.md](PROJECT_EXPLANATION.md)**.

---

## 1. Install

You need Python 3.10 or newer. Open a terminal in this folder and run:

```powershell
pip install -r requirements.txt
```

This installs PyTorch, pandas, numpy, scikit-learn, scipy, matplotlib and requests.

## 2. Run the scripts in order

```powershell
python 01_fetch_data.py
```
Downloads the weather for Patiala, Mumbai and New Delhi into `data/` (needs internet once; after that everything runs offline).

```powershell
python 02_model_and_utils.py
```
Optional self-test. Prints the tensor shape after every layer of the CNN. The other scripts import this file.

```powershell
python 03_train_and_stats.py
```
Trains the 1D-CNN and the MLP baseline with 5 seeds, compares them with Ridge and Persistence, and runs the paired t-tests (about 30 s).

```powershell
python 04_ablation_study.py
```
Trains 4 model variants × 5 seeds and prints the Δ RMSE table (about 30 s).

```powershell
python 05_cross_dataset_validation.py
```
Uses the Patiala models on New Delhi and Mumbai without retraining (zero-shot), compares them with models trained on each city,
and runs a paired t-test over the 5 seeds (about 1 min). **Run 03 before 05**: 05 loads the model that 03 saves.

```powershell
python 06_build_dashboard.py
```
Builds **`dashboard.html`**, the interactive dashboard for the presentation (a few seconds).

```powershell
python 07_paper_assets.py
```
Creates the IEEE paper's vector figures and extra statistics in `paper/`.

All seven scripts together take about 2 minutes on an ordinary laptop CPU. No GPU is needed.
Every run uses fixed seeds, so you get the same numbers every time.

## 3. Open the dashboard

**Double-click `dashboard.html`**, or right-click it and choose Open with → Chrome / Edge. It is one self-contained file
with all results and trained models inside, and it needs no Python. All evaluation tabs work offline. Only the
**Live Forecast** tab needs internet, to download today's weather from Open-Meteo.

| Tab | What it shows |
|---|---|
| **Live Forecast** | Current weather (temperature, feels-like, humidity, wind, pressure, sunrise/sunset) for Patiala, New Delhi, Mumbai or any searched Indian city. The **1D-CNN forecast** for today's and tomorrow's maximum temperature, compared with Open-Meteo's official forecast. A 24-hour chart, a 7-day outlook, and the exact 7 × 5 input the CNN sees. For Delhi and Mumbai you can switch between the city's own model and the Patiala model (zero-shot). |
| Overview | Headline numbers, key findings, the pipeline |
| 1 · Statistical Analysis | Forecast vs actual (hover any day, zoom by season), results table, every seed's RMSE, the t-tests |
| 2 · Ablation Study | Variants table, Δ RMSE against seed noise |
| 3 · Cross-Dataset | Near (Delhi) vs far (Mumbai) transfer, per-seed RMSE, input-shift chart, forecasts, parity plots |
| Model & Data | The CNN layer by layer, training settings, browser-model check, 5-year explorer for all 3 cities |
| Report Figures | The PNG charts from `results/` |

The trained networks run in the browser through a JavaScript copy of the same forward pass. Each time the page loads,
it checks itself against PyTorch's output on a stored input (agreement within 10⁻⁶ °C). The page follows the
computer's light/dark theme.

## 4. The IEEE paper

`paper/main.tex` is a complete IEEE conference paper (official `IEEEtran` two-column format) covering the data, the model,
the three evaluations and the results, with 6 figures, 6 tables and 29 references.
To get the PDF, upload **`IEEE_paper_overleaf.zip`** to [Overleaf](https://www.overleaf.com) (New Project → Upload Project).
Overleaf compiles it automatically. See [paper/README.md](paper/README.md) for details, and fill in the author
placeholders (`[Author Name]` and so on) at the top of `main.tex` before submitting.

---

## 5. Project structure

```
01_fetch_data.py                 download + clean the data (3 cities)
02_model_and_utils.py            sliding windows, 1D-CNN, baselines, training loop, metrics
03_train_and_stats.py            evaluation 1: 5 seeds, mean ± std, paired t-tests
04_ablation_study.py             evaluation 2: ablation study
05_cross_dataset_validation.py   evaluation 3: Patiala -> New Delhi and Mumbai transfer (5 seeds)
06_build_dashboard.py            builds dashboard.html (results + trained models)
07_paper_assets.py               vector figures + extra statistics for the IEEE paper
dashboard_template.html          layout, charts and live-forecast code of the dashboard
dashboard.html                   THE DASHBOARD - open this in a browser
IEEE_paper_overleaf.zip          the paper, ready to upload to Overleaf
requirements.txt
README.md
PROJECT_EXPLANATION.md           plain-English study guide for the viva

data/      patiala.csv, mumbai.csv, delhi.csv                               (01)
models/    cnn_patiala.pt (03), cnn_mumbai.pt, cnn_delhi.pt (05)            seed-42 models
results/   statistical_comparison.png, seed_results.csv, stats_results.json (03)
           ablation_study.png, ablation_results.csv, ablation_results.json  (04)
           cross_dataset_validation.png, cross_dataset_results.json         (05)
paper/     main.tex (the paper), README.md, figures/*.pdf, paper_numbers.json (07)
```

---

## 6. Results (test year 2025)

**Patiala, 5 seeds**

| Model | RMSE (°C) | MAE (°C) | R² |
|---|---|---|---|
| 1D-CNN | 1.736 ± 0.013 | **1.205 ± 0.011** | 0.931 |
| MLP baseline | 1.724 ± 0.013 | 1.214 ± 0.020 | 0.932 |
| Ridge regression | **1.698** | 1.221 | **0.934** |
| Persistence (tomorrow = today) | 1.765 | 1.229 | 0.929 |

* The paired t-test across seeds shows **no significant difference** between the 1D-CNN and the MLP (RMSE p = 0.33, MAE p = 0.58).
* On the 365 daily errors, the 1D-CNN is **significantly better than Persistence** (p = 0.027), and not significantly different from the MLP or Ridge.
* **Ablation:** removing the second conv layer, humidity + pressure, or 4 days of the window changes RMSE by at most 0.011 °C. No change is significant (all p > 0.26).

**Cross-dataset (Patiala model used without retraining, 5 seeds)**

| Target city | Zero-shot RMSE | In-domain RMSE | Persistence | Gap | p |
|---|---|---|---|---|---|
| New Delhi (near: inland) | 1.763 ± 0.026 | 1.789 ± 0.003 | 1.796 | −1.4% | 0.102 (not significant) |
| Mumbai (far: coastal) | 1.294 ± 0.075 | 1.200 ± 0.010 | 1.220 | +7.8% | 0.037 (significant) |

The Patiala model transfers fully to Delhi, which has a similar climate. In Mumbai, local training is needed. Mumbai's
biggest input difference is surface pressure (+4.6 Patiala standard deviations), caused by altitude (sea level vs 257 m).

[PROJECT_EXPLANATION.md](PROJECT_EXPLANATION.md) explains what these results mean and how to defend them.
