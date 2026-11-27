# Project Explanation and Viva Study Guide
### Weather Forecasting using a 1D Convolutional Neural Network

Read this once from top to bottom before the presentation. Every number here comes from the real run of the scripts.
If you re-run them you will get exactly the same numbers, because every random seed is fixed.

---

## 1. The project in 30 seconds

> "I built a small 1D Convolutional Neural Network in PyTorch that predicts tomorrow's maximum temperature in Patiala
> from the last 7 days of five weather variables. The data is 5 years of real daily weather from the Open-Meteo API.
> I did not just report one accuracy number. I evaluated the model three ways: (1) a **statistical analysis** over 5
> random seeds with a paired t-test against baselines, (2) an **ablation study** that removes parts of the model, and
> (3) **cross-dataset validation**, where the Patiala model is used without retraining on New Delhi (similar climate)
> and on Mumbai (very different coastal climate).
> The CNN forecasts with an error of about 1.2 °C (MAE) and is significantly better than the naive 'tomorrow = today'
> forecast. However, it is *not* significantly better than simpler models such as an MLP or linear regression.
> The rigorous evaluation is exactly what revealed this."

That last sentence is the most important idea in the project (see Section 9).

---

## 2. The data

| | |
|---|---|
| Source | Open-Meteo Historical Weather API: free, no key, based on reanalysis data (mainly ECMWF ERA5) |
| Period | 1 Jan 2021 – 31 Dec 2025 = 1826 days per city |
| Dataset A | **Patiala, Punjab** (30.34° N, 76.39° E, 257 m above sea level): inland; daily max from 12 °C (winter) to 46 °C (summer) |
| Dataset B | **Mumbai, Maharashtra** (19.08° N, 72.88° E, 6 m above sea level): coastal; daily max only 23–41 °C, mostly 27–37 °C |
| Dataset C | **New Delhi, Delhi** (28.61° N, 77.21° E, 214 m above sea level): inland, same Indo-Gangetic plain as Patiala; daily max 14–46 °C |

**The 5 input features (one value per day)**

| Column | Meaning | Unit |
|---|---|---|
| `temperature_max` | highest air temperature of the day (also the **target**) | °C |
| `humidity` | average relative humidity | % |
| `wind_speed` | strongest wind of the day | km/h |
| `pressure` | average surface air pressure | hPa |
| `precipitation` | total rain in the day | mm |

**Missing values.** The script re-indexes to a complete calendar and fills any gap with **linear interpolation**
(a missing day gets the value halfway between its neighbours). Weather changes smoothly, so this is reasonable.
In practice the API returned 0 missing values for all three cities.

---

## 3. Pre-processing: four steps you must be able to explain

### 3.1 Sliding window
A neural network needs fixed-size inputs. We cut the time series into overlapping windows:

```
days 1-7   -> predict day 8
days 2-8   -> predict day 9
days 3-9   -> predict day 10   ...
```
Each input is a small table of **7 days × 5 features**. Patiala gives 1454 training windows and 365 test windows.

### 3.2 Chronological train/test split (no random shuffling!)
* **Train:** days whose target falls in 2021–2024 (4 years)
* **Test:** every day of 2025 (365 days), never seen during training

Why not a random split? Weather on neighbouring days is almost the same. If 14 March were in the test set and
13 and 15 March were in training, the model could "cheat" by interpolating. A real forecast always predicts the
**future from the past**, so the split must respect time.

### 3.3 Standardisation (z-score)
Pressure is ~1000 while rain is ~0–50, so we rescale every feature to mean 0 and standard deviation 1:

  **z = (x − mean) / std**

The mean and std come **only from the training years**. Using test data to compute them would leak information
about the future (this is called *data leakage*).

### 3.4 Residual target: predict the CHANGE, not the temperature
Instead of predicting "tomorrow will be 31.2 °C", every model predicts "tomorrow will be **+0.8 °C** compared with today":

  **forecast = today's temperature + predicted change**

Reasons:
* Tomorrow is usually close to today, so the model only needs to learn the small correction. This is easier and more stable.
* Every model now starts from the Persistence forecast and has to *improve on it*.
* When I first trained the CNN to predict the temperature directly, it overfitted and was worse than Persistence
  (RMSE 2.02 °C vs 1.77 °C). With the residual target and early stopping it became stable.
  It is worth mentioning this as part of the development process.

---

## 4. How the 1D-CNN works

### 4.1 The idea of a 1D convolution
A **filter** (kernel) is a small set of learned weights that is 3 days long. It slides along the 7 days, one step at a time.
At each position it multiplies its weights with the values under it and adds them up.

Tiny example with one feature (temperature) and a filter that has learned the weights `[-1, 0, +1]`:

```
temperatures:  30  31  33  36  35  34  34
filter:       [-1   0  +1]              -> -30 + 0 + 33 =  3   (warming)
                  [-1   0  +1]          -> -31 + 0 + 36 =  5   (strong warming)
                      [-1   0  +1]      -> -33 + 0 + 35 =  2
                          [-1   0  +1]  -> -36 + 0 + 34 = -2   (cooling)
```
This filter has become a **"trend detector"**. The network learns 32 such filters by itself, and each one looks at
**all 5 features together**. For example, a filter could learn "pressure falling + humidity rising" (rain is
coming, so it will be cooler tomorrow).

Why "1D"? The filter moves in only **one direction: time**. (Image CNNs use 2D filters that move across height and width.)

Why a CNN for time series? The same pattern (e.g. a 3-day warming trend) means the same thing whether it happened
at the start or at the end of the week. A convolution re-uses the same filter at every position
(**weight sharing**), so it needs far fewer weights than a fully-connected network to detect such patterns.

### 4.2 The architecture, layer by layer (B = batch size)

| Layer | What it does | Output shape | Weights |
|---|---|---|---|
| Input | 7 days × 5 features | (B, 7, 5) | |
| Permute | PyTorch's Conv1d wants channels (features) first | (B, 5, 7) | |
| **Conv1d** 5→32, kernel 3, padding 1 | 32 filters, each 3 days × 5 features | (B, 32, 7) | 5·32·3 + 32 = 512 |
| ReLU | max(0, x): adds non-linearity | (B, 32, 7) | |
| **Conv1d** 32→64, kernel 3, padding 1 | combines simple patterns into complex ones | (B, 64, 7) | 32·64·3 + 64 = 6,208 |
| ReLU | | (B, 64, 7) | |
| **MaxPool1d(2)** | keeps the strongest value of each pair of days | (B, 64, 3) | |
| Flatten | 64 × 3 → one vector | (B, 192) | |
| **Linear** 192→32 + ReLU | combines all detected patterns | (B, 32) | 6,176 |
| **Linear** 32→1 | final number = predicted temperature change | (B, 1) | 33 |
| | | **Total** | **12,929** |

Run `python 02_model_and_utils.py` to see these shapes printed live.

* **padding = 1** adds a zero on each side, so a 3-wide filter on 7 days still gives 7 outputs.
* **ReLU** is needed because without it, stacking layers would still only give a linear function.
* **MaxPool** reduces size and keeps the strongest response ("was there a warming trend *somewhere* in this part of the week?").

### 4.3 Training
* **Loss:** Mean Squared Error between predicted and true change
* **Optimiser:** Adam, learning rate 0.001, mini-batches of 32
* **Backpropagation:** computes how much each weight contributed to the error; Adam nudges every weight to reduce it
* **Early stopping:** the most recent 15% of the training windows are held back as a *validation set*. After each
  epoch we check the loss on them. If it has not improved for 10 epochs, we stop and restore the best weights.
  This prevents **overfitting** (memorising training days instead of learning general patterns).
  The 2025 test set is never used during training.

---

## 5. Baselines: why the CNN needs opponents

A forecast error of "1.2 °C" means nothing on its own. Is that good? You only know by comparing.

| Baseline | What it is | Question it answers |
|---|---|---|
| **Persistence** | tomorrow = today | Is the model better than doing nothing? (the minimum bar) |
| **Ridge regression** | a linear formula over all 35 inputs (7 days × 5 features) | Is a straight-line model already enough? |
| **MLP** | 2-layer neural network: flatten 35 → 64 → 1 (2,369 weights) | Does the *convolution* specifically help, compared with a plain neural network? |

All baselines use the same data, split and residual target. The MLP also uses the same training loop and seeds, so the
**only** difference between the CNN and the MLP is the convolution.

---

## 6. Metrics

Let *yᵢ* = actual, *ŷᵢ* = predicted, *n* = 365 test days.

* **MAE** (Mean Absolute Error) = (1/n) Σ |yᵢ − ŷᵢ|
  → "On an average day, the forecast is off by this many °C." Easy to interpret.
* **RMSE** (Root Mean Squared Error) = √[ (1/n) Σ (yᵢ − ŷᵢ)² ]
  → Same unit (°C), but squaring makes **big misses count much more**. RMSE ≥ MAE always.
* **R²** (coefficient of determination) = 1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)²
  → Fraction of the temperature's variation that the model explains. 1 = perfect, 0 = no better than always predicting the average.

---

## 7. The three evaluation methods: what each one PROVES

### 7.1 Statistical analysis (script 03): "Is the result real or just luck?"

**Why 5 seeds:** a neural network starts with random weights and sees the data in a random order. Two training runs
give two slightly different models. One run could be lucky. With seeds 42, 101, 202, 303 and 404 we see the spread.

**Results on Patiala, 2025:**

| Model | RMSE (°C) | MAE (°C) | R² |
|---|---|---|---|
| 1D-CNN | 1.736 ± 0.013 | **1.205 ± 0.011** | 0.931 |
| MLP | 1.724 ± 0.013 | 1.214 ± 0.020 | 0.932 |
| Ridge | **1.698** | 1.221 | **0.934** |
| Persistence | 1.765 | 1.229 | 0.929 |

**Paired t-test** (`scipy.stats.ttest_rel`). Each seed gives one CNN score and one MLP score, a *pair*.
The test looks at the 5 differences (CNN − MLP) and asks: is their average far from 0 compared with how much they vary?

* t = (mean of differences) / (std of differences / √n), with n − 1 = 4 degrees of freedom
* **p-value** = the probability of seeing a difference at least this large *if the models were truly equal*
* If p < 0.05, we call it **statistically significant**

| Test | t | p | Conclusion |
|---|---|---|---|
| CNN vs MLP, RMSE over 5 seeds | +1.108 | 0.330 | not significant |
| CNN vs MLP, MAE over 5 seeds | −0.608 | 0.576 | not significant |
| CNN vs MLP, 365 daily errors | −0.428 | 0.669 | not significant |
| CNN vs Ridge, 365 daily errors | −0.764 | 0.446 | not significant |
| **CNN vs Persistence, 365 daily errors** | **−2.227** | **0.027** | **significant: CNN is better** |

(Negative t = the CNN's error is lower.)

**What this proves:**
1. The CNN genuinely learned something: it beats "tomorrow = today" with statistical significance.
2. The CNN is **not** significantly better than the MLP or Ridge. Their differences (a few hundredths of a degree) are as
   small as the seed-to-seed noise (±0.013 °C).
3. Interesting detail: the CNN has the **best MAE** but not the best RMSE. It is slightly better on ordinary days,
   but a little worse on the rare days with a big sudden temperature jump, which RMSE punishes more.

### 7.2 Ablation study (script 04): "Which parts of the model matter?"

Remove one component, retrain with the same 5 seeds, and measure the change on the same 2025 test days.

| Variant | RMSE (°C) | Δ RMSE vs Full | p vs Full |
|---|---|---|---|
| Full 1D-CNN (5 features, 2 conv, 7 days) | 1.736 ± 0.013 | – | – |
| Abl. 1: only 1 conv layer | 1.728 ± 0.008 | −0.007 | 0.386 |
| Abl. 2: no Humidity & Pressure | 1.735 ± 0.003 | −0.001 | 0.867 |
| Abl. 3: 3-day window instead of 7 | 1.725 ± 0.014 | −0.011 | 0.262 |

*Δ RMSE > 0 would mean the removed part was helping.*

**What this proves:** none of the three components has a measurable effect. Every Δ is smaller than the seed noise
(the grey band in `results/ablation_study.png`), and no p-value is near 0.05. In plain words:
* The task does not need a deep model. A single conv layer is enough.
* Humidity and pressure add no extra information **for next-day maximum temperature** beyond what temperature, wind and rain already give.
* Most useful information is in the last 3 days. Days 4–7 add nothing measurable.

This is consistent with 7.1: the signal in this problem is simple and mostly "close to yesterday plus a small
correction", so extra capacity has nothing extra to learn.

### 7.3 Cross-dataset validation (script 05): "Does it generalise to a new climate?"

The Patiala model is used on two new cities **without retraining (zero-shot)**, even using Patiala's scaling statistics:
* **New Delhi**: about 250 km away on the same Indo-Gangetic plain, with a similar climate (**near transfer**)
* **Mumbai**: on the coast at sea level, with a very different climate (**far transfer**)

Each is compared with the same CNN trained on that city's own 2021–2024 data. Everything is tested on 2025 and
repeated with the 5 seeds: the Patiala model of seed *s* is compared with the city model of seed *s* using a paired t-test.

| Scenario (mean ± std over 5 seeds) | RMSE (°C) | MAE (°C) | R² |
|---|---|---|---|
| Patiala model on Patiala (home reference) | 1.736 ± 0.013 | 1.205 | 0.931 |
| **Zero-shot:** Patiala model on New Delhi | 1.763 ± 0.026 | 1.288 | 0.923 |
| **In-domain:** Delhi model on New Delhi | 1.789 ± 0.003 | 1.297 | 0.920 |
| Persistence on New Delhi | 1.796 | 1.302 | 0.920 |
| **Zero-shot:** Patiala model on Mumbai | 1.294 ± 0.075 | 0.964 | 0.790 |
| **In-domain:** Mumbai model on Mumbai | 1.200 ± 0.010 | 0.904 | 0.820 |
| Persistence on Mumbai | 1.220 | 0.898 | 0.814 |

| Target | Domain-shift gap (zero-shot − in-domain) | Paired t-test | Meaning |
|---|---|---|---|
| New Delhi | −0.026 °C (−1.4%) | t = −2.11, p = 0.102 | no significant gap: **the Patiala model transfers** |
| Mumbai | +0.094 °C (+7.8%) | t = +3.08, p = 0.037 | significant gap: **local training is needed** |

**Plain-English explanation:**
* **Delhi** looks like Patiala to the model. Every input stays within 0.8 Patiala standard deviations of normal, so the
  Patiala model works as well as a model trained on Delhi itself, and it also beats Persistence there.
* **Mumbai** does not. Its biggest difference is **surface pressure**, at **+4.6 Patiala standard deviations**. This is not
  weather but **altitude**: Mumbai is at sea level (6 m), Patiala at 257 m, and air pressure falls by roughly 1 hPa every 8 m.
  The Patiala model sees pressure values it never saw in training ("out-of-distribution" inputs).
* Out-of-distribution inputs also make the zero-shot model **unstable across seeds**: ±0.075 °C on Mumbai vs ±0.013 °C at home.
  Each seed's network extrapolates differently into the unseen pressure range.
* The zero-shot model is **worse than Persistence** in Mumbai (1.294 vs 1.220), so the corrections learned in Patiala
  hurt there. The residual design keeps the damage small, because every forecast is still anchored to Mumbai's real current temperature.
* **Lesson: the closer the climate, the better the transfer.** Near transfer is free; far transfer needs local data.

**Why 5 seeds mattered here:** with only seed 42, Mumbai's gap looked like +3.4%, and Delhi's like −2.9%. Averaged over
5 seeds, it is +7.8% (significant) and −1.4% (not significant). A single run would have given wrong numbers in both cities.

**Why is Mumbai's RMSE lower but its R² also lower?**
Mumbai's temperature barely changes from day to day (std of daily change 1.22 °C vs 1.73 °C in Patiala), because the
sea stabilises it. Small changes mean small errors, so RMSE is lower. But R² compares the error with the total
variation over the year, and Mumbai has little variation (26–39 °C vs Patiala's 15–43 °C in 2025), so the same size of
error is a bigger fraction of it. **Lesson:** never compare R² across datasets with different variability.

---

## 8. Honest conclusion

1. The 1D-CNN forecasts next-day maximum temperature with an average error of **1.2 °C** (MAE) and explains **93%** of the variation.
2. It is **significantly better than Persistence**, so it learned real patterns.
3. It is **not significantly better than an MLP or Ridge regression**, and the ablation shows that extra depth,
   features and history do not help. For one-day-ahead temperature with these 5 inputs, the relationship is
   close to linear, so a simple model is enough.
4. It **transfers to a city with a similar climate** (New Delhi: no significant gap, p = 0.10) but **not to a very different
   one** (Mumbai: +7.8% error, p = 0.037, and no better than Persistence without local training).

**Why this is a strong result, not a weak one:** a single accuracy number would have made the CNN look impressive
(R² = 0.93!). The multi-seed t-test, baselines and ablation are what showed that the complexity is not justified
**for this specific task**. Detecting this is the whole purpose of rigorous evaluation, and it is what
real research does (the principle of *Occam's razor*: prefer the simplest model that works equally well).

**Limitations**
* Only 4 years of training data (≈1450 samples), which is small for deep learning.
* Only next-day forecasting. CNNs tend to be more useful for multi-day forecasts or with more variables.
* With n = 5 seeds, the t-test has limited power to detect very small differences.
* The daily t-tests assume the 365 daily error differences are independent. Script 07 checked this: their lag-1
  autocorrelation is about 0, so the correction is negligible (CNN vs Persistence: p = 0.027 before and after).
* Surface pressure mixes weather with altitude. This hurts transfer between cities.

**Future work (ideas, not tested here)**
* Use **mean-sea-level pressure** instead of surface pressure to remove the altitude effect.
* Add **day-of-year (season)** features so the model knows the time of year.
* Forecast **several days ahead** (e.g. 3–7 days), where patterns over the week matter more.
* **Fine-tune** the Patiala model on a small amount of Mumbai data (transfer learning).
* Train on many cities together for better generalisation.

---

## 9. Likely professor questions and answers

**Q1. Why a CNN for a time series and not an LSTM?**
A 1D-CNN is simpler, trains faster and has fewer weights. With a short 7-day window, a 3-day kernel and two layers already
see the whole window (receptive field = 5 days after two layers, then pooling and the dense layer combine everything).
LSTMs are better for very long sequences. Our ablation even showed that a 3-day window is enough.

**Q2. Your CNN is not better than Ridge regression. Why use it?**
The goal was to evaluate a 1D-CNN rigorously, not to prove it is the best. The evaluation showed that for next-day
temperature with these inputs the relationship is nearly linear, so Ridge does just as well. That is a valid scientific
finding. Without the baselines and t-tests I would have wrongly claimed the CNN was superior. The CNN would be more useful
for harder tasks (longer horizons, more variables, more data).

**Q3. What does p = 0.33 mean exactly?**
If the CNN and MLP were truly equally good, there would be a 33% chance of seeing a difference at least as large as ours
just from random seeds. That is far above 5%, so we cannot claim a difference. It does **not** prove they are
identical, only that we found no evidence of a difference.

**Q4. Why a *paired* t-test and not an ordinary (independent) t-test?**
For each seed, both models are trained with the same seed and the same data, so their results are linked. The paired test
compares them seed by seed, which removes the shared variation and makes the test more sensitive.

**Q5. Why did you split by time instead of randomly?**
Neighbouring days are very similar. A random split would put near-identical days in both training and test sets
(data leakage) and give an unrealistically good score. A forecast must predict the future from the past.

**Q6. Why fit the scaler on training data only?**
Using test-set statistics would give the model hidden information about 2025. That is data leakage.

**Q7. What is overfitting and how did you prevent it?**
Overfitting = the model memorises the training days, including their noise, and does worse on new days. I used early
stopping on a validation set (the last 15% of the training period) and kept the model small (12,929 weights).

**Q8. Why predict the change in temperature instead of the temperature itself?**
Tomorrow's temperature is very close to today's, so predicting the difference is an easier problem and gives
more stable training. When I predicted the temperature directly, the CNN overfitted and was worse than Persistence.

**Q9. Why is RMSE larger than MAE?**
RMSE squares the errors before averaging, so a few big misses increase it a lot. RMSE ≥ MAE always. A big gap means
some days have large errors (sudden weather changes such as a western disturbance or a monsoon onset).

**Q10. Why did removing humidity and pressure not hurt?**
For next-day *maximum temperature*, most of the information is in recent temperature itself. Humidity and pressure
contain some information, but what they add is either small or already captured by wind and rain. They might matter more
for predicting rain.

**Q11. What is "zero-shot" transfer?**
Using a trained model on a new dataset with no retraining at all. It tests whether the model learned general weather
behaviour or only Patiala-specific patterns.

**Q12. Why is there a domain-shift gap in Mumbai but not in Delhi?**
Mumbai's inputs come from a different distribution. Pressure especially is very different because of altitude (+4.6 std),
and the coastal climate changes more slowly. The model's learned corrections are tuned to Patiala's behaviour. Delhi's
inputs stay within 0.8 std of Patiala's, so for the model Delhi is effectively "home".

**Q12b. Why did you add a second test city?**
With only one test city you cannot tell whether a gap comes from the model or from that one city. Delhi (similar climate)
and Mumbai (different climate) form a controlled comparison: the gap appears only when the climate differs.

**Q12c. How does the Live Forecast work? Is it really your model?**
Yes. `06_build_dashboard.py` exports the trained PyTorch weights, and the page runs the same forward pass
(Conv1d → ReLU → Conv1d → ReLU → MaxPool → Flatten → Linear → ReLU → Linear) in JavaScript on the last 7 days
downloaded live from Open-Meteo. On every load it checks itself against a PyTorch output stored at build time
(agreement within 10⁻⁶ °C), and I also verified the live predictions in Python. "Today" uses 7 complete past days.
"Tomorrow" uses today's values, which are partly forecast by Open-Meteo, so the page labels it that way.

**Q13. What does padding = 1 do?**
It adds one zero at each end of the sequence, so the 3-wide kernel can be centred on the first and last days and the
output stays 7 long.

**Q14. What does MaxPool do and why use it?**
It takes the maximum of each pair of time steps (7 → 3). This keeps the strongest pattern response, reduces the number
of weights in the next layer, and makes the model less sensitive to exactly *which* day a pattern happened.

**Q15. Why 5 seeds and not 1 or 100?**
One seed cannot show variability. 5 is a common, affordable choice that gives a mean, a standard deviation and a t-test
with 4 degrees of freedom. More seeds would give more statistical power.

**Q16. How many parameters does your model have? Is that a lot?**
12,929. That is very small (image models have millions). It fits the small dataset (~1,450 training samples).

**Q17. Where does the data come from? Is it real?**
Open-Meteo's historical API, which serves reanalysis data (mainly ECMWF ERA5). Reanalysis combines millions of real
observations (stations, satellites, balloons) with a physics model to create a consistent, gap-free record. It is the
standard dataset in weather machine-learning research.

**Q18. Is the result reproducible?**
Yes. Every source of randomness (Python, NumPy, PyTorch, data shuffling) is seeded, so re-running the scripts gives
identical numbers.

---

## 10. Presenting with the dashboard (`dashboard.html`)

Open `dashboard.html` before the viva starts (with internet, for the live tab). A 6-minute demo that follows the story of the project:

0. **Live Forecast** (opens first): show today's weather in Patiala and the 1D-CNN's forecast for today and tomorrow next
   to Open-Meteo's official forecast. Switch to **New Delhi**, then click **Patiala model (zero-shot)**: "The same network,
   trained only on Patiala, still gives a sensible forecast here." Scroll to **What the 1D-CNN sees** to show the exact 7 × 5 input.
   If there is no internet, the page says so, and you continue with the other tabs, which all work offline.
1. **Overview**: read the five headline tiles. Say: "Error of 1.2 °C, significantly better than Persistence, but
   not better than simpler models. That last part is what the rigorous evaluation revealed."
2. **1 · Statistical Analysis**: click **Apr–Jun**, hover over a heat-wave day to show actual vs predicted, and switch
   on **MLP** to show the two models almost overlap. Then point at the seed dot plot: "Each dot is one training run;
   the CNN and MLP clouds overlap, which is why p = 0.33."
3. **2 · Ablation Study**: point at the grey band: "All three Δ bars sit inside normal seed noise, so no component matters."
4. **3 · Cross-Dataset**: start with the **Near vs far transfer** table: "Delhi transfers, Mumbai does not." In the input-shift
   chart, point at Mumbai's **Pressure** dot (+4.6 std): "This is altitude, not weather." Switch the details to Mumbai to
   show the wide spread of zero-shot seeds.
5. **Model & Data**: walk through the layer table (shapes 7×5 → 32×7 → 64×7 → 64×3 → 192 → 32 → 1). If asked about the
   data, pick **Surface pressure** in the explorer to show the constant gap between the cities.

If the professor asks "where do these numbers come from?", answer: "`06_build_dashboard.py` reads the result files
written by scripts 03–05, so the dashboard cannot show anything the scripts did not compute."

---

## 11. The IEEE paper (`paper/main.tex`)

The paper presents the same project in formal IEEE style. Upload `IEEE_paper_overleaf.zip` to Overleaf to get the PDF.
It contains three extra analyses you should know:

* **Skill score** SS = 1 − MSE_model / MSE_persistence. The CNN improves on persistence by **3.3%**, the MLP by 4.6% and
  Ridge by **7.5%**. Even the best model removes only 7.5% of the persistence error, because next-day temperature is
  mostly "the same as today" (lag-1 autocorrelation 0.97).
* **Seasonal MAE**: the CNN is best in winter and in the pre-monsoon season (5.5% better than persistence in Mar–May),
  Ridge is best in the monsoon, and persistence is best in the calm post-monsoon. These are seed-42 results only, so they are descriptive.
* **Autocorrelation check** of the daily t-tests: the daily error differences have lag-1 autocorrelation |r₁| ≤ 0.046,
  so treating the 365 days as independent is valid (CNN vs Persistence: n_eff = 362, p = 0.027 either way).

**A limitation the paper states openly (be ready for it):** the residual target and early stopping were adopted after an
earlier version, which predicted the temperature directly, did badly on the 2025 test year (RMSE 2.02 °C). No other tuning
was done, but strictly speaking the test year influenced one design choice. If asked, say: *"I disclosed it in the paper.
The clean fix is to keep one more year completely untouched for the final test."* Admitting this openly is a sign of
good scientific practice.

---

## 12. One-page cheat sheet

* **Task:** past 7 days × 5 features → tomorrow's max temperature (as a change from today)
* **Data:** Open-Meteo, 2021–2025 daily; train 2021–24, test 2025; Patiala (A), Mumbai (B), New Delhi (C)
* **Model:** Conv1d(5→32) → ReLU → Conv1d(32→64) → ReLU → MaxPool(2) → Flatten(192) → Linear(32) → ReLU → Linear(1); 12,929 weights
* **Training:** MSE loss, Adam lr 0.001, batch 32, early stopping (patience 10)
* **CNN result:** RMSE 1.736 ± 0.013 °C, MAE 1.205 ± 0.011 °C, R² 0.931
* **vs Persistence:** significantly better (p = 0.027)
* **vs MLP / Ridge:** no significant difference (p = 0.33 / 0.45)
* **Ablation:** no component matters significantly (all |Δ RMSE| ≤ 0.011 °C, p > 0.26)
* **Cross-dataset (5 seeds):** Delhi zero-shot 1.763 vs in-domain 1.789 °C → −1.4%, p = 0.10 (transfers);
  Mumbai 1.294 vs 1.200 °C → +7.8%, p = 0.037 (local training needed); Mumbai's biggest input shift = pressure (altitude)
* **Live forecast:** the trained CNN runs in the browser on today's Open-Meteo data, verified against PyTorch
* **Main message:** rigorous evaluation shows that a simple model is enough for next-day temperature. The CNN works, but its complexity is not justified for this task.
