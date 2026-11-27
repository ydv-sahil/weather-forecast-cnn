"""
06_build_dashboard.py
=====================
STEP 6: build the interactive results dashboard to show in the presentation.

What this script does
---------------------
1. Reads the results saved by scripts 03, 04 and 05 (results/*.json).
2. Reads the raw data of all three cities (data/*.csv) for the dataset explorer.
3. Reads the real PyTorch model layer by layer to describe the architecture.
4. Exports the trained weights of the Patiala, Delhi and Mumbai CNNs so the
   "Live Forecast" tab can run them in the browser on today's weather.
5. Puts everything into dashboard_template.html and writes  dashboard.html.

dashboard.html is ONE self-contained file (data, charts, models and images
inside). Double-click it to open it in any web browser; no Python is needed.
All evaluation tabs work offline. Only the Live Forecast tab needs internet,
to download today's weather from the free Open-Meteo API.

The dashboard trains nothing. Because it reads the files written by scripts
03-05, its numbers always match theirs.

Run:   python 06_build_dashboard.py        (after scripts 01-05)
Makes: dashboard.html
"""

import base64
import importlib
import json
from datetime import datetime

import numpy as np
import torch

utils = importlib.import_module("02_model_and_utils")
fetch = importlib.import_module("01_fetch_data")  # only to reuse the city coordinates

# Cities shown on the dashboard: coordinates come from 01_fetch_data.py
CITY_INFO = {key: {"name": {"patiala": "Patiala", "mumbai": "Mumbai", "delhi": "New Delhi"}[key],
                   "region": {"patiala": "Punjab", "mumbai": "Maharashtra", "delhi": "Delhi"}[key],
                   "lat": info["lat"], "lon": info["lon"]}
             for key, info in fetch.CITIES.items()}

TEMPLATE = utils.PROJECT_DIR / "dashboard_template.html"
OUTPUT = utils.PROJECT_DIR / "dashboard.html"
FIGURES = ["statistical_comparison.png", "ablation_study.png", "cross_dataset_validation.png"]


def load_json(name):
    path = utils.RESULTS_DIR / name
    if not path.exists():
        raise SystemExit(f"results/{name} not found. Run scripts 03, 04 and 05 first.")
    return json.loads(path.read_text(encoding="utf-8"))


def describe_architecture():
    """Pass one dummy input through the real CNN and record each layer's output shape."""
    model = utils.CNN1D(len(utils.ALL_FEATURES), utils.WINDOW)
    x = torch.zeros(1, utils.WINDOW, len(utils.ALL_FEATURES))   # batch of 1 sample
    shape = lambda t: " × ".join(str(s) for s in t.shape[1:])   # hide the batch dimension

    rows = [{"layer": "Input", "detail": f"{utils.WINDOW} days × {len(utils.ALL_FEATURES)} weather features",
             "shape": shape(x), "params": 0}]
    x = x.permute(0, 2, 1)
    rows.append({"layer": "Permute", "detail": "features become channels (Conv1d wants channels first)",
                 "shape": shape(x), "params": 0})

    conv_count = linear_count = 0
    for layer in list(model.conv) + list(model.head):
        x = layer(x)
        kind = layer.__class__.__name__
        if kind == "Conv1d":
            conv_count += 1
            name = f"Conv1d {layer.in_channels}→{layer.out_channels}, kernel {layer.kernel_size[0]}"
            detail = (f"{layer.out_channels} filters slide along time; each looks at 3 days × all features"
                      if conv_count == 1 else f"{layer.out_channels} filters combine simple patterns into complex ones")
        elif kind == "ReLU":
            name, detail = "ReLU", "max(0, x): adds non-linearity"
        elif kind == "MaxPool1d":
            name, detail = "MaxPool1d(2)", "keeps the strongest value of each pair of time steps"
        elif kind == "Flatten":
            name, detail = "Flatten", "turns the feature maps into one long vector"
        else:  # Linear
            linear_count += 1
            name = f"Linear {layer.in_features}→{layer.out_features}"
            detail = ("combines all detected patterns" if linear_count == 1
                      else "outputs the predicted temperature CHANGE (°C)")
        params = sum(p.numel() for p in layer.parameters())
        rows.append({"layer": name, "detail": detail, "shape": shape(x), "params": params})

    total = sum(p.numel() for p in model.parameters())
    return rows, total


def export_model(key):
    """Export a trained CNN so the dashboard can run it in the browser (Live Forecast tab).

    The browser re-implements the same forward pass (Conv1d -> ReLU -> Conv1d -> ReLU ->
    MaxPool -> Flatten -> Linear -> ReLU -> Linear) in JavaScript. To prove that the
    JavaScript version computes exactly what PyTorch computes, we also store one test
    input (the city's last 7 days) with PyTorch's answer; the dashboard checks it on load.
    """
    model, (x_mean, x_std), ckpt = utils.load_model(utils.MODELS_DIR / f"cnn_{key}.pt")
    sd = model.state_dict()
    r = lambda t: np.round(t.numpy().astype(float), 6).tolist()

    df = utils.load_city(key)
    x_raw = df[ckpt["features"]].tail(ckpt["window"]).to_numpy(dtype=np.float32)
    with torch.no_grad():
        change = model(torch.tensor((x_raw - x_mean) / x_std)[None]).item()

    return {
        "features": ckpt["features"], "window": ckpt["window"],
        "x_mean": x_mean.tolist(), "x_std": x_std.tolist(),
        "convs": [{"w": r(sd["conv.0.weight"]), "b": r(sd["conv.0.bias"])},
                  {"w": r(sd["conv.2.weight"]), "b": r(sd["conv.2.bias"])}],
        "fc": [{"w": r(sd["head.1.weight"]), "b": r(sd["head.1.bias"])},
               {"w": r(sd["head.3.weight"]), "b": r(sd["head.3.bias"])}],
        "selftest": {"x_raw": x_raw.round(2).tolist(), "change": change},
    }


def main():
    stats = load_json("stats_results.json")
    city_data = {key: utils.load_city(key) for key in CITY_INFO}
    architecture, total_params = describe_architecture()

    cities = {"dates": city_data["patiala"]["date"].dt.strftime("%Y-%m-%d").tolist()}
    for key, df in city_data.items():
        cities[key] = {f: df[f].round(2).tolist() for f in utils.ALL_FEATURES}

    models = {}
    for key in CITY_INFO:
        if not (utils.MODELS_DIR / f"cnn_{key}.pt").exists():
            raise SystemExit(f"models/cnn_{key}.pt not found. Run scripts 03 and 05 first.")
        models[key] = export_model(key)

    figures = {}
    for name in FIGURES:
        path = utils.RESULTS_DIR / name
        if path.exists():  # PNG images are embedded as text (base64) so the file stays self-contained
            figures[name] = base64.b64encode(path.read_bytes()).decode("ascii")

    data = {
        "generated": datetime.now().strftime("%d %b %Y, %H:%M"),
        "stats": stats,
        "ablation": load_json("ablation_results.json"),
        "cross": load_json("cross_dataset_results.json"),
        "architecture": architecture,
        "total_params": total_params,
        "cities": cities,
        "city_info": CITY_INFO,
        "models": models,
        "figures": figures,
        "settings": {
            "features": utils.ALL_FEATURES, "window": utils.WINDOW, "test_start": utils.TEST_START,
            "seeds": utils.SEEDS, "max_epochs": utils.MAX_EPOCHS, "patience": utils.PATIENCE,
            "validation_fraction": utils.VALIDATION_FRACTION, "batch_size": utils.BATCH_SIZE,
            "learning_rate": utils.LEARNING_RATE, "n_train": stats["n_train"],
        },
    }

    # "</" is escaped so that no text inside the data can close the <script> tag early.
    data_js = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", data_js)
    OUTPUT.write_text(html, encoding="utf-8")

    size_kb = OUTPUT.stat().st_size / 1024
    print(f"Saved {OUTPUT.name} ({size_kb:.0f} KB). Double-click it to open the dashboard in your browser.")


if __name__ == "__main__":
    main()
