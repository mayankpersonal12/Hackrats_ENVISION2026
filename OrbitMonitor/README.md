# Orbit | Satellite telemetry

A trained segment classifier and a Streamlit review console for the Envision Datathon. All data and model artifacts needed for this run are included. Extract the archive before opening the notebook or starting the app. The fitted bundle is local and requires no API key.

## Launch on Windows

Open PowerShell inside the extracted OrbitMonitor folder with Python 3.12 installed. The following commands create a local environment, install CPU PyTorch and the remaining dependencies, and start the monitor.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Launch on Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
streamlit run app.py
```

Use only trusted joblib and PyTorch files. This run used Python 3.12 on Linux with CPU inference. The Windows commands are provided for convenience and were not executed here. The notebook uses CUDA for neural training when available. For GPU training, install a matching CUDA build of PyTorch in place of the CPU installation above and disable cache reuse.

## Review a flight segment

1. Start with **Official hold-out**. The saved run shows 529 segments and 112 alerts. Filter by channel or change the threshold. The exported alert CSV follows both controls.
2. Select a segment in the inspection panel. For example, segment 318 on CADC0874 has an abrupt drop and recovery. The CNN highlights samples 304–380 in this run. The signed XGBoost contributions show which features raise or lower that branch's log odds. The CNN uses its own frozen cutoff for attribution.
3. Switch to **Upload readings** and choose `example_segment.csv`. New data must contain segment, channel, sampling, timestamp and value. Use a single channel and a positive sampling interval in seconds per segment. Supply at least three unique UTC timestamps per ID. The training data uses 1 s and 5 s intervals. All other columns are ignored during inference. Unknown channels require separate validation.

The model produces a decision after observing a complete segment. Its timeline is indexed by segment start. It cannot provide an early warning before the segment closes. The reference split and newly uploaded data are separate views. Uploaded labels are never used to score data or calculate ground-truth metrics.

## Results and decision rule

Development used 1,594 segments and five stratified grouped folds. Each of six supervised tabular families had 30 Optuna trials per outer partition and a separate 30-trial full-development refit. The 1,080 trials include pruned trials. All calibration mappings and thresholds were learned on development predictions. The core logistic stack used XGBoost and CNN. Adding Isolation Forest or the early-fusion neural network reduced development average precision. Both remain available as diagnostic models.

The calibrated probability average of XGBoost and CNN ranked first among eligible configurations by the equal-weight mean of F1 and average precision. It also ranked first on the official split under the same rule. The threshold is 0.4402471115783068. CatBoost achieved slightly higher AP and fewer false positives, with four more missed anomalies.

| Official hold-out | Value |
|---|---:|
| True positives / false positives | 110 / 2 |
| True negatives / false negatives | 414 / 3 |
| Precision | 98.21% |
| Recall | 97.35% |
| F1 | 0.9778 |
| Average precision (PR-AUC) | 0.9940 |
| ROC-AUC | 0.9978 |
| MCC | 0.9718 |
| Accuracy | 99.05% |

CADC0872, CADC0873 and CADC0874 account for 85 of 112 alerts. The first two have higher volume, while CADC0874 generated alerts on 22 of 52 segments. CADC0890 has only two held-out cases. Small denominators make per-channel comparisons unstable.

The split measures discrimination on these presegmented observations. Shared time periods, segment construction and channel-specific patterns can inflate apparent performance relative to future deployments. Check chronological and unseen-channel performance before field use. TreeSHAP and signal attribution explain separate branches. They cannot confirm the physical cause of a fault.

## Reproduce the analysis

Open `Orbit.ipynb` from this folder with a Python 3.12 Jupyter kernel. The notebook contains all source cells, regenerates the two Python modules and the app, writes the merged CSV, and executes the analysis. Use a copy if editing generated files. Install JupyterLab with `python -m pip install jupyterlab` if needed. Set `REUSE = False` in section 07 for a fresh training run. Otherwise, a matching local development checkpoint skips repeated training. Changing the budget or training data invalidates the checkpoint. Start from a clean kernel when changing versions.

- `orbit.py` contains raw-data validation, feature extraction, the neural architecture, prediction and explanations.
- `training.py` implements fold construction, training, calibration, stacking and comparison.
- `channel_contributions.csv` and `artifacts/alerts.csv` report channel and alert details. `artifacts/errors.csv` lists all five incorrect predictions.
- `artifacts/holdout_metrics.csv`, `artifacts/development_metrics.csv`, `artifacts/oof.csv`, `artifacts/optuna_trials.csv` and the remaining tables document the experiment.
- `artifacts/orbit.joblib`, `artifacts/CNN.pt` and `artifacts/Hybrid.pt` hold the fitted pipeline. Keep the entire artifacts folder together.
- Run `python test_monitor.py` from the project directory to verify reference and upload behavior using Streamlit AppTest.

## Python inference

```python
import pandas as pd
from orbit import predict, load_bundle, describe_alert

model = load_bundle()
print(predict(pd.read_csv("example_segment.csv"), model))
reference = pd.read_csv("artifacts/reference.csv", dtype={"segment": str}, index_col="segment")
print(describe_alert(reference, 318))
```
