# Company Bankruptcy Risk Prediction (Roll No. 16)

A third-year ML lab project that predicts bankruptcy risk from historical company financial ratios using the UCI Polish Companies Bankruptcy dataset.

## Dataset choice

Use **`1year.arff`**. The UCI description says this subset contains 7,027 financial statements (271 bankrupt and 6,756 non-bankrupt) and pairs first-year financial ratios with a bankruptcy outcome five years later. The target is `class`: `1` = bankrupt, `0` = non-bankrupt.

The assignment title mentions market indicators, but this UCI file contains financial ratios rather than market-price/market-volume data. This implementation does not fabricate market data. Explain this limitation in your report and list matched market data as future scope.

Official dataset: https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data

## 1. Get the data

1. Open the UCI link above.
2. Scroll to **Dataset Files**.
3. Download **`1year.arff`** (not `5year.arff`).
4. Put it inside this project's `data` folder so the path is `data/1year.arff`.

## 2. Create the Python environment (Windows / VS Code)

Use Python 3.11 or 3.12.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation for this terminal, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 3. Train and evaluate

Run from the project root folder:

```powershell
python train_model.py --data data/1year.arff
```

The script:

- reads the ARFF data and target;
- creates a stratified train / validation / test split;
- imputes missing values inside ML pipelines;
- trains Logistic Regression, Random Forest and Extra Trees;
- selects a model using validation PR-AUC;
- selects a decision threshold using validation F1;
- evaluates once on the untouched test set;
- saves the trained model and report outputs.

Generated files:

- `models/bankruptcy_pipeline.joblib` — selected trained model;
- `models/metadata.json` — feature names and decision threshold;
- `reports/metrics.json` — test metrics;
- `reports/validation_model_comparison.csv` — model comparison;
- `reports/feature_importance.csv` — global feature importance;
- `reports/confusion_matrix.png` — test confusion matrix;
- `reports/precision_recall_curve.png` — test PR curve;
- `reports/top_features.png` — top global model inputs;
- `reports/demo_samples.csv` — five anonymous test rows for the app demo.

## 4. Start the web app

```powershell
streamlit run app.py
```

The app opens in your browser. Use **Analyze a company** to test an anonymous held-out example or upload a CSV with the 64 feature columns. Use **Model performance** to show the real held-out test results.

## 5. What to demonstrate to your professor

1. Show the UCI dataset source and explain what one row and the target mean.
2. Show the class imbalance (bankrupt vs non-bankrupt counts).
3. Run `train_model.py` and explain the three models.
4. Explain why accuracy alone is misleading for this imbalanced dataset; discuss recall, precision, F1 and PR-AUC.
5. Open the Streamlit app, analyze a demo record, then upload a CSV.
6. Show the confusion matrix and precision–recall curve.
7. State the limitation honestly: no stock-market variables are present in this UCI subset.

## Important interpretation note

The output is a **model score**, not a calibrated real-world probability of bankruptcy. The threshold is selected on validation data and is used to classify a score as lower or elevated model risk. This is an educational model, not financial advice or a production credit-risk decision system.

## Suggested report citation

Tomczak, S. (2016). *Polish Companies Bankruptcy* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5F600. License: CC BY 4.0.
