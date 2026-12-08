# AI Customer Churn Prediction & Retention System

**Predict • Analyze • Retain**

A Streamlit CCE project that trains and compares only a Decision Tree Classifier and K-Nearest Neighbour (KNN) for customer churn. It supports CSV, Excel (`.xlsx`/`.xls`), and JSON tables, individual and bulk predictions, evaluation of labelled uploads, and optional K-Means segmentation.

## Project structure

```text
ai_customer_churn/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── telco_churn.csv
└── models/                 # Created after training; stores the joblib bundle
```

The app looks for `data/telco_churn.csv` as its starter dataset. If it is not present, upload a labelled table from **Train Model**. The reference dataset is Kaggle's [Telco Customer Churn](https://www.kaggle.com/blastchar/telco-customer-churn). Kaggle may require an account to download it; place the downloaded CSV at the path above. You can also train with any compatible labelled table after selecting its target and feature columns.

## Features

- Dynamic target and feature selection; no fixed Telco feature schema is required.
- Median/mode imputation and one-hot encoding inside each model pipeline. Numeric features are scaled for distance-based KNN. Preprocessing is fitted only on the training split.
- Stratified 80/20 train/test split with `random_state=42`.
- Accuracy, churn precision/recall/F1, ROC-AUC, confusion matrix, and classification report for both models; the best model is chosen by F1.
- Individual customer form, bulk predictions with original columns preserved, labelled-upload evaluation, and CSV download.
- Joblib model persistence at `models/churn_models.joblib`.
- Optional Unit IV K-Means segmentation with an elbow curve, silhouette score, cluster summaries, and PCA chart. It is kept separate from classification.

## Installation

Python 3.10 or newer is recommended.

### Windows PowerShell

```powershell
cd path\to\ai_customer_churn
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
cd path/to/ai_customer_churn
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit. On first use, open **Train Model**, select a labelled dataset, choose the target and positive (churn) label, confirm features, and train. The saved bundle is loaded on later runs. Bulk data and manual prediction need all trained feature columns; extra columns are preserved in bulk output and ignored by the classifier.

## Data and interpretation notes

- Only tabular CSV, Excel, and JSON files are accepted. Files need unique columns and data rows. A binary target with enough examples in each class is required for training.
- Unknown categories are safely ignored by the one-hot encoder. Invalid numeric values become missing and are imputed using training-set medians.
- Risk levels use probability bands: Low below 40%, Medium from 40% to below 70%, and High at 70% or above.
- Retention text is a model-assisted business suggestion, not a guaranteed outcome. Do not use predictions as the sole basis for consequential decisions.
- The app does not send uploaded data to an external service.
