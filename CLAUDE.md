# CLAUDE.md

## Project Overview

This is a **Type 2 Diabetes (T2db) prediction** machine learning project that analyzes receipt data and blood test results to classify diabetes risk. It compares three ML models — LightGBM, XGBoost, and Logistic Regression — and uses SHAP for model interpretability. A key research question is whether blood test data is essential for accurate predictions or if receipt/lifestyle data alone suffices.

## Repository Structure

```
lightGBM_ReceiptData/
├── lightgbm_ReceiptData.ipynb   # Main ML notebook (model training, evaluation, SHAP)
├── Data cleaning.ipynb          # Data preprocessing and cleaning notebook
├── README.md                    # Project README
└── CLAUDE.md                    # This file
```

There are no Python modules, packages, or standalone scripts — all work is done in Jupyter notebooks.

## Data Files (not committed)

The notebooks expect Excel files in the working directory:

- `【元データ】LightGBM分析データ_欠損値処理.xlsx` — Main dataset with missing value handling
- `補完データ02_test03.xlsx` — Imputed data used for the logistic regression model

## Technology Stack

| Category | Libraries |
|---|---|
| Data manipulation | pandas, numpy |
| ML frameworks | lightgbm, xgboost, scikit-learn |
| Class imbalance | imbalanced-learn (imblearn) — `RandomUnderSampler` |
| Visualization | matplotlib, seaborn |
| Interpretability | shap |
| Data I/O | openpyxl (Excel reading) |

**Python version:** 3.8.3 (from notebook kernel metadata)

## Data Pipeline

```
Raw Excel Data
  → Data Cleaning (Data cleaning.ipynb)
    → Label Encoding (categorical: FBS, HbA1c, US, HbA1c_NGSP)
      → Feature Removal (weight, Eating style3_midnight snack, One-year weight change)
        → Train/Test Split
          → Random Undersampling (class imbalance handling)
            → Model Training (LightGBM, XGBoost, Logistic Regression via Bagging)
              → Evaluation (Accuracy, F1, Precision, Confusion Matrix, ROC-AUC)
                → SHAP Analysis (feature importance visualization)
```

The pipeline is run twice: once **with** blood data features and once **without**, to compare predictive value of blood tests.

## Key Conventions

### Language

- **Code comments** are primarily in Japanese (e.g., `# ライブラリのインポート`, `# lightGBMを入れる`)
- **Markdown section headers** in notebooks use Japanese (e.g., "予測モデル作成", "ROC曲線作成")
- **Variable names** are in English

### Naming

- Model variables: `model` (LightGBM), `model_xgb`, `model_lr`
- Data variables: `df`, `df_lr`, `X`, `y`
- Prediction probability variables: `y_test_pred_proba_light`, `y_test_pred_proba_xgb`
- Categorical columns list: `cat_cols = ['FBS', 'HbA1c', 'US', 'HbA1c_NGSP']`

### Modeling Patterns

- **Label Encoding** for categorical features (not one-hot)
- **`random_state=0`** for reproducibility (e.g., in `RandomUnderSampler`)
- **Bagging ensemble** wrapping each base model
- **SHAP `TreeExplainer`** for tree-based models (LightGBM, XGBoost)

### Target Variable

- **`T2db`** — binary classification target (Type 2 Diabetes)

## Running the Project

### Prerequisites

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn lightgbm xgboost shap openpyxl
```

### Execution Order

1. Place the required Excel data files in the project root directory
2. (Optional) Run `Data cleaning.ipynb` for data preprocessing
3. Run `lightgbm_ReceiptData.ipynb` — execute cells sequentially (Cell 0 through Cell 10)

### Outputs

- Console: model metrics (accuracy, F1, precision, AUC scores)
- Inline plots: ROC curves, confusion matrices
- Saved files: `summary_plot_lightgbm.png` (SHAP summary)

## Testing

There is no formal test suite. Validation is done through:

- A **consistency validation cell** (Cell 8) that verifies reproducible results
- **Cross-model comparison** of metrics across LightGBM, XGBoost, and Logistic Regression
- Manual inspection of ROC curves and SHAP plots
- Fixed `random_state` values to ensure deterministic outputs

## Git Conventions

- Commit messages follow the pattern `YYYYMMDD_fix` or `fix_YYYYMMDD`
- Development author: Gennmai6

## Notes for AI Assistants

- All notebook content and comments may be in Japanese — handle accordingly
- The project does not use virtual environments or dependency lock files; install packages manually
- Data files are not in the repository — do not assume they exist when running cells
- The notebooks are research-oriented, not production code; avoid over-engineering suggestions
- When modifying notebooks, preserve the sequential cell execution order
- The main analysis notebook (`lightgbm_ReceiptData.ipynb`) is large (~957 KB); changes should be targeted to specific cells
