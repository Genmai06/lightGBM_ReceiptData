# LightGBM Receipt Data Analysis

健康診断データ（レシートデータ）を用いた2型糖尿病（T2DM）の予測分析プロジェクト

## プロジェクト概要

このプロジェクトは、健康診断データから2型糖尿病のリスクを予測する機械学習モデルを構築します。LightGBM、XGBoost、ロジスティック回帰などのモデルを使用し、SHAP値による特徴量の重要度分析も行います。

## 主な機能

- **データクリーニング**: 欠損値処理、データ標準化
- **統計分析**: 基本統計量、信頼区間の計算、グループ別分析
- **機械学習モデル**: LightGBM、XGBoost、ロジスティック回帰による予測
- **モデル評価**: ROC曲線、混同行列、各種評価指標
- **特徴量分析**: SHAP値を用いた特徴量の重要度分析
- **可視化**: ROC曲線、混同行列、SHAP値のプロット

## プロジェクト構造

```
lightGBM_ReceiptData/
├── notebooks/                      # Jupyterノートブック
│   ├── Data cleaning.ipynb         # データクリーニングと統計分析
│   └── lightgbm_ReceiptData.ipynb  # モデル訓練と評価
├── src/                            # ソースコード
│   ├── data_processing/            # データ処理モジュール
│   │   ├── data_cleaning.py        # データクリーニング関数
│   │   └── statistics.py           # 統計分析関数
│   ├── models/                     # モデルモジュール
│   │   └── train_models.py         # モデル訓練・評価関数
│   ├── visualization/              # 可視化モジュール
│   │   └── plots.py                # グラフ描画関数
│   └── utils/                      # ユーティリティ
│       └── config.py               # 設定ファイル
├── requirements.txt                # 依存パッケージ
├── setup.py                        # セットアップスクリプト
├── .gitignore                      # Git除外設定
└── README.md                       # このファイル
```

## セットアップ

### 1. リポジトリのクローン

```bash
git clone <repository-url>
cd lightGBM_ReceiptData
```

### 2. 仮想環境の作成（推奨）

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# または
venv\Scripts\activate  # Windows
```

### 3. 依存パッケージのインストール

```bash
pip install -r requirements.txt
```

または、開発モードでインストール：

```bash
pip install -e .
```

## 使用方法

### データクリーニングと前処理

```python
from src.data_processing import load_and_clean_data, standardize_columns
from src.utils import DATA_CONFIG

# データ読み込みとクリーニング
df = load_and_clean_data('your_data.xlsx')

# 列の標準化
df_standardized = standardize_columns(
    df,
    DATA_CONFIG['numeric_columns_to_standardize']
)
```

### 統計分析

```python
from src.data_processing import calculate_confidence_interval, analyze_by_group

# 信頼区間の計算
ci_results = calculate_confidence_interval(df)

# グループ別分析（例：T2DBグループ別）
group_analysis = analyze_by_group(df, 'T2db')
```

### モデル訓練

```python
from src.models import (
    prepare_train_test_data,
    train_lightgbm,
    train_xgboost,
    evaluate_model
)

# データ分割
X_train, X_test, y_train, y_test = prepare_train_test_data(df, 'T2db')

# LightGBMモデル訓練
lgb_model = train_lightgbm(X_train, y_train)

# XGBoostモデル訓練
xgb_model = train_xgboost(X_train, y_train)

# モデル評価
lgb_metrics = evaluate_model(lgb_model, X_test, y_test, model_type='lightgbm')
xgb_metrics = evaluate_model(xgb_model, X_test, y_test, model_type='xgboost')
```

### 可視化

```python
from src.visualization import plot_roc_curves, plot_shap_summary
from src.models import get_roc_curve_data

# ROC曲線のデータ取得
lgb_roc = get_roc_curve_data(lgb_model, X_test, y_test, 'lightgbm')
xgb_roc = get_roc_curve_data(xgb_model, X_test, y_test, 'xgboost')

# ROC曲線の描画
roc_data = {
    'LightGBM': (lgb_roc[0], lgb_roc[1], lgb_roc[3]),
    'XGBoost': (xgb_roc[0], xgb_roc[1], xgb_roc[3])
}
plot_roc_curves(roc_data)

# SHAP値のサマリープロット
plot_shap_summary(lgb_model, X_test)
```

## データについて

このプロジェクトでは、以下の健康診断データを使用します：

### 基本情報
- Age（年齢）
- sex（性別）
- weight（体重）
- BMI（体格指数）

### バイタルサイン
- SBP（収縮期血圧）
- DBP（拡張期血圧）

### 血液検査データ
- TG（中性脂肪）
- HDL（HDLコレステロール）
- LDL（LDLコレステロール）
- GOT、GPT、γ_GT（肝機能）
- FBS（空腹時血糖）
- HbA1c、HbA1c_NGSP（ヘモグロビンA1c）
- Ht（ヘマトクリット値）
- Hb（ヘモグロビン）
- RBC（赤血球数）

### 生活習慣
- smoking（喫煙）
- drinking（飲酒）
- Exercise habit（運動習慣）
- Sleeping（睡眠）
- 食生活に関する項目

### 目的変数
- T2db：2型糖尿病の有無（0: なし、1: あり）

## 分析の流れ

1. **データクリーニング**
   - 欠損値の処理
   - データ型の変換
   - データの標準化

2. **統計分析**
   - 基本統計量の算出
   - グループ別分析（T2DB有無による比較）
   - 信頼区間の計算

3. **モデル構築**
   - 血液データありのモデル
   - 血液データなしのモデル
   - 複数のアルゴリズムの比較

4. **モデル評価**
   - ROC曲線とAUC
   - 混同行列
   - 精度、適合率、再現率、F1スコア

5. **特徴量分析**
   - SHAP値による特徴量の重要度分析
   - どの特徴量が予測に重要かを可視化

## Jupyter Notebookの使用

プロジェクトには2つのノートブックが含まれています：

1. **Data cleaning.ipynb**: データクリーニングと統計分析
2. **lightgbm_ReceiptData.ipynb**: モデル訓練と評価

ノートブックを起動：

```bash
jupyter notebook notebooks/
```

## 主要な依存パッケージ

- pandas: データ処理
- numpy: 数値計算
- scikit-learn: 機械学習
- lightgbm: LightGBMモデル
- xgboost: XGBoostモデル
- shap: SHAP値による特徴量分析
- matplotlib, seaborn: データ可視化

## ライセンス

MIT License

## 貢献

プルリクエストを歓迎します。大きな変更の場合は、まずissueを開いて変更内容を議論してください。

## 参考文献

- LightGBM: https://lightgbm.readthedocs.io/
- XGBoost: https://xgboost.readthedocs.io/
- SHAP: https://shap.readthedocs.io/

## お問い合わせ

質問や提案がある場合は、issueを作成してください。
