"""
プロジェクトの設定ファイル
"""

# データ関連の設定
DATA_CONFIG = {
    'categorical_columns': ['FBS', 'HbA1c', 'US', 'HbA1c_NGSP'],
    'numeric_columns_to_standardize': [
        'Age', 'weight', 'BMI', 'SBP', 'DBP', 'TG', 'HDL', 'LDL',
        'GOT', 'GPT', 'γ_GT', 'FBS', 'HbA1c', 'Ht', 'Hb', 'RBC', 'HbA1c_NGSP'
    ],
    'blood_data_columns': [
        'TG', 'HDL', 'LDL', 'GOT', 'GPT', 'γ_GT', 'FBS',
        'HbA1c', 'Ht', 'Hb', 'RBC', 'HbA1c_NGSP'
    ]
}

# モデル訓練の設定
MODEL_CONFIG = {
    'lightgbm': {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.9,
        'num_boost_round': 100
    },
    'xgboost': {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'max_depth': 6,
        'eta': 0.3,
        'subsample': 0.8,
        'n_estimators': 100
    },
    'logistic_regression': {
        'max_iter': 1000,
        'solver': 'lbfgs'
    }
}

# データ分割の設定
SPLIT_CONFIG = {
    'test_size': 0.2,
    'random_state': 42
}

# 可視化の設定
PLOT_CONFIG = {
    'figure_size': (10, 8),
    'dpi': 100,
    'style': 'seaborn-v0_8-darkgrid'
}

# ファイルパスの設定
FILE_PATHS = {
    'raw_data': '【元データ】LightGBM分析データ_欠損値処理.xlsx',
    'cleaned_data': 'cleaned_data.xlsx',
    'standardized_data': 'lightGBM_data_standard.xlsx'
}
