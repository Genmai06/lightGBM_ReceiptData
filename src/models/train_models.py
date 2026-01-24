"""
機械学習モデルの訓練と評価のための関数群
"""
import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_curve,
    roc_auc_score
)


def prepare_train_test_data(df, target_column, test_size=0.2, random_state=42):
    """
    訓練データとテストデータに分割する

    Args:
        df (pd.DataFrame): データフレーム
        target_column (str): 目的変数の列名
        test_size (float): テストデータの割合
        random_state (int): 乱数シード

    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    X = df.drop(target_column, axis=1)
    y = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    return X_train, X_test, y_train, y_test


def train_lightgbm(X_train, y_train, params=None):
    """
    LightGBMモデルを訓練する

    Args:
        X_train: 訓練データの特徴量
        y_train: 訓練データの目的変数
        params (dict): LightGBMのパラメータ

    Returns:
        model: 訓練されたLightGBMモデル
    """
    if params is None:
        params = {
            'objective': 'binary',
            'metric': 'binary_logloss',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.9
        }

    train_data = lgb.Dataset(X_train, label=y_train)
    model = lgb.train(params, train_data, num_boost_round=100)

    return model


def train_xgboost(X_train, y_train, params=None):
    """
    XGBoostモデルを訓練する

    Args:
        X_train: 訓練データの特徴量
        y_train: 訓練データの目的変数
        params (dict): XGBoostのパラメータ

    Returns:
        model: 訓練されたXGBoostモデル
    """
    if params is None:
        params = {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'max_depth': 6,
            'eta': 0.3,
            'subsample': 0.8
        }

    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train)

    return model


def train_logistic_regression(X_train, y_train, max_iter=1000):
    """
    ロジスティック回帰モデルを訓練する

    Args:
        X_train: 訓練データの特徴量
        y_train: 訓練データの目的変数
        max_iter (int): 最大反復回数

    Returns:
        model: 訓練されたロジスティック回帰モデル
    """
    model = LogisticRegression(max_iter=max_iter)
    model.fit(X_train, y_train)

    return model


def evaluate_model(model, X_test, y_test, model_type='lightgbm'):
    """
    モデルを評価する

    Args:
        model: 訓練されたモデル
        X_test: テストデータの特徴量
        y_test: テストデータの目的変数
        model_type (str): モデルのタイプ ('lightgbm', 'xgboost', 'logistic')

    Returns:
        dict: 評価指標の辞書
    """
    # 予測
    if model_type == 'lightgbm':
        y_pred_proba = model.predict(X_test)
    elif model_type == 'xgboost':
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    else:  # logistic regression
        y_pred_proba = model.predict_proba(X_test)[:, 1]

    y_pred = (y_pred_proba > 0.5).astype(int)

    # 評価指標を計算
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_pred_proba),
        'confusion_matrix': confusion_matrix(y_test, y_pred)
    }

    return metrics


def get_roc_curve_data(model, X_test, y_test, model_type='lightgbm'):
    """
    ROC曲線のデータを取得する

    Args:
        model: 訓練されたモデル
        X_test: テストデータの特徴量
        y_test: テストデータの目的変数
        model_type (str): モデルのタイプ

    Returns:
        tuple: (fpr, tpr, thresholds, auc_score)
    """
    # 予測確率を取得
    if model_type == 'lightgbm':
        y_pred_proba = model.predict(X_test)
    elif model_type == 'xgboost':
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    else:  # logistic regression
        y_pred_proba = model.predict_proba(X_test)[:, 1]

    # ROC曲線のデータを計算
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    auc_score = roc_auc_score(y_test, y_pred_proba)

    return fpr, tpr, thresholds, auc_score
