"""
統計分析のための関数群
"""
import pandas as pd
import numpy as np
from scipy import stats


def calculate_confidence_interval(df, confidence_level=0.95):
    """
    データフレームの各列に対して平均と信頼区間を計算する

    Args:
        df (pd.DataFrame): データフレーム
        confidence_level (float): 信頼水準（デフォルト: 0.95）

    Returns:
        pd.DataFrame: 平均値、信頼区間の下限・上限を含むデータフレーム
    """
    # 平均を計算
    mean_values = df.mean(skipna=True)
    std_dev = df.std(skipna=True, ddof=1)  # 不偏標準偏差

    # データの個数
    n = len(df)

    # z値（95%信頼区間の場合は1.96）
    z_value = 1.96 if confidence_level == 0.95 else stats.norm.ppf((1 + confidence_level) / 2)

    # 信頼区間を計算
    margin_of_error = z_value * std_dev / np.sqrt(n)
    confidence_interval_lower = mean_values - margin_of_error
    confidence_interval_upper = mean_values + margin_of_error

    # 結果をデータフレームにまとめる
    result_df = pd.DataFrame({
        '平均値': mean_values,
        '95%信頼区間_下限': confidence_interval_lower,
        '95%信頼区間_上限': confidence_interval_upper,
        '95%Cl': margin_of_error
    })

    return result_df


def calculate_frequency(df, exclude_numeric_cols=None):
    """
    カテゴリカル変数の頻度と割合を計算する

    Args:
        df (pd.DataFrame): データフレーム
        exclude_numeric_cols (list): 除外する数値列のリスト

    Returns:
        tuple: (頻度データフレーム, 割合データフレーム)
    """
    df_analysis = df.copy()

    # 指定された数値列を除外
    if exclude_numeric_cols:
        df_analysis = df_analysis.drop(exclude_numeric_cols, axis=1, errors='ignore')

    # 各列の項目ごとの頻度を計算
    frequency_df = df_analysis.apply(pd.Series.value_counts)

    # 各列の項目ごとの割合を計算
    percentage_df = df_analysis.apply(lambda x: x.value_counts(normalize=True))

    return frequency_df, percentage_df


def get_descriptive_statistics(df):
    """
    記述統計量を計算する

    Args:
        df (pd.DataFrame): データフレーム

    Returns:
        pd.DataFrame: 記述統計量
    """
    return df.describe()


def analyze_by_group(df, group_column, target_columns=None):
    """
    グループごとに統計分析を行う

    Args:
        df (pd.DataFrame): データフレーム
        group_column (str): グループ分けする列名
        target_columns (list): 分析対象の列名リスト（Noneの場合は全列）

    Returns:
        dict: グループごとの統計情報
    """
    results = {}

    for group_value in df[group_column].unique():
        if pd.notna(group_value):
            group_df = df[df[group_column] == group_value]

            if target_columns:
                group_df = group_df[target_columns]

            results[group_value] = {
                'count': len(group_df),
                'statistics': get_descriptive_statistics(group_df),
                'confidence_interval': calculate_confidence_interval(group_df)
            }

    return results
