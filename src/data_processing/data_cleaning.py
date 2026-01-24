"""
データクリーニングと前処理のための関数群
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


def convert_to_numeric(value):
    """
    値を数値型に変換する

    Args:
        value: 変換する値

    Returns:
        float: 変換された数値、変換できない場合はNaN
    """
    try:
        return float(value)
    except:
        return np.nan


def load_and_clean_data(file_path):
    """
    Excelデータを読み込み、基本的なクリーニングを行う

    Args:
        file_path (str): Excelファイルのパス

    Returns:
        pd.DataFrame: クリーニングされたデータフレーム
    """
    # データ読み込み
    df = pd.read_excel(file_path)

    # 空の文字列をNaNに置き換え
    df = df.replace('', np.nan)

    # -1をNaNに置き換え
    df = df.replace(-1, np.nan)

    return df


def convert_categorical_to_numeric(df, columns):
    """
    カテゴリカル列を数値型に変換する

    Args:
        df (pd.DataFrame): データフレーム
        columns (list): 変換する列名のリスト

    Returns:
        pd.DataFrame: 変換後のデータフレーム
    """
    df_copy = df.copy()
    for col in columns:
        if col in df_copy.columns:
            df_copy[col] = df_copy[col].apply(convert_to_numeric)
    return df_copy


def standardize_columns(df, columns_to_standardize):
    """
    指定された列を標準化する

    Args:
        df (pd.DataFrame): データフレーム
        columns_to_standardize (list): 標準化する列名のリスト

    Returns:
        pd.DataFrame: 標準化されたデータフレーム
    """
    df_copy = df.copy()

    # 数値型の列のみを抽出
    numeric_columns = df_copy.select_dtypes(include=['float64', 'int64']).columns

    # 標準化を行いたい列のうち、数値型の列のみを抽出
    columns_to_standardize = list(set(columns_to_standardize) & set(numeric_columns))

    scaler = StandardScaler()

    # 各列を標準化
    for column in columns_to_standardize:
        df_copy[column] = scaler.fit_transform(df_copy[[column]])

    return df_copy


def check_missing_values(df):
    """
    欠損値の数を確認する

    Args:
        df (pd.DataFrame): データフレーム

    Returns:
        pd.Series: 各列の欠損値の数
    """
    return df.isnull().sum()


def filter_by_condition(df, column, value):
    """
    指定された条件でデータをフィルタリングする

    Args:
        df (pd.DataFrame): データフレーム
        column (str): フィルタリングする列名
        value: フィルタリングする値

    Returns:
        pd.DataFrame: フィルタリングされたデータフレーム
    """
    return df[df[column] == value]
