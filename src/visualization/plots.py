"""
可視化のための関数群
"""
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import shap


def plot_roc_curves(roc_data_dict, title='ROC Curves Comparison', figsize=(10, 8)):
    """
    複数のモデルのROC曲線を描画する

    Args:
        roc_data_dict (dict): モデル名をキーとし、(fpr, tpr, auc)のタプルを値とする辞書
        title (str): グラフのタイトル
        figsize (tuple): 図のサイズ
    """
    plt.figure(figsize=figsize)

    # 各モデルのROC曲線を描画
    for model_name, (fpr, tpr, auc) in roc_data_dict.items():
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc:.3f})')

    # 対角線（ランダム分類）を描画
    plt.plot([0, 1], [0, 1], 'k--', label='Random (AUC = 0.5)')

    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    return plt.gcf()


def plot_confusion_matrix(cm, model_name='Model', figsize=(8, 6)):
    """
    混同行列を描画する

    Args:
        cm (array): 混同行列
        model_name (str): モデル名
        figsize (tuple): 図のサイズ
    """
    plt.figure(figsize=figsize)

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()

    return plt.gcf()


def plot_shap_summary(model, X_data, model_type='tree', max_display=20, figsize=(10, 8)):
    """
    SHAP値のサマリープロットを描画する

    Args:
        model: 訓練されたモデル
        X_data: 特徴量データ
        model_type (str): モデルのタイプ ('tree', 'linear')
        max_display (int): 表示する特徴量の最大数
        figsize (tuple): 図のサイズ
    """
    # SHAP explainerを作成
    if model_type == 'tree':
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.LinearExplainer(model, X_data)

    # SHAP値を計算
    shap_values = explainer.shap_values(X_data)

    # サマリープロットを描画
    plt.figure(figsize=figsize)
    shap.summary_plot(shap_values, X_data, max_display=max_display, show=False)
    plt.tight_layout()

    return plt.gcf()


def plot_shap_waterfall(model, X_data, sample_index=0, model_type='tree'):
    """
    特定のサンプルに対するSHAP値のウォーターフォールプロットを描画する

    Args:
        model: 訓練されたモデル
        X_data: 特徴量データ
        sample_index (int): 表示するサンプルのインデックス
        model_type (str): モデルのタイプ
    """
    # SHAP explainerを作成
    if model_type == 'tree':
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.LinearExplainer(model, X_data)

    # SHAP値を計算
    shap_values = explainer.shap_values(X_data)

    # ウォーターフォールプロットを描画
    shap.plots.waterfall(shap_values[sample_index])

    return plt.gcf()


def plot_feature_importance(model, feature_names, top_n=20, figsize=(10, 8)):
    """
    特徴量の重要度を描画する

    Args:
        model: 訓練されたモデル（LightGBMまたはXGBoost）
        feature_names (list): 特徴量名のリスト
        top_n (int): 表示する上位N個の特徴量
        figsize (tuple): 図のサイズ
    """
    # 特徴量の重要度を取得
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'feature_importance'):
        importances = model.feature_importance()
    else:
        raise ValueError("モデルに特徴量の重要度がありません")

    # 重要度でソート
    indices = np.argsort(importances)[::-1][:top_n]

    plt.figure(figsize=figsize)
    plt.barh(range(top_n), importances[indices])
    plt.yticks(range(top_n), [feature_names[i] for i in indices])
    plt.xlabel('Feature Importance')
    plt.title(f'Top {top_n} Feature Importances')
    plt.gca().invert_yaxis()
    plt.tight_layout()

    return plt.gcf()


def plot_correlation_matrix(df, figsize=(12, 10), cmap='coolwarm'):
    """
    相関行列を描画する

    Args:
        df (pd.DataFrame): データフレーム
        figsize (tuple): 図のサイズ
        cmap (str): カラーマップ
    """
    plt.figure(figsize=figsize)

    # 相関行列を計算
    corr = df.corr()

    # ヒートマップを描画
    sns.heatmap(corr, annot=False, cmap=cmap, center=0,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    plt.title('Correlation Matrix')
    plt.tight_layout()

    return plt.gcf()
