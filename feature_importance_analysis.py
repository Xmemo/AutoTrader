#!/usr/bin/env python3
# feature_importance_analysis.py
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger('feature_importance')

# 常量配置
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CSV_PATH = os.path.join(ROOT_DIR, 'extracted_smart_money_data.csv')
MODEL_PATH = os.path.join(ROOT_DIR, 'final_gb_model.joblib')  # 或 'final_gb_model_smote.joblib'
OUTPUT_DIR = 'feature_analysis'  # 用于保存分析结果的目录
PROFITABLE_THRESHOLD = 2.0  # 与训练模型时使用的相同
BASE_FEATURE_COLS = ['Total_Smart_Money', 'SB', 'Total_Blue_Heart_Percent1']
TARGET_RAW_COL = '盈利倍数'
TARGET_COL = 'is_profitable'
TEST_SIZE = 0.2
RANDOM_STATE = 42
IDENTIFIER_COL = 'Symbol'
NUM_BOOTSTRAP_SAMPLES = 50  # 用于稳定性分析的bootstrap样本数量

def load_data():
    """加载并预处理数据。"""
    logger.info(f"正在加载数据: {DATA_CSV_PATH}")
    try:
        df = pd.read_csv(DATA_CSV_PATH)
        logger.info(f"数据已加载，形状: {df.shape}")
        
        # 数据清洗处理
        for col in ['SB', 'Total_Blue_Heart_Percent1']:
            if col in df.columns and df[col].dtype == 'object':
                df[col] = df[col].astype(str).str.replace('%', '', regex=False)
                
        # 将所有特征列转换为数字类型并处理缺失值
        for col in BASE_FEATURE_COLS + [TARGET_RAW_COL]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                
        # 删除缺失值
        initial_rows = df.shape[0]
        df = df.dropna(subset=BASE_FEATURE_COLS + [TARGET_RAW_COL])
        logger.info(f"删除缺失值后的行数: {df.shape[0]} (删除了 {initial_rows - df.shape[0]} 行)")
        
        # 创建目标变量
        df[TARGET_COL] = (df[TARGET_RAW_COL] >= PROFITABLE_THRESHOLD).astype(int)
        logger.info(f"目标变量分布:\n{df[TARGET_COL].value_counts(normalize=True)}")
        
        return df
        
    except Exception as e:
        logger.error(f"加载数据时出错: {e}")
        raise

def prepare_features(df):
    """应用特征工程并准备特征集。"""
    logger.info("正在应用特征工程...")
    
    # 使用与evaluate_model.py相同的特征工程方式
    epsilon = 1e-6
    
    # 应用特征工程
    df['TSM_div_SB'] = df['Total_Smart_Money'] / (df['SB'] + epsilon)
    df['TSM_div_BlueHeart'] = df['Total_Smart_Money'] / (df['Total_Blue_Heart_Percent1'] + epsilon)
    df['SB_div_BlueHeart'] = df['SB'] / (df['Total_Blue_Heart_Percent1'] + epsilon)
    df['TSM_mul_SB'] = df['Total_Smart_Money'] * df['SB']
    df['TSM_mul_BlueHeart'] = df['Total_Smart_Money'] * df['Total_Blue_Heart_Percent1']
    df['SB_mul_BlueHeart'] = df['SB'] * df['Total_Blue_Heart_Percent1']
    df['TSM_plus_SB'] = df['Total_Smart_Money'] + df['SB']
    df['TSM_plus_BlueHeart'] = df['Total_Smart_Money'] + df['Total_Blue_Heart_Percent1']
    df['SB_plus_BlueHeart'] = df['SB'] + df['Total_Blue_Heart_Percent1']
    df['TSM_minus_SB'] = df['Total_Smart_Money'] - df['SB']
    df['SB_minus_TSM'] = df['SB'] - df['Total_Smart_Money']
    df['TSM_minus_BlueHeart'] = df['Total_Smart_Money'] - df['Total_Blue_Heart_Percent1']
    df['BlueHeart_minus_TSM'] = df['Total_Blue_Heart_Percent1'] - df['Total_Smart_Money']
    df['SB_minus_BlueHeart'] = df['SB'] - df['Total_Blue_Heart_Percent1']
    df['BlueHeart_minus_SB'] = df['Total_Blue_Heart_Percent1'] - df['SB']
    
    logger.info("特征工程完成")
    
    # 定义特征列表，与evaluate_model.py中的保持一致
    feature_columns = [
        'Total_Smart_Money', 'SB', 'Total_Blue_Heart_Percent1',
        'TSM_div_SB', 'TSM_div_BlueHeart', 'SB_div_BlueHeart',
        'TSM_mul_SB', 'TSM_mul_BlueHeart', 'SB_mul_BlueHeart',
        'TSM_plus_SB', 'TSM_plus_BlueHeart', 'SB_plus_BlueHeart',
        'TSM_minus_SB', 'SB_minus_TSM', 'TSM_minus_BlueHeart',
        'BlueHeart_minus_TSM', 'SB_minus_BlueHeart', 'BlueHeart_minus_SB'
    ]
    
    logger.info(f"特征数量: {len(feature_columns)}")
    
    X = df[feature_columns]
    y = df[TARGET_COL]
    
    # 处理无穷值和NaN
    X = X.replace([np.inf, -np.inf], np.nan)
    all_nan_cols = X.columns[X.isnull().all()]
    if not all_nan_cols.empty:
        logger.warning(f"全为NaN的列: {all_nan_cols.tolist()}")
        X = X.drop(columns=all_nan_cols)
        feature_columns = X.columns.tolist()
    
    # 填充剩余的NaN值
    nan_counts = X.isnull().sum()
    if nan_counts.sum() > 0:
        logger.warning(f"用0填充 {nan_counts.sum()} 个NaN值")
        X = X.fillna(0)
    
    return X, y, feature_columns

def load_model():
    """加载训练好的模型。"""
    logger.info(f"正在加载模型: {MODEL_PATH}")
    try:
        model = joblib.load(MODEL_PATH)
        logger.info(f"模型类型: {type(model)}")
        
        # 检查模型是否为Pipeline
        if hasattr(model, 'steps'):
            logger.info("模型是一个Pipeline，包含以下步骤:")
            for name, step in model.steps:
                logger.info(f"- {name}: {type(step).__name__}")
        
        return model
    except Exception as e:
        logger.error(f"加载模型时出错: {e}")
        raise

def compute_shap_values(model, X, feature_names):
    """计算SHAP值并返回SHAP解释器。"""
    logger.info("计算SHAP值...")
    
    # 检查模型是否为Pipeline
    if hasattr(model, 'steps'):
        logger.info("处理Pipeline模型")
        # 提取分类器（假设分类器是Pipeline的最后一步）
        classifier = model.steps[-1][1]
        logger.info(f"提取的分类器类型: {type(classifier).__name__}")
        
        # 使用Pipeline的所有前置步骤对数据进行转换
        X_transformed = X.copy()
        for name, transform in model.steps[:-1]:
            logger.info(f"应用{name}转换")
            X_transformed = transform.transform(X_transformed)
        
        logger.info("使用转换后的数据计算SHAP值")
    else:
        logger.info("模型不是Pipeline，直接使用")
        classifier = model
        X_transformed = X
    
    # 为树模型创建SHAP解释器
    explainer = shap.TreeExplainer(classifier)
    
    # 计算SHAP值
    shap_values = explainer.shap_values(X_transformed)
    
    # 如果返回的是一个列表（对于二分类问题），只保留正类的值
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # 使用正类的SHAP值
    
    logger.info(f"SHAP值计算完成，形状: {shap_values.shape}")
    
    return explainer, shap_values, X_transformed

def plot_shap_summary(shap_values, X_transformed, feature_names, output_path):
    """绘制SHAP摘要图。"""
    plt.figure(figsize=(12, 8))
    # 注意：X_transformed可能不再与feature_names匹配，所以不再传递feature_names参数
    shap.summary_plot(shap_values, X_transformed, show=False)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    logger.info(f"SHAP摘要图已保存到: {output_path}")

def plot_shap_bar(shap_values, feature_names, output_path):
    """绘制SHAP条形图。"""
    plt.figure(figsize=(12, 8))
    shap_importance = np.abs(shap_values).mean(0)
    importance_df = pd.DataFrame(list(zip(feature_names, shap_importance)), 
                                columns=['feature', 'importance'])
    importance_df = importance_df.sort_values('importance', ascending=False)
    
    plt.barh(importance_df['feature'][:20], importance_df['importance'][:20])
    plt.xlabel('平均SHAP值（绝对值）')
    plt.title('特征重要性（基于SHAP值）')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    logger.info(f"SHAP条形图已保存到: {output_path}")

def bootstrap_feature_importance(model, X, y, feature_names, n_samples=50):
    """
    使用bootstrap采样评估特征重要性的稳定性。
    返回每个特征在不同bootstrap样本上的重要性平均值和标准差。
    """
    logger.info(f"开始bootstrap分析（{n_samples}个样本）...")
    
    # 检查模型是否为Pipeline并提取分类器
    if hasattr(model, 'steps'):
        classifier = model.steps[-1][1]
        transform_pipeline = model[:-1]  # 获取除最后一步外的所有转换步骤
        logger.info(f"Bootstrap使用Pipeline中的分类器: {type(classifier).__name__}")
    else:
        classifier = model
        transform_pipeline = None
        logger.info("Bootstrap使用非Pipeline模型")
    
    n_features = len(feature_names)
    importance_matrix = np.zeros((n_samples, n_features))
    
    for i in range(n_samples):
        logger.info(f"处理bootstrap样本 {i+1}/{n_samples}")
        
        # 创建bootstrap样本
        indices = np.random.choice(len(X), len(X), replace=True)
        X_boot, y_boot = X.iloc[indices], y.iloc[indices]
        
        # 如果模型是Pipeline，应用转换
        if transform_pipeline is not None:
            X_boot_transformed = transform_pipeline.transform(X_boot)
        else:
            X_boot_transformed = X_boot
        
        # 计算SHAP值
        explainer = shap.TreeExplainer(classifier)
        shap_values = explainer.shap_values(X_boot_transformed)
        
        # 如果是二分类问题，取正类的SHAP值
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        
        # 计算每个特征的平均绝对SHAP值
        importance_matrix[i, :] = np.abs(shap_values).mean(0)
    
    # 计算每个特征重要性的平均值和标准差
    mean_importance = importance_matrix.mean(axis=0)
    std_importance = importance_matrix.std(axis=0)
    
    # 创建结果DataFrame
    result_df = pd.DataFrame({
        'feature': feature_names,
        'mean_importance': mean_importance,
        'std_importance': std_importance,
        'cv': std_importance / mean_importance  # 变异系数（越小越稳定）
    })
    
    result_df = result_df.sort_values('mean_importance', ascending=False)
    logger.info("Bootstrap分析完成")
    
    return result_df

def plot_bootstrap_results(bootstrap_results, output_path):
    """绘制bootstrap特征重要性和稳定性图。"""
    # 只展示前20个特征
    top_features = bootstrap_results.head(20).copy()
    
    plt.figure(figsize=(12, 10))
    
    # 绘制特征重要性条形图，带有误差线
    plt.barh(top_features['feature'][::-1], top_features['mean_importance'][::-1], 
             xerr=top_features['std_importance'][::-1], alpha=0.7)
    
    plt.xlabel('平均SHAP值（绝对值）')
    plt.title('特征重要性稳定性分析（基于Bootstrap）')
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    
    logger.info(f"Bootstrap分析图已保存到: {output_path}")

def select_stable_features(bootstrap_results, cv_threshold=0.5, top_n=None):
    """
    根据bootstrap分析结果选择稳定且重要的特征。
    
    cv_threshold: 变异系数的阈值，低于此值的特征被认为是稳定的
    top_n: 返回的最重要特征的数量
    """
    # 先按变异系数筛选稳定的特征
    stable_features = bootstrap_results[bootstrap_results['cv'] < cv_threshold].copy()
    logger.info(f"变异系数小于{cv_threshold}的特征数量: {len(stable_features)}")
    
    # 按重要性排序
    stable_features = stable_features.sort_values('mean_importance', ascending=False)
    
    # 如果指定了top_n，则返回前top_n个特征
    if top_n is not None and top_n < len(stable_features):
        stable_features = stable_features.head(top_n)
        logger.info(f"选择的特征数量: {len(stable_features)}")
    
    return stable_features

def main():
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 加载数据
    df = load_data()
    
    # 准备特征
    X, y, feature_names = prepare_features(df)
    
    # 加载模型
    model = load_model()
    
    # 计算SHAP值
    explainer, shap_values, X_transformed = compute_shap_values(model, X, feature_names)
    
    # 绘制SHAP摘要图
    plot_shap_summary(shap_values, X_transformed, feature_names, 
                     os.path.join(OUTPUT_DIR, 'shap_summary.png'))
    
    # 绘制SHAP条形图
    plot_shap_bar(shap_values, feature_names, 
                 os.path.join(OUTPUT_DIR, 'shap_bar.png'))
    
    # 执行bootstrap分析
    bootstrap_results = bootstrap_feature_importance(
        model, X, y, feature_names, n_samples=NUM_BOOTSTRAP_SAMPLES)
    
    # 保存bootstrap结果
    bootstrap_results.to_csv(os.path.join(OUTPUT_DIR, 'bootstrap_results.csv'), index=False)
    logger.info(f"Bootstrap分析结果已保存到: {os.path.join(OUTPUT_DIR, 'bootstrap_results.csv')}")
    
    # 绘制bootstrap结果
    plot_bootstrap_results(bootstrap_results, 
                          os.path.join(OUTPUT_DIR, 'bootstrap_importance.png'))
    
    # 选择稳定且重要的特征
    stable_features = select_stable_features(bootstrap_results, cv_threshold=0.5, top_n=15)
    
    # 保存稳定特征列表
    stable_features.to_csv(os.path.join(OUTPUT_DIR, 'stable_features.csv'), index=False)
    logger.info(f"稳定特征结果已保存到: {os.path.join(OUTPUT_DIR, 'stable_features.csv')}")
    
    # 打印结果
    logger.info("\n=== 稳定且重要的特征 ===")
    logger.info(stable_features[['feature', 'mean_importance', 'cv']].to_string(index=False))

if __name__ == "__main__":
    main() 
