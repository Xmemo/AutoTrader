#!/usr/bin/env python3
"""
测试脚本，使用交叉验证评估逻辑回归模型的性能指标（精确率、召回率等）
"""
import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# 定义路径
MODEL_PATH = 'sol_monitor/models/optimized_logistic_regression_model.joblib'
FEATURES_PATH = 'sol_monitor/models/lr_features.joblib'
DATA_PATH = 'extracted_smart_money_data.csv'  # 假设在根目录下

# 定义常量
TARGET_COL = '盈利倍数'  # 目标列名
PROFITABLE_THRESHOLD = 2.0  # 盈利阈值
HIGH_PROFIT_THRESHOLD = 5.0  # 高盈利阈值
CV_FOLDS = 5  # 交叉验证折数
RANDOM_STATE = 42  # 随机种子

# 定义多项式特征生成函数
def generate_poly_features(df, base_feature_cols):
    """生成多项式特征"""
    result = {}
    for i, col in enumerate(base_feature_cols):
        result[f'poly_{i}'] = df[col]
    
    # 交互特征
    result['poly_3'] = df[base_feature_cols[0]] * df[base_feature_cols[1]]  # TSM * SB
    result['poly_4'] = df[base_feature_cols[0]] * df[base_feature_cols[2]]  # TSM * TBH
    result['poly_5'] = df[base_feature_cols[1]] * df[base_feature_cols[2]]  # SB * TBH
    
    return result

def clean_and_prepare_data(data_path):
    """加载、清洗和准备数据"""
    print(f"正在加载数据: {data_path}")
    try:
        df = pd.read_csv(data_path)
        print(f"数据加载成功，共 {df.shape[0]} 行, {df.shape[1]} 列")
        
        # 清洗数据
        df_cleaned = df.copy()
        
        # 处理百分比列
        for col in ['SB', 'Total_Blue_Heart_Percent1']:
            if col in df_cleaned.columns and df_cleaned[col].dtype == 'object':
                df_cleaned[col] = df_cleaned[col].str.replace('%', '').astype(float) / 100
        
        # 检查并转换目标列
        if TARGET_COL in df_cleaned.columns:
            if df_cleaned[TARGET_COL].dtype == 'object':
                df_cleaned[TARGET_COL] = df_cleaned[TARGET_COL].astype(str).str.rstrip(',')
                df_cleaned[TARGET_COL] = pd.to_numeric(df_cleaned[TARGET_COL], errors='coerce')
        
        # 创建目标变量 (盈利=1，亏损=0)
        df_cleaned['is_profitable'] = (df_cleaned[TARGET_COL] >= PROFITABLE_THRESHOLD).astype(int)
        
        # 标记高盈利
        df_cleaned['is_high_profit'] = (df_cleaned[TARGET_COL] >= HIGH_PROFIT_THRESHOLD).astype(int)
        
        # 删除含有缺失值的行
        required_cols = ['Total_Smart_Money', 'SB', 'Total_Blue_Heart_Percent1', TARGET_COL]
        df_cleaned = df_cleaned.dropna(subset=required_cols)
        
        print(f"数据清洗完成，剩余 {df_cleaned.shape[0]} 行")
        return df_cleaned
    except Exception as e:
        print(f"数据加载或处理时出错: {e}")
        return None

def prepare_features(df, feature_list):
    """
    根据特征列表准备模型输入特征
    """
    # 基本特征
    base_features = ['Total_Smart_Money', 'SB', 'Total_Blue_Heart_Percent1']
    
    # 准备特征字典
    features = {}
    
    # 平方特征
    features['TSM_squared'] = df['Total_Smart_Money'] ** 2
    features['SB_squared'] = df['SB'] ** 2
    features['BlueHeart_squared'] = df['Total_Blue_Heart_Percent1'] ** 2
    
    # 高盈利相关特征
    features['is_high_profit'] = df['is_high_profit']
    features['TSM_high_profit_ratio'] = df['Total_Smart_Money'] * (1 + df['is_high_profit'])
    features['BlueHeart_high_profit_ratio'] = df['Total_Blue_Heart_Percent1'] * (1 + df['is_high_profit'])
    
    # SB 比率特征
    epsilon = 1e-6  # 避免除零
    features['TSM_SB_high_profit_ratio'] = (df['Total_Smart_Money'] / (df['SB'] + epsilon)) * (1 + df['is_high_profit'])
    
    # 高盈利权重特征
    features['high_profit_weight'] = np.log1p(df[TARGET_COL]) * df['Total_Smart_Money']
    features['high_profit_blue_heart'] = np.log1p(df[TARGET_COL]) * df['Total_Blue_Heart_Percent1']
    
    # 添加多项式特征
    poly_features = generate_poly_features(df, base_features)
    features.update(poly_features)
    
    # 创建特征DataFrame，确保列顺序与模型训练时一致
    X = pd.DataFrame({col: features[col] for col in feature_list if col in features})
    
    # 检查是否所有需要的特征都存在
    missing_features = [col for col in feature_list if col not in X.columns]
    if missing_features:
        print(f"警告: 缺少特征 {missing_features}")
    
    return X

def evaluate_fold(model, X_test, y_test, fold_idx):
    """评估单个交叉验证折上的模型性能"""
    results = {}
    
    # 预测
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]  # 第二列为正类的概率
    
    # 计算指标
    results['accuracy'] = accuracy_score(y_test, y_pred)
    results['precision'] = precision_score(y_test, y_pred, zero_division=0)
    results['recall'] = recall_score(y_test, y_pred, zero_division=0)
    results['f1'] = f1_score(y_test, y_pred, zero_division=0)
    results['auc'] = roc_auc_score(y_test, y_proba)
    
    # 混淆矩阵
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    results['tn'] = tn
    results['fp'] = fp
    results['fn'] = fn
    results['tp'] = tp
    
    # 详细输出当前折的结果
    print(f"\n第 {fold_idx+1} 折结果:")
    print(f"准确率 (Accuracy): {results['accuracy']:.4f}")
    print(f"精确率 (Precision): {results['precision']:.4f}")
    print(f"召回率 (Recall): {results['recall']:.4f}")
    print(f"F1 分数: {results['f1']:.4f}")
    print(f"ROC曲线下面积 (AUC): {results['auc']:.4f}")
    
    print(f"混淆矩阵:")
    print(f"[[{tn}, {fp}],")
    print(f" [{fn}, {tp}]]")
    
    return results

def main():
    """主函数"""
    print("开始使用交叉验证评估逻辑回归模型性能...")
    
    # 1. 加载特征列表
    if not os.path.exists(FEATURES_PATH):
        print(f"错误: 特征列表文件不存在: {FEATURES_PATH}")
        return
    
    feature_list = joblib.load(FEATURES_PATH)
    print(f"已加载特征列表: {feature_list}")
    
    # 2. 加载模型
    if not os.path.exists(MODEL_PATH):
        print(f"错误: 模型文件不存在: {MODEL_PATH}")
        return
    
    model = joblib.load(MODEL_PATH)
    print(f"已加载模型: {type(model)}")
    
    # 3. 加载和准备数据
    if not os.path.exists(DATA_PATH):
        print(f"错误: 数据文件不存在: {DATA_PATH}")
        return
    
    df = clean_and_prepare_data(DATA_PATH)
    if df is None:
        return
    
    # 4. 准备特征和目标变量
    X_all = prepare_features(df, feature_list)
    y_all = df['is_profitable']
    
    print(f"目标变量分布: \n{y_all.value_counts(normalize=True)}")
    
    # 5. 执行交叉验证
    print(f"\n执行 {CV_FOLDS} 折交叉验证...")
    
    # 使用分层交叉验证以保持各折中类别比例相似
    kf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    
    # 存储所有折的评估结果
    all_metrics = []
    
    # 计算每个折的指标
    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X_all, y_all)):
        X_test_fold = X_all.iloc[test_idx]
        y_test_fold = y_all.iloc[test_idx]
        
        print(f"\n评估第 {fold_idx+1}/{CV_FOLDS} 折 (测试集大小: {len(test_idx)})")
        
        # 评估这个折上的模型性能
        fold_results = evaluate_fold(model, X_test_fold, y_test_fold, fold_idx)
        all_metrics.append(fold_results)
    
    # 6. 计算平均指标
    print("\n=== 交叉验证平均性能指标 ===")
    
    # 初始化指标总和
    metrics_sum = {
        'accuracy': 0, 'precision': 0, 'recall': 0, 'f1': 0, 'auc': 0,
        'tn': 0, 'fp': 0, 'fn': 0, 'tp': 0
    }
    
    # 累加所有折的指标
    for fold_metrics in all_metrics:
        for metric, value in fold_metrics.items():
            metrics_sum[metric] += value
    
    # 计算平均值
    avg_metrics = {metric: value/CV_FOLDS for metric, value in metrics_sum.items()}
    
    # 输出平均指标
    print(f"平均准确率 (Accuracy): {avg_metrics['accuracy']:.4f}")
    print(f"平均精确率 (Precision): {avg_metrics['precision']:.4f}")
    print(f"平均召回率 (Recall): {avg_metrics['recall']:.4f}")
    print(f"平均F1分数: {avg_metrics['f1']:.4f}")
    print(f"平均ROC曲线下面积 (AUC): {avg_metrics['auc']:.4f}")
    
    # 平均混淆矩阵
    print(f"\n平均混淆矩阵:")
    print(f"[[{avg_metrics['tn']:.1f}, {avg_metrics['fp']:.1f}],")
    print(f" [{avg_metrics['fn']:.1f}, {avg_metrics['tp']:.1f}]]")
    
    # 7. 标准差（衡量稳定性）
    print("\n=== 指标稳定性（标准差）===")
    
    # 计算标准差
    std_metrics = {
        'accuracy': np.std([m['accuracy'] for m in all_metrics]),
        'precision': np.std([m['precision'] for m in all_metrics]),
        'recall': np.std([m['recall'] for m in all_metrics]),
        'f1': np.std([m['f1'] for m in all_metrics]),
        'auc': np.std([m['auc'] for m in all_metrics])
    }
    
    # 输出标准差
    print(f"准确率标准差: {std_metrics['accuracy']:.4f}")
    print(f"精确率标准差: {std_metrics['precision']:.4f}")
    print(f"召回率标准差: {std_metrics['recall']:.4f}")
    print(f"F1分数标准差: {std_metrics['f1']:.4f}")
    print(f"AUC标准差: {std_metrics['auc']:.4f}")
    
    print("\n交叉验证评估完成。")

if __name__ == "__main__":
    main() 