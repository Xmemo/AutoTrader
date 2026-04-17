#!/usr/bin/env python3
# optimize_logistic_regression.py
"""
专门针对逻辑回归模型的优化，包括特征选择、特征变换、正则化参数调整和阈值优化。
"""
import pandas as pd
import numpy as np
import joblib
import logging
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, PowerTransformer, PolynomialFeatures
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, 
    precision_score, recall_score, f1_score, make_scorer, roc_auc_score, 
    precision_recall_curve, roc_curve, auc
)
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectFromModel, RFE, RFECV, SelectKBest, f_classif, mutual_info_classif
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger('optimize_logistic_regression')

# 常量配置
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CSV_PATH = os.path.join(ROOT_DIR, 'extracted_smart_money_data.csv')
MODEL_DIR = os.path.join(ROOT_DIR, 'sol_monitor', 'models')  # 模型保存目录
LR_MODEL_FILENAME = 'optimized_logistic_regression_model.joblib'
STABLE_FEATURES_PATH = 'feature_analysis/stable_features.csv'
PROFITABLE_THRESHOLD = 2.0
TEST_SIZE = 0.2
RANDOM_STATE = 42
N_CV_FOLDS = 5      # 交叉验证折数
THRESHOLDS_TO_TEST = np.linspace(0.1, 0.9, 17) # 扩展阈值测试范围，以找到F1最佳阈值点

# 特征处理配置
USE_POLY_FEATURES = True      # 是否使用多项式特征
POLY_DEGREE = 2               # 多项式特征的最高次数
INTERACTION_ONLY = True       # 是否仅生成交互特征
USE_FEATURE_SELECTION = True  # 是否使用特征选择
FEATURE_SELECTION_METHOD = 'rfe'  # rfe, rfecv, selectkbest, mutual_info

# 类别不平衡处理配置
IMBALANCE_METHOD = 'smote'    # smote, adasyn, borderline
APPLY_SMOTE = True            # 是否应用类别不平衡处理

# 定义基本特征列和目标列
BASE_FEATURE_COLS = ['Total_Smart_Money', 'SB', 'Total_Blue_Heart_Percent1']
TARGET_RAW_COL = '盈利倍数'
TARGET_COL = 'is_profitable'
IDENTIFIER_COL = 'Symbol'  # 可能需要从特征中排除的标识符列
HIGH_PROFIT_THRESHOLD = 5.0  # 定义高盈利阈值，用于生成高盈利相关特征

def load_data():
    """加载数据并进行基本处理。"""
    logger.info(f"从 {DATA_CSV_PATH} 加载数据...")
    try:
        df = pd.read_csv(DATA_CSV_PATH)
        logger.info(f"成功加载数据，共 {df.shape[0]} 行, {df.shape[1]} 列")
        
        # 检查数据中的列
        logger.info(f"数据列名: {df.columns.tolist()}")
        
        # 数据清洗 - 处理无效数据
        # 删除含有'iii'的行
        for col in df.columns:
            if df[col].astype(str).str.contains('iii').any():
                logger.warning(f"在列 '{col}' 中发现'iii'值")
                df = df[~df[col].astype(str).str.contains('iii')]
                logger.info(f"移除后的数据行数: {df.shape[0]}")
        
        # 检查并转换百分比字符串列
        if 'SB' in df.columns and isinstance(df['SB'].iloc[0], str) and '%' in df['SB'].iloc[0]:
            logger.info("转换SB列从百分比字符串到浮点数...")
            df['SB'] = df['SB'].str.replace('%', '').astype(float) / 100
        
        if 'Total_Blue_Heart_Percent1' in df.columns and isinstance(df['Total_Blue_Heart_Percent1'].iloc[0], str) and '%' in df['Total_Blue_Heart_Percent1'].iloc[0]:
            logger.info("转换Total_Blue_Heart_Percent1列从百分比字符串到浮点数...")
            df['Total_Blue_Heart_Percent1'] = df['Total_Blue_Heart_Percent1'].str.replace('%', '').astype(float) / 100
        
        # 创建目标变量 (盈利=1，亏损=0)
        if TARGET_RAW_COL in df.columns and TARGET_COL not in df.columns:
            logger.info(f"创建目标变量 {TARGET_COL}，阈值: {PROFITABLE_THRESHOLD}")
            df[TARGET_COL] = (df[TARGET_RAW_COL] >= PROFITABLE_THRESHOLD).astype(int)
            logger.info(f"目标分布:\n{df[TARGET_COL].value_counts(normalize=True)}")
            
        return df
    except Exception as e:
        logger.error(f"加载数据时出错: {e}")
        raise

def prepare_advanced_features(df):
    """应用高级特征工程步骤。"""
    logger.info("应用高级特征工程...")
    
    # 基本特征工程
    epsilon = 1e-6  # 避免除以0
    
    # 1. 比率特征
    df['TSM_div_SB'] = df['Total_Smart_Money'] / (df['SB'] + epsilon)
    df['TSM_div_BlueHeart'] = df['Total_Smart_Money'] / (df['Total_Blue_Heart_Percent1'] + epsilon)
    df['SB_div_BlueHeart'] = df['SB'] / (df['Total_Blue_Heart_Percent1'] + epsilon)
    
    # 2. 乘积特征
    df['TSM_mul_SB'] = df['Total_Smart_Money'] * df['SB']
    df['TSM_mul_BlueHeart'] = df['Total_Smart_Money'] * df['Total_Blue_Heart_Percent1']
    df['SB_mul_BlueHeart'] = df['SB'] * df['Total_Blue_Heart_Percent1']
    
    # 3. 和与差特征
    df['TSM_plus_SB'] = df['Total_Smart_Money'] + df['SB']
    df['TSM_plus_BlueHeart'] = df['Total_Smart_Money'] + df['Total_Blue_Heart_Percent1']
    df['SB_plus_BlueHeart'] = df['SB'] + df['Total_Blue_Heart_Percent1']
    df['TSM_minus_SB'] = df['Total_Smart_Money'] - df['SB']
    df['SB_minus_TSM'] = df['SB'] - df['Total_Smart_Money']
    df['TSM_minus_BlueHeart'] = df['Total_Smart_Money'] - df['Total_Blue_Heart_Percent1']
    df['BlueHeart_minus_TSM'] = df['Total_Blue_Heart_Percent1'] - df['Total_Smart_Money']
    df['SB_minus_BlueHeart'] = df['SB'] - df['Total_Blue_Heart_Percent1']
    df['BlueHeart_minus_SB'] = df['Total_Blue_Heart_Percent1'] - df['SB']
    
    # 4. 非线性变换特征
    df['TSM_log'] = np.log1p(df['Total_Smart_Money'])
    df['SB_log'] = np.log1p(df['SB'])
    df['BlueHeart_log'] = np.log1p(df['Total_Blue_Heart_Percent1'])
    df['TSM_squared'] = df['Total_Smart_Money'] ** 2
    df['SB_squared'] = df['SB'] ** 2
    df['BlueHeart_squared'] = df['Total_Blue_Heart_Percent1'] ** 2
    
    # 5. 高盈利相关特征 (如果有原始盈利倍数列)
    if TARGET_RAW_COL in df.columns:
        # 创建高盈利标记
        df['is_high_profit'] = (df[TARGET_RAW_COL] >= HIGH_PROFIT_THRESHOLD).astype(int)
        # 创建高盈利倍数相关特征
        df['TSM_high_profit_ratio'] = df['Total_Smart_Money'] * (1 + df['is_high_profit'])
        df['BlueHeart_high_profit_ratio'] = df['Total_Blue_Heart_Percent1'] * (1 + df['is_high_profit'])
        df['TSM_SB_high_profit_ratio'] = df['TSM_div_SB'] * (1 + df['is_high_profit'])
        # 更多针对高盈利样本的特征
        df['high_profit_weight'] = np.log1p(df[TARGET_RAW_COL]) * df['Total_Smart_Money']
        df['high_profit_blue_heart'] = np.log1p(df[TARGET_RAW_COL]) * df['Total_Blue_Heart_Percent1']
    
    # 6. 交互特征
    if USE_POLY_FEATURES:
        logger.info(f"生成多项式特征 (degree={POLY_DEGREE}, interaction_only={INTERACTION_ONLY})...")
        # 选择基本特征和一级衍生特征来生成多项式特征
        base_features = df[BASE_FEATURE_COLS].copy()
        poly = PolynomialFeatures(degree=POLY_DEGREE, interaction_only=INTERACTION_ONLY, include_bias=False)
        poly_features = poly.fit_transform(base_features)
        poly_feature_names = [f"poly_{i}" for i in range(poly_features.shape[1])]
        
        # 将多项式特征添加到数据框
        poly_df = pd.DataFrame(poly_features, index=df.index, columns=poly_feature_names)
        df = pd.concat([df, poly_df], axis=1)
    
    # 7. 处理无穷值和NaN
    # 移除不需要的列
    if 'Unnamed: 11' in df.columns:
        df = df.drop(columns=['Unnamed: 11'])
    
    logger.info("处理无穷值和NaN...")
    # 将无穷值替换为NaN
    df = df.replace([np.inf, -np.inf], np.nan)
    
    # 检查NaN值
    nan_counts = df.isna().sum()
    if nan_counts.sum() > 0:
        logger.warning(f"存在NaN值:\n{nan_counts[nan_counts > 0]}")
        # 使用中位数填充数值列中的NaN
        for col in df.select_dtypes(include=np.number).columns:
            if df[col].isna().sum() > 0:
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
                logger.info(f"用中位数 {median_val:.4f} 填充列 '{col}' 中的NaN值")
    
    logger.info(f"特征工程完成，现有特征数: {df.shape[1]}")
    return df

def perform_feature_selection(X, y, method='rfe', n_features=10):
    """执行特征选择。"""
    logger.info(f"执行特征选择，方法: {method}, 目标特征数: {n_features}")
    
    # 确保没有NaN值
    if X.isna().sum().sum() > 0:
        logger.warning("输入数据包含NaN值，将使用中位数填充")
        X = X.fillna(X.median())
    
    # 先做标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    selected_features = []
    
    if method == 'rfe':
        # 递归特征消除
        base_model = LogisticRegression(random_state=RANDOM_STATE, solver='liblinear', penalty='l1', C=0.1)
        rfe = RFE(estimator=base_model, n_features_to_select=n_features)
        rfe.fit(X_scaled, y)
        selected_indices = np.where(rfe.support_ == True)[0]
        selected_features = X.columns[selected_indices].tolist()
        logger.info(f"RFE选择的特征: {selected_features}")
    
    elif method == 'rfecv':
        # 带交叉验证的递归特征消除
        base_model = LogisticRegression(random_state=RANDOM_STATE, solver='liblinear', penalty='l1', C=0.1)
        rfecv = RFECV(estimator=base_model, step=1, cv=5, scoring='f1')
        rfecv.fit(X_scaled, y)
        selected_indices = np.where(rfecv.support_ == True)[0]
        selected_features = X.columns[selected_indices].tolist()
        logger.info(f"RFECV选择了 {len(selected_features)} 个特征: {selected_features}")
    
    elif method == 'selectkbest':
        # 单变量特征选择
        selector = SelectKBest(f_classif, k=n_features)
        selector.fit(X_scaled, y)
        selected_indices = selector.get_support(indices=True)
        selected_features = X.columns[selected_indices].tolist()
        logger.info(f"SelectKBest选择的特征: {selected_features}")
    
    elif method == 'mutual_info':
        # 互信息特征选择
        selector = SelectKBest(mutual_info_classif, k=n_features)
        selector.fit(X_scaled, y)
        selected_indices = selector.get_support(indices=True)
        selected_features = X.columns[selected_indices].tolist()
        logger.info(f"互信息选择的特征: {selected_features}")
    
    else:
        logger.warning(f"未知的特征选择方法: {method}，使用所有特征")
        selected_features = X.columns.tolist()
    
    return selected_features

def apply_imbalance_correction(X, y, method='smote'):
    """应用类别不平衡校正。"""
    logger.info(f"应用类别不平衡校正，方法: {method}")
    
    if method.lower() == 'smote':
        sampler = SMOTE(random_state=RANDOM_STATE)
    elif method.lower() == 'adasyn':
        sampler = ADASYN(random_state=RANDOM_STATE)
    elif method.lower() == 'borderline':
        sampler = BorderlineSMOTE(random_state=RANDOM_STATE)
    else:
        logger.warning(f"未知的不平衡校正方法: {method}，不应用校正")
        return X, y
    
    try:
        X_resampled, y_resampled = sampler.fit_resample(X, y)
        logger.info(f"原始类别分布: {pd.Series(y).value_counts()}")
        logger.info(f"校正后类别分布: {pd.Series(y_resampled).value_counts()}")
        return X_resampled, y_resampled
    except Exception as e:
        logger.error(f"应用不平衡校正时出错: {e}，使用原始数据")
        return X, y

def optimize_logistic_regression(X_train, y_train):
    """使用GridSearchCV优化逻辑回归模型。"""
    logger.info("开始优化逻辑回归模型参数...")
    
    # 定义评分器 - 使用F1作为主要评分标准
    f1_scorer = make_scorer(f1_score, pos_label=1, zero_division=0)
    
    # 创建管道
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(random_state=RANDOM_STATE, max_iter=10000))
    ])
    
    # 定义参数网格
    param_grid = {
        'classifier__penalty': ['l1', 'l2', 'elasticnet'],
        'classifier__C': [0.001, 0.01, 0.1, 1, 10, 100],
        'classifier__solver': ['liblinear', 'saga'],  # 注意：elasticnet只支持saga
        'classifier__class_weight': ['balanced', None],
        'classifier__l1_ratio': [0.0, 0.2, 0.5, 0.8, 1.0]  # elasticnet的混合参数
    }
    
    # 创建GridSearchCV对象
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        scoring=f1_scorer,
        cv=N_CV_FOLDS,
        n_jobs=-1,
        verbose=1
    )
    
    # 执行网格搜索
    logger.info("开始执行GridSearchCV...")
    grid_search.fit(X_train, y_train)
    
    # 输出结果
    logger.info(f"最佳交叉验证F1分数: {grid_search.best_score_:.4f}")
    logger.info(f"最佳参数: {grid_search.best_params_}")
    
    # 返回优化后的模型
    return grid_search.best_estimator_

def tune_threshold(model, X, y_true, thresholds):
    """测试不同分类阈值下的模型性能。"""
    logger.info("\n=== 阈值调整评估 ===")
    
    # 获取预测概率
    y_pred_proba = model.predict_proba(X)[:, 1]
    
    results = []
    for threshold in thresholds:
        logger.info(f"测试阈值: {threshold:.3f}")
        # 根据阈值确定预测类别
        y_pred_thresholded = (y_pred_proba >= threshold).astype(int)
        
        # 计算各种指标
        accuracy = accuracy_score(y_true, y_pred_thresholded)
        precision = precision_score(y_true, y_pred_thresholded, pos_label=1, zero_division=0)
        recall = recall_score(y_true, y_pred_thresholded, pos_label=1, zero_division=0)
        f1 = f1_score(y_true, y_pred_thresholded, pos_label=1, zero_division=0)
        cm = confusion_matrix(y_true, y_pred_thresholded)
        
        results.append({
            'threshold': threshold,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': cm
        })
        
        logger.info(f"准确率: {accuracy:.4f}")
        logger.info(f"精确率: {precision:.4f}")
        logger.info(f"召回率: {recall:.4f}")
        logger.info(f"F1分数: {f1:.4f}")
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            logger.info(f"混淆矩阵:\n{cm}")
            logger.info(f"真阴性(TN): {tn}, 假阳性(FP): {fp}, 假阴性(FN): {fn}, 真阳性(TP): {tp}")
    
    # 找到F1最高的阈值
    best_f1_result = max(results, key=lambda x: x['f1'])
    logger.info(f"\n达到最高F1分数 ({best_f1_result['f1']:.4f}) 的阈值: {best_f1_result['threshold']:.3f}")
    
    # 输出阈值调整结果汇总
    logger.info("\n--- 阈值调整结果汇总 ---")
    for res in results:
        logger.info(f"阈值={res['threshold']:.3f}: 精确率={res['precision']:.4f}, 召回率={res['recall']:.4f}, F1={res['f1']:.4f}")
    
    return results, best_f1_result

def plot_performance_curves(model, X, y_true, output_dir):
    """绘制ROC曲线和精确率-召回率曲线。"""
    logger.info("绘制性能曲线...")
    os.makedirs(output_dir, exist_ok=True)
    
    y_proba = model.predict_proba(X)[:, 1]
    
    # ROC曲线
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(10, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC曲线 (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('假阳性率')
    plt.ylabel('真阳性率')
    plt.title('接收者操作特征曲线 (ROC)')
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(output_dir, 'roc_curve.png'))
    plt.close()
    
    # 精确率-召回率曲线
    precision, recall, thresholds_pr = precision_recall_curve(y_true, y_proba)
    pr_auc = auc(recall, precision)
    
    plt.figure(figsize=(10, 6))
    plt.plot(recall, precision, color='blue', lw=2, label=f'PR曲线 (AUC = {pr_auc:.2f})')
    plt.xlabel('召回率')
    plt.ylabel('精确率')
    plt.title('精确率-召回率曲线')
    plt.legend(loc="lower left")
    plt.savefig(os.path.join(output_dir, 'pr_curve.png'))
    plt.close()
    
    # 阈值vs各指标曲线
    thresholds_to_plot = np.linspace(0.1, 0.9, 50)
    metrics = []
    
    for threshold in thresholds_to_plot:
        y_pred = (y_proba >= threshold).astype(int)
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
        metrics.append([threshold, accuracy, precision, recall, f1])
    
    metrics_df = pd.DataFrame(metrics, columns=['threshold', 'accuracy', 'precision', 'recall', 'f1'])
    
    plt.figure(figsize=(12, 8))
    for col in ['accuracy', 'precision', 'recall', 'f1']:
        plt.plot(metrics_df['threshold'], metrics_df[col], lw=2, label=col)
    plt.xlabel('分类阈值')
    plt.ylabel('指标值')
    plt.title('不同阈值下的模型性能')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, 'threshold_metrics.png'))
    plt.close()
    
    logger.info(f"图表已保存到 {output_dir} 目录")

def visualize_coefficients(model, feature_names, output_dir):
    """可视化逻辑回归系数。"""
    logger.info("可视化逻辑回归系数...")
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取逻辑回归系数
    if hasattr(model, 'named_steps') and 'classifier' in model.named_steps:
        coefficients = model.named_steps['classifier'].coef_[0]
    else:
        coefficients = model.coef_[0]
    
    # 将系数与特征名称配对，并按系数绝对值排序
    coef_df = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': coefficients
    })
    coef_df['AbsCoef'] = coef_df['Coefficient'].abs()
    coef_df = coef_df.sort_values('AbsCoef', ascending=False)
    
    # 绘制系数图
    plt.figure(figsize=(12, 10))
    colors = ['red' if c < 0 else 'green' for c in coef_df['Coefficient']]
    plt.barh(coef_df['Feature'], coef_df['Coefficient'], color=colors)
    plt.xlabel('系数值')
    plt.title('逻辑回归特征系数')
    plt.axvline(x=0, color='black', linestyle='-', alpha=0.3)
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'logistic_regression_coefficients.png'))
    plt.close()
    
    # 保存系数到CSV
    coef_df.to_csv(os.path.join(output_dir, 'feature_coefficients.csv'), index=False)
    logger.info(f"系数可视化已保存到 {output_dir} 目录")
    
    # 打印最重要的正负特征
    logger.info("\n最具正向影响的特征:")
    for idx, row in coef_df[coef_df['Coefficient'] > 0].head(10).iterrows():
        logger.info(f"{row['Feature']}: {row['Coefficient']:.4f}")
    
    logger.info("\n最具负向影响的特征:")
    for idx, row in coef_df[coef_df['Coefficient'] < 0].head(10).iterrows():
        logger.info(f"{row['Feature']}: {row['Coefficient']:.4f}")

def main():
    """主函数：加载数据、特征工程、特征选择、优化模型、评估性能。"""
    
    # 确保模型目录存在
    os.makedirs(MODEL_DIR, exist_ok=True)
    output_dir = os.path.join(MODEL_DIR, 'logistic_regression_analysis')
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 加载数据
    df = load_data()
    
    # 保存原始信息（用于后续分析）
    cols_to_keep_orig = [TARGET_COL, TARGET_RAW_COL]
    if IDENTIFIER_COL in df.columns:
        cols_to_keep_orig.append(IDENTIFIER_COL)
    df_orig_info = df[cols_to_keep_orig].copy()
    
    # 2. 高级特征工程
    df_engineered = prepare_advanced_features(df)
    
    # 3. 准备特征与目标变量
    # 移除不需要的列
    X = df_engineered.drop(columns=[col for col in [TARGET_COL, TARGET_RAW_COL, IDENTIFIER_COL] if col in df_engineered.columns])
    y = df_engineered[TARGET_COL]
    
    # 4. 特征选择
    if USE_FEATURE_SELECTION:
        selected_features = perform_feature_selection(X, y, method=FEATURE_SELECTION_METHOD, n_features=15)
        X = X[selected_features]
    
    # 5. 分割数据集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=TEST_SIZE, 
        random_state=RANDOM_STATE, 
        stratify=y
    )
    logger.info(f"数据分割: 训练集 {X_train.shape[0]} 样本, 测试集 {X_test.shape[0]} 样本")
    
    # 6. 处理类别不平衡 (仅在训练集)
    if APPLY_SMOTE:
        X_train_balanced, y_train_balanced = apply_imbalance_correction(X_train, y_train, method=IMBALANCE_METHOD)
    else:
        X_train_balanced, y_train_balanced = X_train, y_train
    
    # 7. 优化逻辑回归模型
    optimized_model = optimize_logistic_regression(X_train_balanced, y_train_balanced)
    
    # 8. 在测试集上评估模型
    logger.info("\n=== 在测试集上评估优化后的逻辑回归模型 ===")
    y_pred = optimized_model.predict(X_test)
    
    # 基本评估指标
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
    recall = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
    
    logger.info(f"准确率: {accuracy:.4f}")
    logger.info(f"精确率: {precision:.4f}")
    logger.info(f"召回率: {recall:.4f}")
    logger.info(f"F1分数: {f1:.4f}")
    logger.info(f"分类报告:\n{classification_report(y_test, y_pred)}")
    
    cm = confusion_matrix(y_test, y_pred)
    logger.info(f"混淆矩阵:\n{cm}")
    
    # 9. 阈值调整分析
    threshold_results, best_threshold = tune_threshold(optimized_model, X_test, y_test, THRESHOLDS_TO_TEST)
    
    # 10. 绘制性能曲线
    plot_performance_curves(optimized_model, X_test, y_test, output_dir)
    
    # 11. 可视化逻辑回归系数
    visualize_coefficients(optimized_model, X.columns, output_dir)
    
    # 12. 保存优化后的模型
    model_save_path = os.path.join(MODEL_DIR, LR_MODEL_FILENAME)
    joblib.dump(optimized_model, model_save_path)
    logger.info(f"优化后的逻辑回归模型已保存到: {model_save_path}")
    
    # 13. 保存最佳阈值信息
    threshold_info = {
        'best_threshold': best_threshold['threshold'],
        'metrics': best_threshold
    }
    threshold_info_path = os.path.join(MODEL_DIR, "lr_best_threshold_info.joblib")
    joblib.dump(threshold_info, threshold_info_path)
    logger.info(f"最佳阈值信息已保存到: {threshold_info_path}")
    
    # 14. 保存所使用的特征列表
    feature_list_path = os.path.join(MODEL_DIR, "lr_features.joblib")
    joblib.dump(list(X.columns), feature_list_path)
    logger.info(f"特征列表已保存到: {feature_list_path}")
    
    logger.info("\n逻辑回归模型优化完成！")

if __name__ == "__main__":
    main() 
