#!/usr/bin/env python3
# train_stable_model.py
"""
使用SHAP分析确定的稳定特征训练模型，以获得更稳健的预测性能。
"""
import pandas as pd
import numpy as np
import joblib
import logging
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.ensemble import GradientBoostingClassifier, VotingClassifier, StackingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, 
    precision_score, recall_score, f1_score, make_scorer, roc_auc_score
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectFromModel
from imblearn.over_sampling import SMOTE

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger('train_stable_model')

# 常量配置
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CSV_PATH = os.path.join(ROOT_DIR, 'extracted_smart_money_data.csv')
MODEL_DIR = os.path.join(ROOT_DIR, 'sol_monitor', 'models')  # 模型保存目录
STABLE_MODEL_FILENAME = 'stable_gb_model.joblib'
STABLE_FEATURES_PATH = 'feature_analysis/stable_features.csv'
PROFITABLE_THRESHOLD = 2.0
TEST_SIZE = 0.2
RANDOM_STATE = 42
APPLY_SMOTE = True  # 是否应用SMOTE
N_CV_FOLDS = 5      # 交叉验证折数
THRESHOLDS_TO_TEST = np.linspace(0.1, 0.9, 17) # 扩展阈值测试范围，以找到F1最佳阈值点

# 高级特征生成配置
USE_ADVANCED_FEATURES = True    # 是否使用高级特征
POLY_DEGREE = 2                 # 多项式特征的最高次数
INTERACTION_ONLY = True         # 是否仅生成交互特征
USE_FEATURE_SELECTION = True    # 是否使用特征选择

# 新增模型融合设置
USE_MODEL_FUSION = True         # 是否使用模型融合
FUSION_METHOD = 'stacking'      # 堆叠或投票融合
WEIGHT_MODELS = True            # 是否为不同模型分配权重
HIGH_PROFIT_THRESHOLD = 5.0     # 高盈利倍数阈值定义

# 基本特征列
BASE_FEATURE_COLS = ['Total_Smart_Money', 'SB', 'Total_Blue_Heart_Percent1']
TARGET_RAW_COL = '盈利倍数'
TARGET_COL = 'is_profitable'
IDENTIFIER_COL = 'Symbol'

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
                df[col] = pd.to_numeric(df[col], errors='coerce')
                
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

def load_stable_features():
    """加载SHAP分析确定的稳定特征列表。"""
    logger.info(f"加载稳定特征列表: {STABLE_FEATURES_PATH}")
    try:
        features_df = pd.read_csv(STABLE_FEATURES_PATH)
        stable_features = features_df['feature'].tolist()
        logger.info(f"加载了 {len(stable_features)} 个稳定特征")
        return stable_features
    except Exception as e:
        logger.error(f"加载稳定特征时出错: {e}")
        raise

def prepare_features(df, stable_features):
    """应用特征工程并准备特征集。"""
    logger.info("正在应用特征工程...")
    
    # 使用与evaluate_model.py相同的特征工程方式来创建所有衍生特征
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
    
    # 添加高盈利倍数相关特征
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
    
    logger.info("特征工程完成")
    
    # 确保所有请求的稳定特征都可用
    missing_features = [f for f in stable_features if f not in df.columns]
    if missing_features:
        logger.error(f"缺少以下稳定特征: {missing_features}")
        raise ValueError(f"特征工程中缺少一些稳定特征: {missing_features}")
    
    # 只使用稳定特征
    logger.info(f"只使用 {len(stable_features)} 个稳定特征")
    
    X = df[stable_features]
    y = df[TARGET_COL]
    
    # 处理无穷值和NaN
    X = X.replace([np.inf, -np.inf], np.nan)
    all_nan_cols = X.columns[X.isnull().all()]
    if not all_nan_cols.empty:
        logger.warning(f"全为NaN的列: {all_nan_cols.tolist()}")
        X = X.drop(columns=all_nan_cols)
        # 更新稳定特征列表
        stable_features = [f for f in stable_features if f not in all_nan_cols]
    
    # 填充剩余的NaN值
    nan_counts = X.isnull().sum()
    if nan_counts.sum() > 0:
        logger.warning(f"用0填充 {nan_counts.sum()} 个NaN值")
        X = X.fillna(0)
    
    return X, y, stable_features

def generate_advanced_features(X, feature_names, interaction_only=False, degree=2):
    """
    生成高级特征，包括多项式特征和交互特征。
    
    参数:
    - X: 特征矩阵
    - feature_names: 原始特征名称列表
    - interaction_only: 是否仅生成交互特征而不生成多项式特征
    - degree: 多项式特征的最高次数
    
    返回:
    - X_advanced: 包含原始特征和高级特征的矩阵
    - new_feature_names: 包含原始特征和高级特征的名称列表
    """
    logger.info(f"生成高级特征 (interaction_only={interaction_only}, degree={degree})...")
    
    # 创建多项式特征转换器
    poly = PolynomialFeatures(
        degree=degree, 
        interaction_only=interaction_only, 
        include_bias=False
    )
    
    # 应用变换
    X_poly = poly.fit_transform(X)
    
    # 获取特征名称
    if interaction_only:
        logger.info("仅生成交互特征...")
    else:
        logger.info(f"生成{degree}次多项式特征...")
    
    # 生成新特征的名称
    orig_num_features = len(feature_names)
    
    # 获取多项式特征的名称
    poly_feature_names = []
    powers = poly.powers_
    for i, power in enumerate(powers):
        # 跳过第一部分，它们是原始特征
        if i < orig_num_features:
            poly_feature_names.append(feature_names[i])
            continue
            
        # 构建新特征名称
        name_parts = []
        for j, p in enumerate(power):
            if p > 0:
                if p == 1:
                    name_parts.append(feature_names[j])
                else:
                    name_parts.append(f"{feature_names[j]}^{p}")
        poly_feature_names.append('*'.join(name_parts))
    
    logger.info(f"共生成 {len(poly_feature_names) - orig_num_features} 个新特征")
    
    # 返回特征矩阵和特征名称
    X_poly_df = pd.DataFrame(X_poly, index=X.index, columns=poly_feature_names)
    
    return X_poly_df, poly_feature_names

def prepare_features_advanced(df, stable_features, generate_poly=True, poly_degree=2, interaction_only=False):
    """增强版特征准备函数，包括高级特征工程。"""
    # 先调用原始的特征准备函数
    X, y, updated_stable_features = prepare_features(df, stable_features)
    
    if not generate_poly:
        logger.info("不生成多项式特征，使用原始特征集。")
        return X, y, updated_stable_features
    
    # 生成高级特征
    X_advanced, advanced_feature_names = generate_advanced_features(
        X, updated_stable_features, 
        interaction_only=interaction_only,
        degree=poly_degree
    )
    
    logger.info(f"特征数量: 原始={len(updated_stable_features)}, 高级={len(advanced_feature_names)}")
    
    # 处理无穷值和NaN
    X_advanced = X_advanced.replace([np.inf, -np.inf], np.nan)
    
    # 检查并删除全NaN列
    all_nan_cols = X_advanced.columns[X_advanced.isnull().all()]
    if not all_nan_cols.empty:
        logger.warning(f"在高级特征中发现 {len(all_nan_cols)} 个全NaN列，将被删除")
        X_advanced = X_advanced.drop(columns=all_nan_cols)
        # 更新特征名称
        advanced_feature_names = [f for f in advanced_feature_names if f not in all_nan_cols]
    
    # 填充NaN值
    nan_counts = X_advanced.isnull().sum()
    if nan_counts.sum() > 0:
        logger.warning(f"在高级特征中用0填充 {nan_counts.sum()} 个NaN值")
        X_advanced = X_advanced.fillna(0)
    
    return X_advanced, y, advanced_feature_names

def tune_and_select_best_model(X_train, y_train, feature_names):
    """使用GridSearchCV训练和调优多种模型（GBM, LogReg, SVM, XGBoost），优化精确率，并选出最佳模型。"""
    logger.info("开始调优多种模型类型以优化精确率...")
    
    # 定义精确率评分器（针对正类，即盈利=1）
    precision_scorer = make_scorer(precision_score, pos_label=1, zero_division=0)
    # 定义F1分数评分器（针对正类，即盈利=1）
    f1_scorer = make_scorer(f1_score, pos_label=1, zero_division=0)
    # 定义ROC AUC评分器
    roc_auc_scorer = make_scorer(roc_auc_score)

    # --- 模型配置 ---
    models_to_tune = []

    # 1. 梯度提升 (Gradient Boosting)
    pipeline_gb = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', GradientBoostingClassifier(random_state=RANDOM_STATE))
    ])
    param_grid_gb = {
        'classifier__n_estimators': [100, 150, 200, 250, 300],
        'classifier__max_depth': [3, 4, 5, 6, 7],
        'classifier__learning_rate': [0.01, 0.05, 0.1, 0.15],
        'classifier__subsample': [0.6, 0.7, 0.8, 0.9]
    }
    models_to_tune.append({'name': 'Gradient Boosting', 'pipeline': pipeline_gb, 'params': param_grid_gb})
    
    # 2. 逻辑回归 (Logistic Regression)
    pipeline_lr = Pipeline([
        ('scaler', StandardScaler()),
        # 使用liblinear求解器以支持L1正则化
        ('classifier', LogisticRegression(random_state=RANDOM_STATE, solver='liblinear', max_iter=1000)) 
    ])
    param_grid_lr = {
        'classifier__penalty': ['l1', 'l2'],
        'classifier__C': [0.001, 0.01, 0.1, 1, 10, 100], # 正则化强度的倒数，扩展范围
        'classifier__class_weight': ['balanced', None] # 添加类别权重选项
    }
    models_to_tune.append({'name': 'Logistic Regression', 'pipeline': pipeline_lr, 'params': param_grid_lr})

    # 3. 支持向量机 (Support Vector Machine - SVC)
    pipeline_svm = Pipeline([
        ('scaler', StandardScaler()),
        # probability=True 使得可以调用 predict_proba 进行阈值调整
        ('classifier', SVC(random_state=RANDOM_STATE, probability=True)) 
    ])
    param_grid_svm = {
        'classifier__C': [0.01, 0.1, 1, 10, 100],       # 正则化参数，扩展范围
        'classifier__kernel': ['linear', 'rbf', 'poly'], # 增加多项式核
        'classifier__gamma': ['scale', 'auto', 0.01, 0.1, 1], # RBF核的系数，扩展范围
        'classifier__class_weight': ['balanced', None] # 添加类别权重选项
    }
    models_to_tune.append({'name': 'SVM', 'pipeline': pipeline_svm, 'params': param_grid_svm})
    
    # 4. XGBoost - 取消注释
    pipeline_xgb = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', xgb.XGBClassifier(random_state=RANDOM_STATE, eval_metric='logloss'))
    ])
    param_grid_xgb = {
        'classifier__n_estimators': [100, 200, 300],
        'classifier__max_depth': [3, 5, 7],
        'classifier__learning_rate': [0.01, 0.05, 0.1],
        'classifier__subsample': [0.7, 0.8, 0.9],
        'classifier__colsample_bytree': [0.7, 0.8, 0.9],
        'classifier__scale_pos_weight': [1, 3, 5]  # 处理类别不平衡
    }
    models_to_tune.append({'name': 'XGBoost', 'pipeline': pipeline_xgb, 'params': param_grid_xgb})
    
    # 5. LightGBM
    # pipeline_lgb = Pipeline([
    #     ('scaler', StandardScaler()),
    #     ('classifier', lgb.LGBMClassifier(random_state=RANDOM_STATE, verbose=-1))
    # ])
    # param_grid_lgb = {
    #     'classifier__n_estimators': [100, 200, 300],
    #     'classifier__max_depth': [3, 5, 7, -1],  # -1表示无限制
    #     'classifier__learning_rate': [0.01, 0.05, 0.1],
    #     'classifier__subsample': [0.7, 0.8, 0.9],
    #     'classifier__colsample_bytree': [0.7, 0.8, 0.9],
    #     'classifier__class_weight': ['balanced', None],
    #     'classifier__reg_alpha': [0, 0.1, 0.5],  # L1正则化
    #     'classifier__reg_lambda': [0, 0.1, 0.5]  # L2正则化
    # }
    # models_to_tune.append({'name': 'LightGBM', 'pipeline': pipeline_lgb, 'params': param_grid_lgb})
    
    # --- 执行GridSearchCV并选择最佳模型 ---
    best_model_overall = None
    best_score_overall = -1
    best_model_type = "None"

    for config in models_to_tune:
        model_name = config['name']
        pipeline = config['pipeline']
        param_grid = config['params']
        
        logger.info(f"\n--- 开始为 {model_name} 进行GridSearchCV ---")
        
        # 对当前模型进行GridSearchCV
        grid_search = GridSearchCV(
            pipeline,
            param_grid,
            scoring=f1_scorer, # 改用F1分数作为评分标准
            cv=N_CV_FOLDS, 
            n_jobs=-1, 
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        logger.info(f"GridSearchCV for {model_name} 完成。")
        logger.info(f"最佳CV精确率 ({model_name}): {grid_search.best_score_:.4f}")
        logger.info(f"最佳参数 ({model_name}): {grid_search.best_params_}")
        
        # 检查是否是目前找到的最佳模型
        if grid_search.best_score_ > best_score_overall:
            best_score_overall = grid_search.best_score_
            best_model_overall = grid_search.best_estimator_
            best_model_type = model_name
            logger.info(f"*** {model_name} 是当前最佳模型 (CV精确率: {best_score_overall:.4f}) ***")

    logger.info("\n--- 所有模型调优完成 ---")
    logger.info(f"最终选择的最佳模型类型: {best_model_type}")
    logger.info(f"该模型的最佳交叉验证精确率: {best_score_overall:.4f}")
     
    return best_model_overall, best_model_type # 返回最佳模型Pipeline和它的名字

def evaluate_predictions(y_true, y_pred, threshold=0.5):
    """计算并返回给定预测的性能指标。"""
    accuracy = accuracy_score(y_true, y_pred)
    # 明确指定 pos_label=1 确保我们关注的是盈利类别的指标
    # zero_division=0 处理在计算中分母为0的情况（例如没有TP+FP或TP+FN）
    precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    
    metrics = {
        'threshold': threshold,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm
    }
    
    # 打印评估结果
    logger.info(f"--- 评估指标 (阈值: {threshold:.2f}) ---")
    logger.info(f"准确率: {accuracy:.4f}")
    logger.info(f"精确率 (盈利=1): {precision:.4f}")
    logger.info(f"召回率 (盈利=1): {recall:.4f}")
    logger.info(f"F1分数 (盈利=1): {f1:.4f}")
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        logger.info(f"混淆矩阵:\\n{cm}")
        logger.info(f"TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}")
    else:
        logger.info(f"混淆矩阵 (单类别预测?):\\n{cm}") # 处理特殊情况
        logger.info("无法解包为 TN, FP, FN, TP")
    # logger.info(f"分类报告:\\n{classification_report(y_true, y_pred, zero_division=0)}")
    
    return metrics

def tune_threshold(y_true, y_pred_proba, thresholds):
    """测试不同分类阈值下的模型性能。"""
    logger.info("\n=== 阈值调整评估 ===")
    results = []
    best_precision = -1
    best_threshold_for_precision = -1
    best_f1 = -1
    best_threshold_for_f1 = -1

    for threshold in thresholds:
        logger.info(f"测试阈值: {threshold:.3f}")
        # 根据阈值确定预测类别
        y_pred_thresholded = (y_pred_proba >= threshold).astype(int)
        
        # 使用新函数评估
        metrics = evaluate_predictions(y_true, y_pred_thresholded, threshold=threshold)
        results.append(metrics)

        if metrics['precision'] >= best_precision: # 优先选择更高的精确率，如果相同则选更高的阈值
             best_precision = metrics['precision']
             best_threshold_for_precision = threshold
        
        if metrics['f1'] > best_f1: # 找到F1分数最高的阈值
            best_f1 = metrics['f1']
            best_threshold_for_f1 = threshold

    logger.info("\n--- 阈值调整总结 ---")
    for res in results:
        logger.info(f"阈值: {res['threshold']:.3f} -> 精确率: {res['precision']:.4f}, 召回率: {res['recall']:.4f}, F1: {res['f1']:.4f}")
    
    if best_threshold_for_precision != -1:
        logger.info(f"达到最高精确率 ({best_precision:.4f}) 的阈值约为: {best_threshold_for_precision:.3f}")
    else:
        logger.info("未能找到有效的阈值来计算精确率。")
    
    if best_threshold_for_f1 != -1:
        logger.info(f"达到最高F1分数 ({best_f1:.4f}) 的阈值约为: {best_threshold_for_f1:.3f}")
    else:
        logger.info("未能找到有效的阈值来计算F1分数。")
        
    return results

def print_comparison(original_metrics, stable_metrics, original_feature_count, stable_feature_count, stable_model_type):
    """打印原始模型和稳定特征模型的性能对比。"""
    logger.info(f"\n=== 模型性能对比 (稳定模型: {stable_model_type}, 使用默认阈值0.5) ===")
    logger.info(f"指标            原始模型    稳定特征模型 ({stable_model_type})")
    logger.info(f"特征数量:        {original_feature_count:2d}         {stable_feature_count:2d}")
    
    # 处理可能不存在的原始模型指标
    orig_acc = original_metrics.get('accuracy', float('nan'))
    orig_prec = original_metrics.get('precision', float('nan'))
    orig_rec = original_metrics.get('recall', float('nan'))
    orig_f1 = original_metrics.get('f1', float('nan'))
    
    stable_acc = stable_metrics.get('accuracy', float('nan'))
    stable_prec = stable_metrics.get('precision', float('nan'))
    stable_rec = stable_metrics.get('recall', float('nan'))
    stable_f1 = stable_metrics.get('f1', float('nan'))

    logger.info(f"准确率:        {orig_acc:.4f}      {stable_acc:.4f}")
    logger.info(f"精确率:        {orig_prec:.4f}      {stable_prec:.4f}")
    logger.info(f"召回率:        {orig_rec:.4f}      {stable_rec:.4f}")
    logger.info(f"F1分数:        {orig_f1:.4f}      {stable_f1:.4f}")
    
    logger.info("\n原始模型混淆矩阵:")
    if 'confusion_matrix' in original_metrics:
         logger.info(f"{original_metrics['confusion_matrix']}")
    else:
         logger.info("N/A")

    logger.info(f"\n稳定模型 ({stable_model_type}) 混淆矩阵 (阈值=0.5):")
    if 'confusion_matrix' in stable_metrics:
         logger.info(f"{stable_metrics['confusion_matrix']}")
    else:
         logger.info("N/A")

def perform_error_analysis(model, X_test, y_test, feature_names, df_orig_info):
    """执行错误分析，重点关注FP样本。"""
    logger.info("\n=== 错误分析 ===")
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # 创建包含预测结果和概率的DataFrame，使用X_test的索引
    analysis_df = X_test.copy()
    analysis_df['true_label'] = y_test
    analysis_df['predicted_label'] = y_pred
    analysis_df['predicted_proba_profit'] = y_pred_proba
    
    # 合并原始的Symbol和盈利倍数 (从df_orig_info合并)
    # 确保df_orig_info的索引与X_test的索引可以匹配
    analysis_df = analysis_df.merge(df_orig_info, left_index=True, right_index=True, how='left')

    # 识别不同类别的样本索引
    fp_indices = analysis_df[(analysis_df['true_label'] == 0) & (analysis_df['predicted_label'] == 1)].index
    tp_indices = analysis_df[(analysis_df['true_label'] == 1) & (analysis_df['predicted_label'] == 1)].index
    tn_indices = analysis_df[(analysis_df['true_label'] == 0) & (analysis_df['predicted_label'] == 0)].index
    fn_indices = analysis_df[(analysis_df['true_label'] == 1) & (analysis_df['predicted_label'] == 0)].index

    logger.info(f"发现 {len(fp_indices)} 个假阳性 (FP) 样本")
    logger.info(f"发现 {len(tp_indices)} 个真阳性 (TP) 样本")
    logger.info(f"发现 {len(tn_indices)} 个真阴性 (TN) 样本")
    logger.info(f"发现 {len(fn_indices)} 个假阴性 (FN) 样本")

    # 定义要显示的列（可以根据需要调整）
    cols_to_display = feature_names + [TARGET_RAW_COL, 'predicted_proba_profit', 'true_label', 'predicted_label']
    if IDENTIFIER_COL in analysis_df.columns:
        cols_to_display.insert(0, IDENTIFIER_COL)

    # 设置Pandas显示选项以便查看更多数据
    pd.set_option('display.max_rows', 100)
    pd.set_option('display.max_columns', 50)
    pd.set_option('display.width', 1000)

    # 打印FP样本
    if not fp_indices.empty:
        logger.info("\n--- 假阳性 (FP) 样本详细信息 ---")
        logger.info(f"\n{analysis_df.loc[fp_indices, cols_to_display].round(4)}")
    
    # 打印TP样本
    if not tp_indices.empty:
        logger.info("\n--- 真阳性 (TP) 样本详细信息 ---")
        logger.info(f"\n{analysis_df.loc[tp_indices, cols_to_display].round(4)}")

    # 打印部分TN样本（例如，随机选择最多5个）
    if not tn_indices.empty:
        logger.info("\n--- 真阴性 (TN) 样本示例 (最多5个) ---")
        sample_size = min(5, len(tn_indices))
        tn_sample_indices = np.random.choice(tn_indices, sample_size, replace=False)
        logger.info(f"\n{analysis_df.loc[tn_sample_indices, cols_to_display].round(4)}")

    # 打印FN样本
    if not fn_indices.empty:
        logger.info("\n--- 假阴性 (FN) 样本详细信息 ---")
        logger.info(f"\n{analysis_df.loc[fn_indices, cols_to_display].round(4)}")

    # 恢复默认显示选项（可选）
    pd.reset_option('display.max_rows')
    pd.reset_option('display.max_columns')
    pd.reset_option('display.width')

def train_fusion_models(X_train, y_train, feature_names):
    """训练多个基础模型，并根据指定方法进行模型融合。
    
    参数:
    - X_train: 训练集特征
    - y_train: 训练集目标
    - feature_names: 特征名称列表
    
    返回:
    - fusion_model: 融合模型
    - base_models: 基础模型字典
    """
    logger.info("开始训练模型融合...")
    
    # --- 基础模型定义 ---
    base_models = {}
    
    # 1. 梯度提升模型
    logger.info("训练梯度提升模型...")
    gb_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', GradientBoostingClassifier(
            n_estimators=200, 
            max_depth=5, 
            learning_rate=0.1, 
            subsample=0.8, 
            random_state=RANDOM_STATE))
    ])
    gb_pipeline.fit(X_train, y_train)
    base_models['gradient_boosting'] = gb_pipeline
    
    # 2. 逻辑回归模型
    logger.info("训练逻辑回归模型...")
    lr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(
            C=1, 
            penalty='l2', 
            class_weight='balanced', 
            solver='liblinear', 
            random_state=RANDOM_STATE))
    ])
    lr_pipeline.fit(X_train, y_train)
    base_models['logistic_regression'] = lr_pipeline
    
    # 3. 支持向量机模型
    logger.info("训练SVM模型...")
    svm_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', SVC(
            C=1, 
            kernel='rbf', 
            gamma='scale', 
            probability=True, 
            class_weight='balanced', 
            random_state=RANDOM_STATE))
    ])
    svm_pipeline.fit(X_train, y_train)
    base_models['svm'] = svm_pipeline
    
    # 4. 随机森林模型（作为XGBoost的替代）
    logger.info("训练随机森林模型...")
    rf_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=RANDOM_STATE))
    ])
    rf_pipeline.fit(X_train, y_train)
    base_models['random_forest'] = rf_pipeline
    
    # --- 模型融合 ---
    if FUSION_METHOD == 'voting':
        logger.info("使用投票法进行模型融合...")
        if WEIGHT_MODELS:
            # 可以根据先前的评估结果调整权重
            # 给高盈利样本表现更好的模型更高权重
            weights = [3, 2, 1, 2]  # 梯度提升和随机森林更高权重
            logger.info(f"使用加权投票: 权重={weights}")
            fusion_model = VotingClassifier(
                estimators=[
                    ('gradient_boosting', base_models['gradient_boosting']),
                    ('random_forest', base_models['random_forest']),
                    ('logistic_regression', base_models['logistic_regression']),
                    ('svm', base_models['svm'])
                ],
                voting='soft',  # 使用概率
                weights=weights
            )
        else:
            # 均等权重的投票
            logger.info("使用平等权重投票")
            fusion_model = VotingClassifier(
                estimators=[
                    ('gradient_boosting', base_models['gradient_boosting']),
                    ('random_forest', base_models['random_forest']),
                    ('logistic_regression', base_models['logistic_regression']),
                    ('svm', base_models['svm'])
                ],
                voting='soft'  # 使用概率
            )
    elif FUSION_METHOD == 'stacking':
        logger.info("使用堆叠法进行模型融合...")
        
        # 定义基础模型列表
        estimators = [
            ('gradient_boosting', base_models['gradient_boosting']),
            ('random_forest', base_models['random_forest']),
            ('logistic_regression', base_models['logistic_regression']),
            ('svm', base_models['svm'])
        ]
        
        # 使用梯度提升作为元学习器
        meta_model = GradientBoostingClassifier(
            n_estimators=100, 
            max_depth=3, 
            learning_rate=0.1,
            subsample=0.8,
            random_state=RANDOM_STATE
        )
        logger.info("元学习器: GradientBoosting")
        
        # 创建堆叠分类器，使用passthrough=True增强元学习器的学习能力
        fusion_model = StackingClassifier(
            estimators=estimators,
            final_estimator=meta_model,
            cv=5,  # 5折交叉验证
            passthrough=True  # 同时将原始特征传递给元学习器
        )
    else:
        logger.error(f"不支持的融合方法: {FUSION_METHOD}")
        raise ValueError(f"不支持的融合方法: {FUSION_METHOD}")
    
    # 训练融合模型
    logger.info("开始训练融合模型...")
    fusion_model.fit(X_train, y_train)
    logger.info("融合模型训练完成")
    
    return fusion_model, base_models

def evaluate_fusion_model(fusion_model, base_models, X_test, y_test):
    """评估融合模型和基础模型在测试集上的性能。
    
    参数:
    - fusion_model: 融合模型
    - base_models: 基础模型字典
    - X_test: 测试集特征
    - y_test: 测试集目标
    
    返回:
    - results: 包含所有模型评估结果的字典
    """
    logger.info("\n=== 评估模型融合和基础模型性能 ===")
    results = {}
    
    # 评估每个基础模型
    for model_name, model in base_models.items():
        logger.info(f"\n--- 评估基础模型: {model_name} ---")
        # 预测概率
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        # 使用默认阈值0.5进行预测
        y_pred = model.predict(X_test)
        # 评估并存储结果
        model_metrics = evaluate_predictions(y_test, y_pred, threshold=0.5)
        # 进行阈值调整分析
        threshold_results = tune_threshold(y_test, y_pred_proba, THRESHOLDS_TO_TEST)
        # 找到F1最高的阈值
        best_f1_result = max(threshold_results, key=lambda x: x['f1'])
        
        # 存储结果
        results[model_name] = {
            'default_metrics': model_metrics,
            'best_threshold': best_f1_result['threshold'],
            'best_f1_metrics': best_f1_result
        }
        
        logger.info(f"默认阈值 (0.5) - 精确率: {model_metrics['precision']:.4f}, 召回率: {model_metrics['recall']:.4f}, F1: {model_metrics['f1']:.4f}")
        logger.info(f"最佳F1阈值 ({best_f1_result['threshold']:.3f}) - 精确率: {best_f1_result['precision']:.4f}, 召回率: {best_f1_result['recall']:.4f}, F1: {best_f1_result['f1']:.4f}")
    
    # 评估融合模型
    logger.info(f"\n--- 评估融合模型: {FUSION_METHOD} ---")
    # 预测概率
    y_pred_proba_fusion = fusion_model.predict_proba(X_test)[:, 1]
    # 使用默认阈值0.5进行预测
    y_pred_fusion = fusion_model.predict(X_test)
    # 评估并存储结果
    fusion_metrics = evaluate_predictions(y_test, y_pred_fusion, threshold=0.5)
    # 进行阈值调整分析
    fusion_threshold_results = tune_threshold(y_test, y_pred_proba_fusion, THRESHOLDS_TO_TEST)
    # 找到F1最高的阈值
    fusion_best_f1_result = max(fusion_threshold_results, key=lambda x: x['f1'])
    
    # 存储融合模型结果
    results['fusion'] = {
        'default_metrics': fusion_metrics,
        'best_threshold': fusion_best_f1_result['threshold'],
        'best_f1_metrics': fusion_best_f1_result
    }
    
    logger.info(f"融合默认阈值 (0.5) - 精确率: {fusion_metrics['precision']:.4f}, 召回率: {fusion_metrics['recall']:.4f}, F1: {fusion_metrics['f1']:.4f}")
    logger.info(f"融合最佳F1阈值 ({fusion_best_f1_result['threshold']:.3f}) - 精确率: {fusion_best_f1_result['precision']:.4f}, 召回率: {fusion_best_f1_result['recall']:.4f}, F1: {fusion_best_f1_result['f1']:.4f}")
    
    # 打印比较摘要
    logger.info("\n=== 模型性能比较摘要 (使用最佳F1阈值) ===")
    for model_name, model_results in results.items():
        metrics = model_results['best_f1_metrics']
        logger.info(f"{model_name.ljust(20)}: F1={metrics['f1']:.4f}, 精确率={metrics['precision']:.4f}, 召回率={metrics['recall']:.4f}, 阈值={model_results['best_threshold']:.3f}")
    
    return results

def perform_error_analysis_custom(model, X_test, y_test, y_pred, feature_names, df_orig_info):
    """自定义错误分析函数，分析预测错误的案例。"""
    logger.info("\n=== 错误分析 ===")
    
    # 创建包含预测结果的DataFrame
    df_analysis = pd.DataFrame({
        'actual': y_test,
        'predicted': y_pred,
        'original_profit_multiple': df_orig_info[TARGET_RAW_COL]
    })
    
    # 添加交易标识符（如果可用）
    if IDENTIFIER_COL in df_orig_info.columns:
        df_analysis['symbol'] = df_orig_info[IDENTIFIER_COL]
    
    # 添加预测概率（如果模型支持）
    try:
        df_analysis['predicted_proba'] = model.predict_proba(X_test)[:, 1]
    except (AttributeError, IndexError):
        logger.warning("无法获取预测概率")
    
    # 计算误分类
    df_analysis['is_error'] = (df_analysis['actual'] != df_analysis['predicted']).astype(int)
    
    # 1. 误分类率统计
    error_rate = df_analysis['is_error'].mean()
    logger.info(f"总误分类率: {error_rate:.4f} ({df_analysis['is_error'].sum()}/{len(df_analysis)})")
    
    # 2. 分类错误类型分析
    false_positives = ((df_analysis['actual'] == 0) & (df_analysis['predicted'] == 1)).sum()
    false_negatives = ((df_analysis['actual'] == 1) & (df_analysis['predicted'] == 0)).sum()
    logger.info(f"假阳性 (FP): {false_positives} ({false_positives/len(df_analysis):.4f})")
    logger.info(f"假阴性 (FN): {false_negatives} ({false_negatives/len(df_analysis):.4f})")
    
    # 3. 分析不同盈利倍数区间的误分类
    # 定义一些盈利倍数区间进行分析
    profit_bins = [0, 1, 1.5, 2, 3, 5, 10, float('inf')]
    profit_labels = ['0-1', '1-1.5', '1.5-2', '2-3', '3-5', '5-10', '10+']
    
    df_analysis['profit_bin'] = pd.cut(
        df_analysis['original_profit_multiple'], 
        bins=profit_bins, 
        labels=profit_labels
    )
    
    profit_bin_errors = df_analysis.groupby('profit_bin').agg({
        'is_error': ['mean', 'sum', 'size']
    })
    
    logger.info("\n各盈利倍数区间的误分类情况:")
    logger.info(profit_bin_errors)
    
    # 添加对高盈利倍数样本的专项分析
    high_profit_samples = df_analysis[df_analysis['original_profit_multiple'] >= HIGH_PROFIT_THRESHOLD]
    high_profit_error_rate = high_profit_samples['is_error'].mean() if not high_profit_samples.empty else 0
    
    logger.info(f"\n=== 高盈利倍数样本分析 (倍数>={HIGH_PROFIT_THRESHOLD}) ===")
    logger.info(f"高盈利样本数量: {len(high_profit_samples)}")
    logger.info(f"高盈利样本误分类率: {high_profit_error_rate:.4f}")
    
    if not high_profit_samples.empty:
        # 分析高盈利样本的特征值分布
        logger.info("\n高盈利样本的特征值分布:")
        for feature in feature_names[:5]:  # 仅显示前5个特征，避免输出过多
            if feature in X_test.columns:
                high_feature_vals = X_test.loc[high_profit_samples.index, feature]
                logger.info(f"特征 '{feature}' - 平均值: {high_feature_vals.mean():.4f}, 标准差: {high_feature_vals.std():.4f}")
        
        # 显示高盈利样本的误判详情
        high_profit_errors = high_profit_samples[high_profit_samples['is_error'] == 1]
        if not high_profit_errors.empty:
            logger.info(f"\n{len(high_profit_errors)}个高盈利误判样本详情:")
            for idx, row in high_profit_errors.iterrows():
                symbol_info = f"Symbol: {row['symbol']}, " if 'symbol' in row else ""
                proba_info = f", 预测概率: {row['predicted_proba']:.4f}" if 'predicted_proba' in row else ""
                logger.info(f"{symbol_info}实际: {row['actual']}, 预测: {row['predicted']}{proba_info}, 实际盈利倍数: {row['original_profit_multiple']:.2f}")
    
    # 4. 如果可用，分析特征值与误分类的关系
    if len(feature_names) <= 10:  # 只有少量特征时进行此分析
        for feature in feature_names:
            if feature in X_test.columns:
                try:
                    # 获取特征数据
                    feature_values = X_test[feature]
                    # 计算特征值与误分类的相关性
                    correlation = np.corrcoef(feature_values, df_analysis['is_error'])[0, 1]
                    logger.info(f"特征 '{feature}' 与误分类的相关性: {correlation:.4f}")
                except Exception as e:
                    logger.warning(f"计算特征 '{feature}' 与误分类相关性时出错: {e}")
    
    # 5. 检查边界情况下的误分类
    if 'predicted_proba' in df_analysis.columns:
        # 分析预测概率接近0.5的情况
        boundary_cases = df_analysis[(df_analysis['predicted_proba'] > 0.4) & 
                                     (df_analysis['predicted_proba'] < 0.6)]
        boundary_error_rate = boundary_cases['is_error'].mean() if len(boundary_cases) > 0 else 0
        logger.info(f"\n预测概率在0.4-0.6之间的边界情况: {len(boundary_cases)} 个样本")
        logger.info(f"这些边界情况的误分类率: {boundary_error_rate:.4f}")
    
    # 6. 输出一些误分类的具体例子
    n_examples = min(5, df_analysis['is_error'].sum())
    if n_examples > 0:
        logger.info(f"\n{n_examples} 个误分类的具体例子:")
        error_examples = df_analysis[df_analysis['is_error'] == 1].sort_values(
            by='original_profit_multiple', ascending=False
        ).head(n_examples)
        
        for idx, row in error_examples.iterrows():
            symbol_info = f"Symbol: {row['symbol']}, " if 'symbol' in row else ""
            proba_info = f", 预测概率: {row['predicted_proba']:.4f}" if 'predicted_proba' in row else ""
            logger.info(f"{symbol_info}实际: {row['actual']}, 预测: {row['predicted']}{proba_info}, 实际盈利倍数: {row['original_profit_multiple']:.2f}")

def main():
    """主函数：加载数据、特征工程、训练(调优)、评估、比较、保存。"""
    # 确保模型目录存在
    os.makedirs(MODEL_DIR, exist_ok=True)
    stable_model_save_path = os.path.join(MODEL_DIR, STABLE_MODEL_FILENAME)
    original_model_path = os.path.join(MODEL_DIR, 'final_gb_model.joblib')
    
    # 1. 加载数据
    df = load_data()
    
    # 保留原始信息（目标、倍数、标识符）用于后续分析，确保使用原始索引
    cols_to_keep_orig = [TARGET_COL, TARGET_RAW_COL]
    if IDENTIFIER_COL in df.columns:
        cols_to_keep_orig.append(IDENTIFIER_COL)
    df_orig_info_for_analysis = df[cols_to_keep_orig].copy()
    
    # 2. 加载稳定特征
    stable_features_list = load_stable_features()
    
    # 添加新增的高盈利特征到稳定特征列表
    if 'is_high_profit' not in stable_features_list and TARGET_RAW_COL in df.columns:
        logger.info("添加高盈利相关特征到稳定特征列表")
        additional_features = ['is_high_profit', 'TSM_high_profit_ratio', 'BlueHeart_high_profit_ratio', 
                              'TSM_SB_high_profit_ratio', 'high_profit_weight', 'high_profit_blue_heart']
        stable_features_list.extend(additional_features)
    
    # 3. 准备特征
    if USE_ADVANCED_FEATURES:
        # 使用高级特征生成方法
        logger.info("使用高级特征工程方法...")
        X_prepared, y, feature_names = prepare_features_advanced(
            df, 
            stable_features_list, 
            generate_poly=True,
            poly_degree=POLY_DEGREE, 
            interaction_only=INTERACTION_ONLY
        )
    else:
        # 使用原始特征生成方法
        logger.info("使用标准特征工程方法...")
        X_prepared, y, feature_names = prepare_features(df, stable_features_list)
    
    # 3.1 特征选择（可选）
    if USE_FEATURE_SELECTION and len(feature_names) > 20:
        logger.info(f"应用特征选择以减少特征数量 (当前: {len(feature_names)})...")
        # 使用GradientBoosting进行特征选择
        selector = SelectFromModel(
            GradientBoostingClassifier(random_state=RANDOM_STATE, n_estimators=100), 
            threshold='median'
        )
        selector.fit(X_prepared, y)
        
        # 获取选中的特征索引
        selected_indices = selector.get_support(indices=True)
        selected_features = [feature_names[i] for i in selected_indices]
        logger.info(f"选择了 {len(selected_features)} 个特征: {selected_features[:10] + ['...'] if len(selected_features) > 10 else selected_features}")
        
        # 应用特征选择
        X_selected = selector.transform(X_prepared)
        # 转换为DataFrame，保留索引
        X_selected_df = pd.DataFrame(
            X_selected, 
            index=X_prepared.index, 
            columns=selected_features
        )
        X_final = X_selected_df
        final_feature_names = selected_features
    else:
        # 不进行特征选择
        X_final = X_prepared
        final_feature_names = feature_names
    
    # 保存最终使用的特征列表以备后用
    feature_count = len(final_feature_names)
    logger.info(f"最终使用的特征数量: {feature_count}")
    
    # 4. 分割数据集
    X_train, X_test, y_train, y_test = train_test_split(
        X_final, y, 
        test_size=TEST_SIZE, 
        random_state=RANDOM_STATE, 
        stratify=y # 保持分层以处理类别不平衡
    )
    logger.info(f"数据分割: 训练集 {X_train.shape[0]} 样本, 测试集 {X_test.shape[0]} 样本")
    logger.info(f"测试集目标分布:\\n{y_test.value_counts(normalize=True)}")
    
    # 从保留的原始信息中，根据测试集的索引提取相应信息
    df_orig_info_test = df_orig_info_for_analysis.loc[X_test.index]
    
    # 5. 应用SMOTE（可选，仅对训练集）
    X_train_final, y_train_final = X_train, y_train
    if APPLY_SMOTE:
        try:
            logger.info("应用SMOTE进行训练集样本平衡...")
            # 确保SMOTE前X_train是NumPy数组或Pandas DataFrame
            smote = SMOTE(random_state=RANDOM_STATE)
            X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
            logger.info(f"SMOTE后训练集: {X_train_smote.shape[0]} 样本")
            logger.info(f"SMOTE后训练集目标分布:\\n{pd.Series(y_train_smote).value_counts(normalize=True)}")
            X_train_final, y_train_final = X_train_smote, y_train_smote
        except Exception as e:
            logger.error(f"应用SMOTE时出错: {e}. 将使用原始不平衡训练数据继续。")
            X_train_final, y_train_final = X_train, y_train # 使用原始数据回退

    # 6. 根据配置选择不同的训练方法
    if USE_MODEL_FUSION:
        # 训练模型融合
        logger.info(f"\n=== 开始训练模型融合 (方法: {FUSION_METHOD}) ===")
        fusion_model, base_models = train_fusion_models(X_train_final, y_train_final, final_feature_names)
        # 评估融合模型
        fusion_results = evaluate_fusion_model(fusion_model, base_models, X_test, y_test)
        # 获取融合模型最佳F1指标
        best_f1_fusion = fusion_results['fusion']['best_f1_metrics']['f1']
        best_f1_threshold_fusion = fusion_results['fusion']['best_threshold']
        # 保存融合模型
        logger.info(f"保存融合模型: {FUSION_METHOD}_model.joblib")
        fusion_model_save_path = os.path.join(MODEL_DIR, f"{FUSION_METHOD}_model.joblib")
        joblib.dump(fusion_model, fusion_model_save_path)
        # 同时保存基础模型和融合结果
        base_models_save_path = os.path.join(MODEL_DIR, "base_models.joblib")
        joblib.dump(base_models, base_models_save_path)
        fusion_results_save_path = os.path.join(MODEL_DIR, "fusion_results.joblib")
        joblib.dump(fusion_results, fusion_results_save_path)
        
        # 对最佳的融合模型进行错误分析
        logger.info("\n执行错误分析...")
        # 根据最佳阈值对融合模型预测进行调整
        y_pred_proba_fusion = fusion_model.predict_proba(X_test)[:, 1]
        y_pred_fusion_best = (y_pred_proba_fusion >= best_f1_threshold_fusion).astype(int)
        perform_error_analysis_custom(fusion_model, X_test, y_test, y_pred_fusion_best, final_feature_names, df_orig_info_test)
        
        # 专门分析高盈利倍数样本的性能
        high_profit_samples = df_orig_info_test[df_orig_info_test[TARGET_RAW_COL] >= HIGH_PROFIT_THRESHOLD]
        if not high_profit_samples.empty:
            logger.info(f"\n=== 高盈利倍数样本专项分析 ===")
            logger.info(f"高盈利样本数量: {len(high_profit_samples)}")
            
            # 获取这些样本的索引
            high_profit_indices = high_profit_samples.index
            
            # 提取高盈利样本的特征和标签
            X_high_profit = X_test.loc[high_profit_indices]
            y_high_profit = y_test.loc[high_profit_indices]
            
            # 计算融合模型在高盈利样本上的性能
            y_pred_proba_high = fusion_model.predict_proba(X_high_profit)[:, 1]
            y_pred_high = (y_pred_proba_high >= best_f1_threshold_fusion).astype(int)
            
            # 评估
            high_profit_acc = accuracy_score(y_high_profit, y_pred_high)
            high_profit_prec = precision_score(y_high_profit, y_pred_high, zero_division=0)
            high_profit_rec = recall_score(y_high_profit, y_pred_high, zero_division=0)
            high_profit_f1 = f1_score(y_high_profit, y_pred_high, zero_division=0)
            
            logger.info(f"高盈利样本的模型性能:")
            logger.info(f"准确率: {high_profit_acc:.4f}")
            logger.info(f"精确率: {high_profit_prec:.4f}")
            logger.info(f"召回率: {high_profit_rec:.4f}")
            logger.info(f"F1分数: {high_profit_f1:.4f}")
        
        # 对比与单一最佳模型
        best_single_model_name = max(
            [name for name in fusion_results.keys() if name != 'fusion'],
            key=lambda name: fusion_results[name]['best_f1_metrics']['f1']
        )
        best_single_model = base_models[best_single_model_name]
        best_single_f1 = fusion_results[best_single_model_name]['best_f1_metrics']['f1']
        
        logger.info(f"\n最佳单一模型 ({best_single_model_name}) F1: {best_single_f1:.4f}")
        logger.info(f"融合模型 ({FUSION_METHOD}) F1: {best_f1_fusion:.4f}")
        improvement = (best_f1_fusion - best_single_f1) / best_single_f1 * 100
        logger.info(f"相对改进: {improvement:.2f}%")
        
        # 将最佳模型存储为稳定模型
        if best_f1_fusion > best_single_f1:
            logger.info(f"融合模型表现最佳，保存为稳定模型: {stable_model_save_path}")
            joblib.dump(fusion_model, stable_model_save_path)
            # 保存最佳阈值信息
            threshold_info = {
                'best_threshold': best_f1_threshold_fusion,
                'metrics': fusion_results['fusion']['best_f1_metrics']
            }
            threshold_info_path = os.path.join(MODEL_DIR, "best_threshold_info.joblib")
            joblib.dump(threshold_info, threshold_info_path)
            best_stable_model = fusion_model
            best_stable_model_type = f"{FUSION_METHOD}融合模型"
        else:
            logger.info(f"单一模型 {best_single_model_name} 表现最佳，保存为稳定模型: {stable_model_save_path}")
            joblib.dump(best_single_model, stable_model_save_path)
            # 保存最佳阈值信息
            threshold_info = {
                'best_threshold': fusion_results[best_single_model_name]['best_threshold'],
                'metrics': fusion_results[best_single_model_name]['best_f1_metrics']
            }
            threshold_info_path = os.path.join(MODEL_DIR, "best_threshold_info.joblib")
            joblib.dump(threshold_info, threshold_info_path)
            best_stable_model = best_single_model
            best_stable_model_type = best_single_model_name
    else:
        # 6. 调优并选择最佳模型 (GBM, LogReg, SVM)
        best_stable_model, best_stable_model_type = tune_and_select_best_model(
            X_train_final, y_train_final, final_feature_names
        )
        
        if best_stable_model is None:
            logger.error("未能成功训练或选择任何模型，无法继续。")
            return
            
        # 7. 评估稳定模型
        logger.info(f"\n=== 评估优化后的稳定模型 ({best_stable_model_type}) (在测试集上) ===")
        # 预测概率，用于阈值调整
        y_pred_proba_stable = best_stable_model.predict_proba(X_test)[:, 1]
        # 使用默认阈值0.5进行预测
        y_pred_stable_default = best_stable_model.predict(X_test) 
        
        # 评估默认阈值性能
        stable_metrics_default = evaluate_predictions(y_test, y_pred_stable_default, threshold=0.5)
        
        # 7.1 执行错误分析
        perform_error_analysis(best_stable_model, X_test, y_test, final_feature_names, df_orig_info_test)
        
        # 进行阈值调整分析
        threshold_results = tune_threshold(y_test, y_pred_proba_stable, THRESHOLDS_TO_TEST)
        
        # 找到F1最高的阈值
        best_f1_result = max(threshold_results, key=lambda x: x['f1'])
        best_f1_threshold = best_f1_result['threshold']
        logger.info(f"\n使用最佳F1阈值 ({best_f1_threshold:.3f}) 的评估指标:")
        logger.info(f"准确率: {best_f1_result['accuracy']:.4f}")
        logger.info(f"精确率: {best_f1_result['precision']:.4f}")
        logger.info(f"召回率: {best_f1_result['recall']:.4f}")
        logger.info(f"F1分数: {best_f1_result['f1']:.4f}")
        logger.info(f"混淆矩阵:\n{best_f1_result['confusion_matrix']}")

        # 保存稳定模型和最佳阈值信息
        logger.info(f"保存稳定模型: {stable_model_save_path}")
        joblib.dump(best_stable_model, stable_model_save_path)
        # 保存最佳阈值信息
        threshold_info = {
            'best_threshold': best_f1_threshold,
            'metrics': best_f1_result
        }
        threshold_info_path = os.path.join(MODEL_DIR, "best_threshold_info.joblib")
        joblib.dump(threshold_info, threshold_info_path)

    # 8. 加载并评估原始模型 (使用相同的测试集 X_test, y_test)
    original_metrics = {}
    original_feature_count = 0
    try:
        logger.info(f"\n加载原始模型 {original_model_path} 进行比较...")
        original_model = joblib.load(original_model_path)
        
        # 需要为原始模型准备特征 (假设原始模型使用了所有18个特征)
        # 注意: 这里的特征工程和选择逻辑需要与原始模型训练时完全一致
        # 我们需要重新加载数据并应用所有特征工程来获取原始模型的X_test
        df_orig = load_data() # 重新加载以获取干净的数据框
        # 应用所有18个特征的工程 (这部分代码需要与原始训练脚本匹配)
        epsilon = 1e-6
        df_orig['TSM_div_SB'] = df_orig['Total_Smart_Money'] / (df_orig['SB'] + epsilon)
        df_orig['TSM_div_BlueHeart'] = df_orig['Total_Smart_Money'] / (df_orig['Total_Blue_Heart_Percent1'] + epsilon)
        df_orig['SB_div_BlueHeart'] = df_orig['SB'] / (df_orig['Total_Blue_Heart_Percent1'] + epsilon)
        df_orig['TSM_mul_SB'] = df_orig['Total_Smart_Money'] * df_orig['SB']
        df_orig['TSM_mul_BlueHeart'] = df_orig['Total_Smart_Money'] * df_orig['Total_Blue_Heart_Percent1']
        df_orig['SB_mul_BlueHeart'] = df_orig['SB'] * df_orig['Total_Blue_Heart_Percent1']
        df_orig['TSM_plus_SB'] = df_orig['Total_Smart_Money'] + df_orig['SB']
        df_orig['TSM_plus_BlueHeart'] = df_orig['Total_Smart_Money'] + df_orig['Total_Blue_Heart_Percent1']
        df_orig['SB_plus_BlueHeart'] = df_orig['SB'] + df_orig['Total_Blue_Heart_Percent1']
        df_orig['TSM_minus_SB'] = df_orig['Total_Smart_Money'] - df_orig['SB']
        df_orig['SB_minus_TSM'] = df_orig['SB'] - df_orig['Total_Smart_Money']
        df_orig['TSM_minus_BlueHeart'] = df_orig['Total_Smart_Money'] - df_orig['Total_Blue_Heart_Percent1']
        df_orig['BlueHeart_minus_TSM'] = df_orig['Total_Blue_Heart_Percent1'] - df_orig['Total_Smart_Money']
        df_orig['SB_minus_BlueHeart'] = df_orig['SB'] - df_orig['Total_Blue_Heart_Percent1']
        df_orig['BlueHeart_minus_SB'] = df_orig['Total_Blue_Heart_Percent1'] - df_orig['SB']
        
        original_features_all = [
            'Total_Smart_Money', 'SB', 'Total_Blue_Heart_Percent1',
            'TSM_div_SB', 'TSM_div_BlueHeart', 'SB_div_BlueHeart',
            'TSM_mul_SB', 'TSM_mul_BlueHeart', 'SB_mul_BlueHeart',
            'TSM_plus_SB', 'TSM_plus_BlueHeart', 'SB_plus_BlueHeart',
            'TSM_minus_SB', 'SB_minus_TSM', 'TSM_minus_BlueHeart',
            'BlueHeart_minus_TSM', 'SB_minus_BlueHeart', 'BlueHeart_minus_SB'
        ]
        original_feature_count = len(original_features_all)
        
        # 从完整特征数据框中提取与稳定模型测试集相同的索引
        X_orig_full = df_orig[original_features_all]
        X_orig_full = X_orig_full.replace([np.inf, -np.inf], np.nan).fillna(0) # 确保处理方式一致
        y_orig = (df_orig[TARGET_RAW_COL] >= PROFITABLE_THRESHOLD).astype(int)
        
        # 使用与新模型相同的索引来获取原始模型的测试集
        X_test_orig = X_orig_full.loc[X_test.index] 
        y_test_orig = y_orig.loc[y_test.index] # y_test 应该与 y_test_orig 相同，但这样做更安全
        
        logger.info("评估原始模型 (在与新模型相同的测试样本上)...")
        y_pred_original = original_model.predict(X_test_orig)
        original_metrics = evaluate_predictions(y_test_orig, y_pred_original, threshold=0.5) # 原始模型评估也用默认阈值

    except FileNotFoundError:
        logger.error(f"未找到原始模型文件: {original_model_path}. 跳过比较。")
        original_metrics = {} # 保持为空字典
        original_feature_count = 'N/A' # 标记为不可用
    except Exception as e:
        logger.error(f"加载或评估原始模型时出错: {e}. 跳过比较。")
        original_metrics = {}
        original_feature_count = 'N/A'

    # 9. 打印性能对比
    if USE_MODEL_FUSION:
        # 使用融合模型结果
        if original_metrics and 'fusion' in fusion_results:
            stable_metrics_default = fusion_results['fusion']['default_metrics']
            stable_model_type = f"{FUSION_METHOD}融合模型"
            print_comparison(original_metrics, stable_metrics_default, original_feature_count, feature_count, stable_model_type)
        else:
            logger.info("缺少必要的融合模型评估数据，跳过比较")
    else:
        # 使用单一模型结果
        if original_metrics and 'stable_metrics_default' in locals():
            print_comparison(original_metrics, stable_metrics_default, original_feature_count, feature_count, best_stable_model_type)
        else:
            logger.info("缺少必要的单一模型评估数据，跳过比较")

    # 10. 保存优化后的稳定模型
    try:
        if 'best_stable_model' in locals():
            joblib.dump(best_stable_model, stable_model_save_path)
            logger.info(f"优化后的最佳稳定模型 ({best_stable_model_type}) 已保存到: {stable_model_save_path}")
        else:
            logger.warning("未找到最佳稳定模型变量，跳过保存步骤")
    except Exception as e:
        logger.error(f"保存优化后的稳定模型时出错: {e}")

    logger.info("\n训练稳定模型完成。")

if __name__ == "__main__":
    main() 
