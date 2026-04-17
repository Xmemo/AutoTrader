#!/usr/bin/env python3
# csv_backtest.py
"""
使用真实样本CSV数据对模型进行回测
"""
import pandas as pd
import numpy as np
import joblib
import logging
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

# --- 配置 ---
CSV_FILE_PATH = 'extracted_smart_money_data.csv'
MODEL_FILE_PATH = 'sol_monitor/models/final_gb_model.joblib'  # 使用现有模型文件
PROFITABLE_THRESHOLD = 2.0  # 定义盈利倍数阈值
LR_MODEL_PATH = 'sol_monitor/models/optimized_logistic_regression_model.joblib'
HIGH_PROFIT_THRESHOLD = 5.0  # 高盈利阈值

# --- 日志配置 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger('csv_backtest')

def create_features_for_gb(df):
    """
    为梯度提升模型创建所需的特征
    """
    tsm = df['Total_Smart_Money']
    sb = df['SB']
    bh = df['Total_Blue_Heart_Percent1']
    
    features = pd.DataFrame(index=df.index)
    
    # GB模型需要的特征
    features['TSM_div_SB'] = tsm / (sb + 1e-9)
    features['TSM_div_BlueHeart'] = tsm / (bh + 1e-9)
    features['SB_div_BlueHeart'] = sb / (bh + 1e-9)
    features['TSM_mul_SB'] = tsm * sb
    features['TSM_mul_BlueHeart'] = tsm * bh
    features['SB_mul_BlueHeart'] = sb * bh
    features['TSM_plus_SB'] = tsm + sb
    features['TSM_plus_BlueHeart'] = tsm + bh
    features['SB_plus_BlueHeart'] = sb + bh
    features['TSM_minus_SB'] = tsm - sb
    features['SB_minus_TSM'] = sb - tsm
    features['TSM_minus_BlueHeart'] = tsm - bh
    features['BlueHeart_minus_TSM'] = bh - tsm
    features['SB_minus_BlueHeart'] = sb - bh
    features['BlueHeart_minus_SB'] = bh - sb
    
    # 添加原始特征
    features['Total_Smart_Money'] = tsm
    features['SB'] = sb
    features['Total_Blue_Heart_Percent1'] = bh
    
    return features

def create_features_for_lr(df):
    """
    为逻辑回归模型创建所需的特征
    """
    tsm = df['Total_Smart_Money']
    sb = df['SB']
    bh = df['Total_Blue_Heart_Percent1']
    
    # 创建高盈利标志
    is_high_profit = (df['盈利倍数'] >= HIGH_PROFIT_THRESHOLD).astype(int)
    
    features = pd.DataFrame(index=df.index)
    
    # LR模型需要的特征
    features['TSM_squared'] = tsm ** 2
    features['SB_squared'] = sb ** 2
    features['BlueHeart_squared'] = bh ** 2
    features['is_high_profit'] = is_high_profit
    
    # 高盈利相关的特征
    weight_high_profit = np.where(is_high_profit == 1, 5, 1)
    
    features['TSM_high_profit_ratio'] = tsm * is_high_profit / (weight_high_profit + 1e-9)
    features['BlueHeart_high_profit_ratio'] = bh * is_high_profit / (weight_high_profit + 1e-9)
    features['TSM_SB_high_profit_ratio'] = tsm * sb * is_high_profit / (weight_high_profit + 1e-9)
    features['high_profit_weight'] = weight_high_profit
    features['high_profit_blue_heart'] = bh * is_high_profit
    
    # 多项式特征
    features['poly_0'] = tsm  # TSM
    features['poly_1'] = sb   # SB
    features['poly_2'] = bh   # BlueHeart
    features['poly_3'] = tsm * sb  # TSM * SB
    features['poly_4'] = tsm * bh  # TSM * BlueHeart
    features['poly_5'] = sb * bh   # SB * BlueHeart
    
    return features

def run_csv_backtest():
    """使用CSV文件中的真实样本回测模型"""
    logger.info("开始使用CSV数据进行回测...")
    
    # 1. 加载CSV数据
    try:
        df = pd.read_csv(CSV_FILE_PATH)
        logger.info(f"加载了 {len(df)} 行数据")
        
        # 检查必要的列是否存在
        required_cols = ['Total_Smart_Money', 'SB', 'Total_Blue_Heart_Percent1', '盈利倍数']
        for col in required_cols:
            if col not in df.columns:
                logger.error(f"CSV文件缺少必要的列: {col}")
                return
        
        # 数据类型转换
        logger.info("转换数据类型...")
        # 查看每列的数据类型
        logger.info(f"列数据类型: \n{df.dtypes}")
        
        # 确保所有计算列都是数值类型
        numeric_cols = ['Total_Smart_Money', 'SB', 'Total_Blue_Heart_Percent1', '盈利倍数']
        for col in numeric_cols:
            # 查看是否有非数值
            if df[col].dtype == 'object':
                logger.info(f"列 {col} 包含非数值数据，尝试转换...")
                # 查看几个示例值
                logger.info(f"{col} 示例值: {df[col].head(5).tolist()}")
                # 移除百分号并转换为浮点数
                if col == 'SB' or col == 'Total_Blue_Heart_Percent1':
                    df[col] = df[col].astype(str).str.replace('%', '').astype(float) / 100
                else:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            else:
                logger.info(f"列 {col} 已经是数值类型: {df[col].dtype}")
                
            # 检查是否有缺失值
            missing = df[col].isna().sum()
            if missing > 0:
                logger.warning(f"列 {col} 有 {missing} 个缺失值")
        
        # 清理数据
        df = df.dropna(subset=numeric_cols)
        logger.info(f"清理后剩余 {len(df)} 行数据")
        
        # 创建目标变量
        df['is_profitable'] = (df['盈利倍数'] >= PROFITABLE_THRESHOLD).astype(int)
        logger.info(f"目标变量分布:\n{df['is_profitable'].value_counts(normalize=True)}")
        
    except FileNotFoundError:
        logger.error(f"CSV文件未找到: {CSV_FILE_PATH}")
        return
    except Exception as e:
        logger.error(f"加载或处理CSV文件时出错: {e}")
        return
    
    # 2. 加载模型
    try:
        models = {}
        
        # 尝试加载梯度提升模型
        try:
            gb_model = joblib.load(MODEL_FILE_PATH)
            logger.info(f"加载了GB模型: {MODEL_FILE_PATH}")
            # 检查模型是否有需要的属性
            if hasattr(gb_model, 'feature_names_in_'):
                models['GB'] = {
                    'model': gb_model,
                    'features': create_features_for_gb(df),
                    'feature_names': gb_model.feature_names_in_.tolist()
                }
                logger.info(f"GB模型需要的特征: {gb_model.feature_names_in_.tolist()}")
            else:
                logger.warning("GB模型缺少feature_names_in_属性，无法确定需要的特征")
        except:
            logger.warning(f"无法加载GB模型: {MODEL_FILE_PATH}")
        
        # 尝试加载逻辑回归模型
        try:
            lr_model = joblib.load(LR_MODEL_PATH)
            logger.info(f"加载了LR模型: {LR_MODEL_PATH}")
            # 检查模型是否有需要的属性
            if hasattr(lr_model, 'feature_names_in_'):
                models['LR'] = {
                    'model': lr_model,
                    'features': create_features_for_lr(df),
                    'feature_names': lr_model.feature_names_in_.tolist()
                }
                logger.info(f"LR模型需要的特征: {lr_model.feature_names_in_.tolist()}")
            else:
                logger.warning("LR模型缺少feature_names_in_属性，无法确定需要的特征")
        except:
            logger.warning(f"无法加载LR模型: {LR_MODEL_PATH}")
            
        if not models:
            logger.error("没有成功加载任何模型")
            return
            
    except Exception as e:
        logger.error(f"加载模型时出错: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return
    
    # 4. 进行预测和评估
    y = df['is_profitable']
    
    for model_name, model_info in models.items():
        try:
            model = model_info['model']
            features_df = model_info['features']
            feature_names = model_info['feature_names']
            
            # 检查特征是否都存在
            missing_features = [f for f in feature_names if f not in features_df.columns]
            if missing_features:
                logger.warning(f"模型 {model_name} 需要的特征中有 {len(missing_features)} 个在数据中不存在: {missing_features}")
                continue
            
            # 使用模型所需的特征列
            X_model = features_df[feature_names]
            
            # 处理可能的无穷大值
            X_model = X_model.replace([np.inf, -np.inf], np.nan)
            X_model = X_model.fillna(0)
            
            # 预测
            y_pred = model.predict(X_model)
            
            # 计算混淆矩阵和指标
            tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
            accuracy = accuracy_score(y, y_pred)
            precision = precision_score(y, y_pred, zero_division=0)
            recall = recall_score(y, y_pred, zero_division=0)
            f1 = f1_score(y, y_pred, zero_division=0)
            
            # 输出结果
            logger.info(f"\n--- {model_name} 模型评估结果 ---")
            logger.info(f"准确率 (Accuracy): {accuracy:.4f}")
            logger.info(f"精确率 (Precision): {precision:.4f}")
            logger.info(f"召回率 (Recall): {recall:.4f}")
            logger.info(f"F1 分数: {f1:.4f}")
            logger.info(f"混淆矩阵:")
            logger.info(f"真阴性 (TN): {tn} (正确预测不盈利)")
            logger.info(f"假阳性 (FP): {fp} (错误预测盈利 - I类错误)")
            logger.info(f"假阴性 (FN): {fn} (错误预测不盈利 - II类错误)")
            logger.info(f"真阳性 (TP): {tp} (正确预测盈利)")
            
            # 尝试获取特征重要性
            if hasattr(model, 'feature_importances_'):
                # 直接获取特征重要性
                importances = model.feature_importances_
                feature_importance = pd.DataFrame({
                    'feature': feature_names,
                    'importance': importances
                }).sort_values('importance', ascending=False)
                
                logger.info(f"\n特征重要性 (前10个):")
                logger.info(feature_importance.head(10).to_string(index=False))
            elif hasattr(model, 'coef_'):
                # 对于线性模型，系数大小可以表示重要性
                importances = abs(model.coef_[0])
                feature_importance = pd.DataFrame({
                    'feature': feature_names,
                    'importance': importances
                }).sort_values('importance', ascending=False)
                
                logger.info(f"\n特征重要性 (前10个):")
                logger.info(feature_importance.head(10).to_string(index=False))
                
        except Exception as e:
            logger.error(f"{model_name} 模型预测和评估时出错: {e}")
            import traceback
            logger.error(traceback.format_exc())
    
    logger.info("CSV回测完成")

if __name__ == "__main__":
    run_csv_backtest() 