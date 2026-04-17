#!/usr/bin/env python3
# run_test_lr.py - 测试逻辑回归模型加载和使用
"""
此脚本用于测试逻辑回归模型的加载和使用，验证模型基础特征提取和预测是否正常工作。
"""
import os
import sys
import logging
import joblib
import numpy as np

# 添加当前目录到系统路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入模块
from modules.message_handler import (
    extract_base_features, calculate_derived_features, 
    prepare_features_for_model, FEATURE_ORDER
)

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger('test_lr')

# 模型路径
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "models", "optimized_logistic_regression_model.joblib")

# 测试消息样本
TEST_MESSAGE = """
合约地址:
# synthetic placeholder, not a real wallet or contract address
AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA

🌞41个聪明钱正在买它！🌞

总计聪明钱: 41
名字: MER/SOL MER/USDC
首次出现: 13:22:27 (12min)
最低价格: 0.0217 USDC
当前价格: 0.0311 USDC
当前涨幅: 43.5 %
总计🟩🟥: 36/9次   15.1/1.9SOL   💙: 48%   🎲: 12.3min
盈利倍数: 6.8

购买链接:
https://raydium.io/
"""

def test_load_model():
    """测试加载逻辑回归模型"""
    try:
        logger.info(f"尝试从 {MODEL_PATH} 加载逻辑回归模型...")
        model = joblib.load(MODEL_PATH)
        logger.info(f"成功加载模型: {type(model)}")
        return model
    except Exception as e:
        logger.error(f"加载模型失败: {e}")
        return None

def test_feature_extraction():
    """测试特征提取过程"""
    logger.info("测试特征提取...")
    
    # 提取基础特征
    base_features = extract_base_features(TEST_MESSAGE)
    if base_features:
        logger.info(f"基础特征提取成功: {base_features}")
        
        # 计算衍生特征
        derived_features = calculate_derived_features(base_features)
        if derived_features:
            logger.info(f"衍生特征计算成功: {derived_features}")
            
            # 准备模型输入
            model_input = prepare_features_for_model(base_features, derived_features)
            if model_input is not None:
                logger.info(f"模型输入特征形状: {model_input.shape}")
                logger.info(f"特征顺序: {FEATURE_ORDER}")
                return model_input
    
    logger.error("特征提取失败")
    return None

def test_model_prediction(model, features):
    """测试模型预测"""
    if model is None or features is None:
        logger.error("无法进行预测: 模型或特征为空")
        return
    
    try:
        # 进行预测
        prediction = model.predict(features)
        probability = model.predict_proba(features)
        
        logger.info(f"预测结果: {prediction[0]} (类型: {type(prediction[0])})")
        logger.info(f"预测概率: {probability[0]}")
        
        # 解释预测结果
        result = "盈利" if prediction[0] == 1 else "不盈利"
        confidence = probability[0][1] if prediction[0] == 1 else probability[0][0]
        logger.info(f"预测解释: 该交易 {result}，置信度为 {confidence:.2f}")
        
        return prediction[0], probability[0]
    except Exception as e:
        logger.error(f"预测过程中出错: {e}")
        return None, None

def main():
    """主函数"""
    logger.info("开始测试逻辑回归模型...")
    
    # 1. 加载模型
    model = test_load_model()
    if model is None:
        logger.error("测试失败: 无法加载模型")
        return 1
    
    # 2. 测试特征提取
    features = test_feature_extraction()
    if features is None:
        logger.error("测试失败: 特征提取错误")
        return 1
    
    # 3. 测试模型预测
    prediction, probability = test_model_prediction(model, features)
    if prediction is None:
        logger.error("测试失败: 预测错误")
        return 1
    
    logger.info("逻辑回归模型测试完成！")
    return 0

if __name__ == "__main__":
    sys.exit(main()) 
