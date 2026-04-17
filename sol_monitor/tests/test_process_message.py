import sys
import os
import json
import asyncio
import logging

# 添加项目根目录到 Python 路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.login import setup_logger
from modules.message_handler import extract_plain_text, filter_sol_smart_money, filter_sol_golden_dog

logger = setup_logger()

def test_extract_plain_text():
    """测试从复杂结构中提取纯文本的功能"""
    logger.info("测试 extract_plain_text 函数")
    
    # 测试用例1：普通字符串
    test1 = "这是一个普通字符串"
    result1 = extract_plain_text(test1)
    logger.info(f"测试1 - 普通字符串: {result1}")
    assert result1 == test1
    
    # 测试用例2：字典格式
    test2 = {"text": "这是字典中的文本"}
    result2 = extract_plain_text(test2)
    logger.info(f"测试2 - 字典格式: {result2}")
    assert result2 == "这是字典中的文本"
    
    # 测试用例3：列表格式（复杂结构）
    test3 = [
        "第一部分",
        {"text": "第二部分"},
        {"other_key": "不会被提取"},
        {"text": "第三部分"}
    ]
    result3 = extract_plain_text(test3)
    logger.info(f"测试3 - 列表格式: {result3}")
    assert result3 == "第一部分第二部分第三部分"
    
    logger.info("extract_plain_text 测试通过")

def load_sample_messages():
    """从历史消息数据中加载样本消息"""
    try:
        # 加载聪明钱历史消息
        with open("tests/聪明钱历史消息result.json", "r", encoding="utf-8") as f:
            smart_money_data = json.load(f)
            smart_money_messages = smart_money_data.get("messages", [])[:5]  # 只取前5条
            
        # 加载金狗信号历史消息
        with open("tests/金狗信号历史消息result.json", "r", encoding="utf-8") as f:
            golden_dog_data = json.load(f)
            golden_dog_messages = golden_dog_data.get("messages", [])[:5]  # 只取前5条
            
        return smart_money_messages, golden_dog_messages
    except Exception as e:
        logger.error(f"加载样本消息时出错: {str(e)}")
        return [], []

def test_process_real_messages():
    """测试处理真实消息格式"""
    logger.info("测试处理真实消息格式")
    
    smart_money_messages, golden_dog_messages = load_sample_messages()
    
    if not smart_money_messages or not golden_dog_messages:
        logger.error("未能加载样本消息，跳过测试")
        return
    
    # 测试处理聪明钱消息
    logger.info("测试处理聪明钱消息:")
    for i, msg in enumerate(smart_money_messages):
        text_data = msg.get("text", "")
        if not text_data:
            continue
            
        # 提取纯文本
        plain_text = extract_plain_text(text_data)
        logger.info(f"消息 {i+1} 提取文本长度: {len(plain_text)}")
        
        # 测试筛选功能
        meets_criteria, info = filter_sol_smart_money(plain_text)
        logger.info(f"消息 {i+1} 筛选结果: {meets_criteria}, 信息: {info}")
    
    # 测试处理金狗信号消息
    logger.info("\n测试处理金狗信号消息:")
    for i, msg in enumerate(golden_dog_messages):
        text_data = msg.get("text", "")
        if not text_data:
            continue
            
        # 提取纯文本
        plain_text = extract_plain_text(text_data)
        logger.info(f"消息 {i+1} 提取文本长度: {len(plain_text)}")
        
        # 测试筛选功能
        meets_criteria, info = filter_sol_golden_dog(plain_text)
        logger.info(f"消息 {i+1} 筛选结果: {meets_criteria}, 信息: {info}")
    
    logger.info("真实消息处理测试完成")

if __name__ == "__main__":
    # 运行测试
    test_extract_plain_text()
    test_process_real_messages() 