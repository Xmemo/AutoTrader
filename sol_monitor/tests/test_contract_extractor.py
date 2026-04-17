import sys
import os
import logging

# 添加项目根目录到 Python 路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.login import setup_logger
from modules.contract_extractor import (
    extract_contract_from_sol_smart_money,
    extract_contract_from_sol_golden_dog,
    extract_contract_address
)

SMART_MONEY_CHANNEL_ID = -1001111111111
GOLDEN_DOG_CHANNEL_ID = -1002222222222
SAMPLE_CONTRACT_ADDRESS = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"  # synthetic placeholder

def test_extract_from_sol_smart_money():
    """测试从聪明钱监控BOT消息中提取合约地址"""
    logger.info("测试从聪明钱监控BOT消息中提取合约地址")
    
    # 测试用例1 - 正常消息
    test_message1 = """
    🟩购买
    ⚔️金额: 0.53 SOL
    💊CA：AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
    💄代币: xxx
    
    总计聪明钱： 5
    总计🟩🟥：10次 123.45 SOL 💙：75% 🎲： 30 min
    """
    
    result1 = extract_contract_from_sol_smart_money(test_message1)
    logger.info(f"测试用例1结果: {result1}")
    assert result1 == SAMPLE_CONTRACT_ADDRESS
    
    # 测试用例2 - 无合约地址
    test_message2 = """
    🟩购买
    ⚔️金额: 0.53 SOL
    💄代币: xxx
    
    总计聪明钱： 5
    总计🟩🟥：10次 123.45 SOL 💙：75% 🎲： 30 min
    """
    
    result2 = extract_contract_from_sol_smart_money(test_message2)
    logger.info(f"测试用例2结果: {result2}")
    assert result2 is None
    
    # 测试用例3 - 非标准格式
    test_message3 = """
    随机文本
    CA: 不是合约地址
    """
    
    result3 = extract_contract_from_sol_smart_money(test_message3)
    logger.info(f"测试用例3结果: {result3}")
    assert result3 is None
    
    logger.info("聪明钱监控BOT合约提取测试完成")

def test_extract_from_sol_golden_dog():
    """测试从金狗信号消息中提取合约地址"""
    logger.info("测试从金狗信号消息中提取合约地址")
    
    # 测试用例1 - 正常消息
    test_message1 = """
    新币信号来啦 🚀 
    🌞12个聪明钱正在买它！🌞
    
    合约地址 (点击复制): AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
    
    购买金额💳    7.8 SOL
    """
    
    result1 = extract_contract_from_sol_golden_dog(test_message1)
    logger.info(f"测试用例1结果: {result1}")
    assert result1 == SAMPLE_CONTRACT_ADDRESS
    
    # 测试用例2 - 无合约地址
    test_message2 = """
    新币信号来啦 🚀 
    🌞12个聪明钱正在买它！🌞
    
    购买金额💳    7.8 SOL
    """
    
    result2 = extract_contract_from_sol_golden_dog(test_message2)
    logger.info(f"测试用例2结果: {result2}")
    assert result2 is None
    
    # 测试用例3 - 非标准格式
    test_message3 = """
    随机文本
    合约地址: 不是合约地址
    """
    
    result3 = extract_contract_from_sol_golden_dog(test_message3)
    logger.info(f"测试用例3结果: {result3}")
    assert result3 is None
    
    logger.info("金狗信号合约提取测试完成")

def test_extract_contract_address():
    """测试根据频道ID提取合约地址"""
    logger.info("测试根据频道ID提取合约地址")
    
    # 聪明钱监控BOT消息
    smart_money_message = """
    🟩购买
    ⚔️金额: 0.53 SOL
    💊CA：AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
    💄代币: xxx
    
    总计聪明钱： 5
    总计🟩🟥：10次 123.45 SOL 💙：75% 🎲： 30 min
    """
    
    # 金狗信号消息
    golden_dog_message = """
    新币信号来啦 🚀 
    🌞12个聪明钱正在买它！🌞
    
    合约地址 (点击复制): AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
    
    购买金额💳    7.8 SOL
    """
    
    # 测试聪明钱监控BOT
    result1 = extract_contract_address(smart_money_message, SMART_MONEY_CHANNEL_ID)
    logger.info(f"聪明钱监控BOT结果: {result1}")
    assert result1 == SAMPLE_CONTRACT_ADDRESS
    
    # 测试金狗信号
    result2 = extract_contract_address(golden_dog_message, GOLDEN_DOG_CHANNEL_ID)
    logger.info(f"金狗信号结果: {result2}")
    assert result2 == SAMPLE_CONTRACT_ADDRESS
    
    # 测试未知频道
    result3 = extract_contract_address(smart_money_message, 12345)
    logger.info(f"未知频道结果: {result3}")
    assert result3 is None
    
    logger.info("频道ID提取测试完成")

if __name__ == "__main__":
    # 设置日志
    logger = setup_logger()
    logger.info("开始测试合约地址提取模块")
    
    # 运行测试
    try:
        test_extract_from_sol_smart_money()
        test_extract_from_sol_golden_dog()
        test_extract_contract_address()
        logger.info("所有合约地址提取测试通过")
    except AssertionError as e:
        logger.error(f"测试断言失败: {str(e)}")
    except Exception as e:
        logger.error(f"测试过程出错: {str(e)}")
    
    logger.info("合约地址提取模块测试完成") 
