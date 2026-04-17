import sys
import os
import asyncio
import logging # 添加 logging 导入

# 添加项目根目录到 Python 路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.login import setup_logger
from modules.message_handler import filter_sol_smart_money_new_rules, filter_sol_golden_dog

SAMPLE_CONTRACT_ADDRESS = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"  # synthetic placeholder

class MockEvent:
    """模拟消息事件类"""
    def __init__(self, chat_id, message_id, raw_text):
        self.chat_id = chat_id
        self.message = MockMessage(message_id, raw_text)
        self.raw_text = raw_text

class MockMessage:
    """模拟消息类"""
    def __init__(self, message_id, raw_text):
        self.id = message_id
        self.raw_text = raw_text

def test_filter_sol_smart_money_new_rules():
    """测试新的聪明钱监控BOT的消息筛选规则"""
    logger.info("测试新的聪明钱监控BOT的消息筛选规则 (a >= 4 and metric >= 1.6)")

    # 测试用例 1: 符合条件 (a=5, d=100, e=20, f=0.8 => metric = 1 - 20/100 + 0.8 = 1.6)
    test_message1 = """
    一些前置信息...
    总计聪明钱： 5
    总计🟩🟥： 10/20次 100 / 20 SOL 💙： 80.0%
    其他信息...
    """
    meets_criteria1, info1 = filter_sol_smart_money_new_rules(test_message1)
    logger.info(f"测试用例1 (符合条件): {meets_criteria1}, 信息: {info1}")
    assert meets_criteria1 is True
    assert 'metric=1.6000' in info1 # 检查计算出的 metric 值

    # 测试用例 2: 不符合条件 (a=3, metric=1.6)
    test_message2 = """
    一些前置信息...
    总计聪明钱： 3
    总计🟩🟥： 10/20次 100 / 20 SOL 💙： 80.0%
    其他信息...
    """
    meets_criteria2, info2 = filter_sol_smart_money_new_rules(test_message2)
    logger.info(f"测试用例2 (a < 4): {meets_criteria2}, 信息: {info2}")
    assert meets_criteria2 is False

    # 测试用例 3: 不符合条件 (a=5, metric=1.5 < 1.6) (d=100, e=30, f=0.8 => metric = 1 - 30/100 + 0.8 = 1.5)
    test_message3 = """
    一些前置信息...
    总计聪明钱： 5
    总计🟩🟥： 15/30次 100 / 30 SOL 💙： 80.0%
    其他信息...
    """
    meets_criteria3, info3 = filter_sol_smart_money_new_rules(test_message3)
    logger.info(f"测试用例3 (metric < 1.6): {meets_criteria3}, 信息: {info3}")
    assert meets_criteria3 is False
    assert 'metric=1.5000' in info3 # 检查计算出的 metric 值

    # 测试用例 4: 符合条件 (边界 a=4, metric=1.7 >= 1.6) (d=100, e=10, f=0.8 => metric = 1 - 10/100 + 0.8 = 1.7)
    test_message4 = """
    一些前置信息...
    总计聪明钱： 4
    总计🟩🟥： 5/10次 100 / 10 SOL 💙： 80.0%
    其他信息...
    """
    meets_criteria4, info4 = filter_sol_smart_money_new_rules(test_message4)
    logger.info(f"测试用例4 (边界符合条件): {meets_criteria4}, 信息: {info4}")
    assert meets_criteria4 is True
    assert 'metric=1.7000' in info4

    # 测试用例 5: 不符合条件 (格式不匹配 - 缺少 a)
    test_message5 = """
    总计🟩🟥： 5/10次 100 / 10 SOL 💙： 80.0%
    """
    meets_criteria5, info5 = filter_sol_smart_money_new_rules(test_message5)
    logger.info(f"测试用例5 (格式不匹配 - 缺a): {meets_criteria5}, 信息: {info5}")
    assert meets_criteria5 is False
    assert "无法提取'a'" in info5

    # 测试用例 6: 不符合条件 (格式不匹配 - 缺少 d/e)
    test_message6 = """
    总计聪明钱： 4
    总计🟩🟥： 💙： 80.0%
    """
    meets_criteria6, info6 = filter_sol_smart_money_new_rules(test_message6)
    logger.info(f"测试用例6 (格式不匹配 - 缺d/e): {meets_criteria6}, 信息: {info6}")
    assert meets_criteria6 is False
    assert "无法提取'd/e'" in info6

    # 测试用例 7: 不符合条件 (格式不匹配 - 缺少 f)
    test_message7 = """
    总计聪明钱： 4
    总计🟩🟥： 5/10次 100 / 10 SOL
    """
    meets_criteria7, info7 = filter_sol_smart_money_new_rules(test_message7)
    logger.info(f"测试用例7 (格式不匹配 - 缺f): {meets_criteria7}, 信息: {info7}")
    assert meets_criteria7 is False
    assert "无法提取'f'" in info7

    # 测试用例 8: 符合条件 (d, e 带逗号) (a=5, d=1000, e=200, f=0.8 => metric = 1 - 200/1000 + 0.8 = 1.6)
    test_message8 = """
    总计聪明钱： 5
    总计🟩🟥： 10/20次 1,000 / 200 SOL 💙： 80.0%
    """
    meets_criteria8, info8 = filter_sol_smart_money_new_rules(test_message8)
    logger.info(f"测试用例8 (带逗号符合条件): {meets_criteria8}, 信息: {info8}")
    assert meets_criteria8 is True
    assert 'metric=1.6000' in info8

    # 测试用例 9: 不符合条件 (除零错误 d=0)
    test_message9 = """
    总计聪明钱： 5
    总计🟩🟥： 0/0次 0 / 20 SOL 💙： 80.0%
    """
    meets_criteria9, info9 = filter_sol_smart_money_new_rules(test_message9)
    logger.info(f"测试用例9 (除零错误): {meets_criteria9}, 信息: {info9}")
    assert meets_criteria9 is False
    assert '除零' in info9

    logger.info("新的聪明钱监控BOT消息筛选测试完成")

def test_filter_sol_golden_dog():
    """测试金狗信号的消息筛选"""
    logger.info("测试金狗信号的消息筛选")
    
    # 测试用例1 - 符合条件 (聪明钱>=10, 购买金额>=5 SOL)
    test_message1 = """
    新币信号来啦 🚀 
    🌞12个聪明钱正在买它！🌞
    
    合约地址 (点击复制): AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
    
    购买金额💳    7.8 SOL
    """
    
    meets_criteria1, info1 = filter_sol_golden_dog(test_message1)
    logger.info(f"测试用例1 - 符合条件: {meets_criteria1}, 信息: {info1}")
    assert meets_criteria1 is True
    
    # 测试用例2 - 不符合条件 (聪明钱<10)
    test_message2 = """
    新币信号来啦 🚀 
    🌞8个聪明钱正在买它！🌞
    
    合约地址 (点击复制): AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
    
    购买金额💳    7.8 SOL
    """
    
    meets_criteria2, info2 = filter_sol_golden_dog(test_message2)
    logger.info(f"测试用例2 - 聪明钱不足: {meets_criteria2}, 信息: {info2}")
    assert meets_criteria2 is False
    
    # 测试用例3 - 不符合条件 (购买金额<5 SOL)
    test_message3 = """
    新币信号来啦 🚀 
    🌞12个聪明钱正在买它！🌞
    
    合约地址 (点击复制): AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
    
    购买金额💳    4.5 SOL
    """
    
    meets_criteria3, info3 = filter_sol_golden_dog(test_message3)
    logger.info(f"测试用例3 - 购买金额不足: {meets_criteria3}, 信息: {info3}")
    assert meets_criteria3 is False
    
    # 测试用例4 - 不符合条件 (格式不匹配)
    test_message4 = "这是一条无效的消息"
    
    meets_criteria4, info4 = filter_sol_golden_dog(test_message4)
    logger.info(f"测试用例4 - 格式不匹配: {meets_criteria4}, 信息: {info4}")
    assert meets_criteria4 is False
    
    logger.info("金狗信号消息筛选测试完成")

if __name__ == "__main__":
    # 设置日志
    logger = setup_logger()
    logger.info("开始测试消息处理模块")
    
    # 运行测试
    try:
        test_filter_sol_smart_money_new_rules()
        test_filter_sol_golden_dog()
        logger.info("所有消息处理测试通过")
    except AssertionError as e:
        logger.error(f"测试断言失败: {str(e)}")
    except Exception as e:
        logger.error(f"测试过程出错: {str(e)}")
    
    logger.info("消息处理模块测试完成") 
