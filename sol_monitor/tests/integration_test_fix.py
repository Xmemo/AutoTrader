import sys
import os
import json
import asyncio
import logging

# 添加项目根目录到 Python 路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.login import setup_logger
from modules.message_handler import extract_plain_text, filter_sol_smart_money, filter_sol_golden_dog
from modules.contract_extractor import extract_contract_address

TARGET_BOT_ID = "your_target_bot_username_or_id"
SMART_MONEY_CHANNEL_ID = -1001111111111
GOLDEN_DOG_CHANNEL_ID = -1002222222222

logger = setup_logger()

# 模拟客户端类
class MockClient:
    """模拟Telegram客户端"""
    def __init__(self):
        self.sent_messages = []
    
    async def send_message(self, target, message):
        """模拟发送消息"""
        self.sent_messages.append((target, message))
        logger.info(f"模拟发送消息到 {target}: {message}")
        return True
    
    def is_connected(self):
        """模拟连接状态"""
        return True

async def test_with_real_data():
    """使用真实历史数据测试整个流程"""
    logger.info("开始使用真实历史数据进行集成测试")
    
    # 创建模拟客户端
    mock_client = MockClient()
    target_bot_id = TARGET_BOT_ID
    
    # 频道ID
    smart_money_channel_id = SMART_MONEY_CHANNEL_ID
    golden_dog_channel_id = GOLDEN_DOG_CHANNEL_ID
    
    try:
        # 加载聪明钱历史消息
        with open("tests/聪明钱历史消息result.json", "r", encoding="utf-8") as f:
            smart_money_data = json.load(f)
            smart_money_messages = smart_money_data.get("messages", [])
            logger.info(f"已加载聪明钱历史消息数据，共 {len(smart_money_messages)} 条")
        
        # 加载金狗信号历史消息
        with open("tests/金狗信号历史消息result.json", "r", encoding="utf-8") as f:
            golden_dog_data = json.load(f)
            golden_dog_messages = golden_dog_data.get("messages", [])
            logger.info(f"已加载金狗信号历史消息数据，共 {len(golden_dog_messages)} 条")
        
        # 处理聪明钱消息
        logger.info("开始处理聪明钱监控BOT历史消息")
        smart_money_stats = await process_messages(
            smart_money_messages,
            smart_money_channel_id,
            mock_client,
            target_bot_id,
            "聪明钱监控BOT"
        )
        
        # 处理金狗信号消息
        logger.info("开始处理金狗信号历史消息")
        golden_dog_stats = await process_messages(
            golden_dog_messages,
            golden_dog_channel_id,
            mock_client,
            target_bot_id,
            "金狗信号"
        )
        
        # 显示总体统计
        total_processed = smart_money_stats['processed'] + golden_dog_stats['processed']
        total_filtered = smart_money_stats['filtered'] + golden_dog_stats['filtered']
        total_contracts = smart_money_stats['contracts'] + golden_dog_stats['contracts']
        
        logger.info("\n=== 总体统计信息 ===")
        logger.info(f"总处理消息数: {total_processed}")
        logger.info(f"符合条件消息数: {total_filtered}")
        logger.info(f"提取合约地址数: {total_contracts}")
        logger.info(f"发送到目标机器人的消息数: {len(mock_client.sent_messages)}")
        
        # 显示部分发送的合约地址
        if mock_client.sent_messages:
            logger.info("\n发送的前5个合约地址样本:")
            for i, (target, message) in enumerate(mock_client.sent_messages[:5]):
                logger.info(f"{i+1}. {message}")
        
        return smart_money_stats, golden_dog_stats, mock_client.sent_messages
        
    except Exception as e:
        logger.error(f"处理历史消息数据时出错: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        return None, None, []

async def process_messages(messages, channel_id, client, target_bot_id, channel_name, max_messages=100):
    """
    处理消息列表
    :param messages: 消息列表
    :param channel_id: 频道ID
    :param client: 客户端
    :param target_bot_id: 目标机器人ID
    :param channel_name: 频道名称
    :param max_messages: 最大处理消息数
    :return: 统计信息
    """
    stats = {
        'processed': 0,  # 处理的消息总数
        'filtered': 0,   # 符合条件的消息数
        'contracts': 0   # 提取的合约地址数
    }
    
    # 限制处理的消息数量
    process_count = min(len(messages), max_messages)
    logger.info(f"将处理 {process_count}/{len(messages)} 条 {channel_name} 消息")
    
    # 处理消息
    for i, msg in enumerate(messages[:process_count]):
        if i % 10 == 0:
            logger.info(f"已处理 {i}/{process_count} 条消息...")
        
        # 获取消息文本
        text_data = msg.get("text", "")
        if not text_data:
            continue
        
        # 提取纯文本
        message_text = extract_plain_text(text_data)
        if not message_text:
            continue
        
        stats['processed'] += 1
        
        try:
            # 根据频道ID筛选消息
            meets_criteria = False
            if channel_id == SMART_MONEY_CHANNEL_ID:
                meets_criteria, filter_info = filter_sol_smart_money(message_text)
            elif channel_id == GOLDEN_DOG_CHANNEL_ID:
                meets_criteria, filter_info = filter_sol_golden_dog(message_text)
            
            if meets_criteria:
                stats['filtered'] += 1
                logger.debug(f"消息符合条件: {filter_info}")
                
                # 提取合约地址
                contract_address = extract_contract_address(message_text, channel_id)
                if contract_address:
                    stats['contracts'] += 1
                    # 发送合约地址到目标机器人
                    await client.send_message(target_bot_id, contract_address)
        except Exception as e:
            logger.error(f"处理消息时出错: {str(e)}")
    
    # 显示处理统计
    logger.info(f"\n{channel_name} 处理统计:")
    logger.info(f"总处理消息: {stats['processed']}")
    logger.info(f"符合条件消息: {stats['filtered']}")
    logger.info(f"提取合约地址: {stats['contracts']}")
    
    return stats

if __name__ == "__main__":
    # 运行测试
    asyncio.run(test_with_real_data()) 
