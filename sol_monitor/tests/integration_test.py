import sys
import os
import json
import asyncio
import logging

# 添加项目根目录到 Python 路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.login import setup_logger, telegram_login
from modules.message_handler import filter_sol_smart_money, filter_sol_golden_dog
from modules.contract_extractor import extract_contract_address
from modules.channel_monitor import ChannelMonitor

TARGET_BOT_ID = "your_target_bot_username_or_id"
SMART_MONEY_CHANNEL_ID = -1001111111111
GOLDEN_DOG_CHANNEL_ID = -1002222222222

# 模拟Telegram消息事件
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
    
    async def start(self):
        """模拟启动客户端"""
        logger.info("模拟客户端已启动")
        return self
    
    async def is_user_authorized(self):
        """模拟用户授权"""
        return True
    
    def is_connected(self):
        """模拟连接状态"""
        return True

def extract_plain_text(text_data):
    """从复杂的文本字段结构中提取纯文本"""
    if isinstance(text_data, str):
        return text_data
    elif isinstance(text_data, list):
        result = ""
        for item in text_data:
            if isinstance(item, str):
                result += item
            elif isinstance(item, dict):
                if "text" in item:
                    result += item["text"]
        return result
    elif isinstance(text_data, dict) and "text_entities" in text_data:
        # 处理text_entities字段
        result = ""
        for entity in text_data["text_entities"]:
            if "text" in entity:
                result += entity["text"]
        return result
    return ""

async def test_with_real_data():
    """使用真实历史数据测试整个流程"""
    logger.info("开始使用真实历史数据进行集成测试")
    
    # 创建模拟客户端
    mock_client = MockClient()
    
    # 创建频道监控器
    monitor = ChannelMonitor(mock_client, TARGET_BOT_ID)
    
    # 添加目标频道
    smart_money_channel_id = SMART_MONEY_CHANNEL_ID
    golden_dog_channel_id = GOLDEN_DOG_CHANNEL_ID
    
    monitor.add_channel(smart_money_channel_id)
    monitor.add_channel(golden_dog_channel_id)
    
    # 加载历史消息数据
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
        
        # 处理聪明钱历史消息
        await process_channel_messages(smart_money_messages, smart_money_channel_id, mock_client, "聪明钱监控BOT")
        
        # 处理金狗信号历史消息
        await process_channel_messages(golden_dog_messages, golden_dog_channel_id, mock_client, "金狗信号")
        
        # 显示统计信息
        logger.info(f"发送到目标机器人的消息数量: {len(mock_client.sent_messages)}")
        
        # 显示部分发送的合约地址
        if mock_client.sent_messages:
            logger.info("发送的前5个合约地址样本:")
            for i, (target, message) in enumerate(mock_client.sent_messages[:5]):
                logger.info(f"{i+1}. {message}")
        
    except Exception as e:
        logger.error(f"处理历史消息数据时出错: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())

async def process_channel_messages(messages, channel_id, client, channel_name):
    """处理特定频道的消息"""
    logger.info(f"开始处理 {channel_name} 历史消息")
    
    total_messages = len(messages)
    processed_count = 0
    filtered_count = 0
    contract_count = 0
    
    # 为了测试性能，我们限制处理的消息数量
    max_messages = min(100, total_messages)
    
    # 直接处理消息文本内容
    for i in range(max_messages):
        if i % 10 == 0:
            logger.info(f"已处理 {i}/{max_messages} 条消息...")
        
        if i >= len(messages):
            break
            
        msg = messages[i]
        
        # 获取消息文本
        text_data = msg.get("text", "")
        if not text_data:
            continue
            
        # 提取纯文本
        message_text = extract_plain_text(text_data)
        if not message_text:
            continue
        
        processed_count += 1
        
        try:
            # 根据频道类型进行筛选
            meets_criteria = False
            if channel_id == SMART_MONEY_CHANNEL_ID:
                meets_criteria, filter_info = filter_sol_smart_money(message_text)
            elif channel_id == GOLDEN_DOG_CHANNEL_ID:
                meets_criteria, filter_info = filter_sol_golden_dog(message_text)
            
            if meets_criteria:
                filtered_count += 1
                contract_address = extract_contract_address(message_text, channel_id)
                if contract_address:
                    contract_count += 1
                    # 模拟发送合约地址到目标机器人
                    await client.send_message(TARGET_BOT_ID, contract_address)
        except Exception as e:
            logger.error(f"处理消息时出错: {str(e)}")
    
    logger.info(f"{channel_name} 处理统计:")
    logger.info(f"总处理消息: {processed_count}")
    logger.info(f"符合条件消息: {filtered_count}")
    logger.info(f"提取合约地址: {contract_count}")

if __name__ == "__main__":
    # 设置日志
    logger = setup_logger()
    
    # 运行测试
    asyncio.run(test_with_real_data()) 
