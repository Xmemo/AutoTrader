import sys
import os
import json
import asyncio
import logging
import argparse
from datetime import datetime

# 添加项目根目录到 Python 路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.login import setup_logger, telegram_login
from modules.message_handler import extract_plain_text, filter_sol_smart_money, filter_sol_golden_dog
from modules.contract_extractor import extract_contract_address

TARGET_BOT_ID = "your_target_bot_username_or_id"
SMART_MONEY_CHANNEL_ID = -1001111111111
GOLDEN_DOG_CHANNEL_ID = -1002222222222

logger = setup_logger()

async def process_and_send_message(client, message_data, channel_id, target_bot_id):
    """
    处理单条消息并发送合约地址（如果符合条件）
    :param client: Telegram客户端
    :param message_data: 消息数据
    :param channel_id: 频道ID
    :param target_bot_id: 目标机器人ID
    :return: (是否符合条件, 提取的合约地址)
    """
    # 获取消息文本
    text_data = message_data.get("text", "")
    if not text_data:
        logger.warning("消息没有文本内容")
        return False, None
    
    # 提取纯文本
    message_text = extract_plain_text(text_data)
    if not message_text:
        logger.warning("无法从消息中提取纯文本")
        return False, None
    
    logger.info(f"处理消息，ID: {message_data.get('id')}, 文本长度: {len(message_text)}")
    
    try:
        # 根据频道ID筛选消息
        meets_criteria = False
        filter_info = ""
        
        if channel_id == SMART_MONEY_CHANNEL_ID:
            meets_criteria, filter_info = filter_sol_smart_money(message_text)
            channel_name = "聪明钱监控BOT"
        elif channel_id == GOLDEN_DOG_CHANNEL_ID:
            meets_criteria, filter_info = filter_sol_golden_dog(message_text)
            channel_name = "金狗信号"
        else:
            logger.warning(f"未知频道ID: {channel_id}")
            return False, None
        
        logger.info(f"消息筛选结果 ({channel_name}): {filter_info}")
        
        if meets_criteria:
            # 提取合约地址
            contract_address = extract_contract_address(message_text, channel_id)
            
            if contract_address:
                logger.info(f"提取到合约地址: {contract_address}")
                
                # 发送合约地址到目标机器人
                if target_bot_id:
                    logger.info(f"正在发送合约地址到 {target_bot_id}...")
                    await client.send_message(target_bot_id, contract_address)
                    logger.info("合约地址发送成功!")
                else:
                    logger.warning("未指定目标机器人ID，跳过发送")
                
                return True, contract_address
            else:
                logger.warning("消息符合条件但未能提取到合约地址")
        
        return meets_criteria, None
        
    except Exception as e:
        logger.error(f"处理消息时出错: {str(e)}")
        logger.exception(e)
        return False, None

async def run_test(message_file, channel_id, target_bot_id, use_proxy=True, test_mode=True):
    """
    运行完整的测试
    :param message_file: 消息数据文件路径
    :param channel_id: 频道ID
    :param target_bot_id: 目标机器人ID
    :param use_proxy: 是否使用代理
    :param test_mode: 是否为测试模式（测试模式下仅处理前5条符合条件的消息）
    :return: 成功处理的消息数量
    """
    logger.info("=" * 50)
    logger.info(f"开始测试消息处理和发送功能: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"消息文件: {message_file}")
    channel_name = "聪明钱监控BOT" if channel_id == SMART_MONEY_CHANNEL_ID else "金狗信号" if channel_id == GOLDEN_DOG_CHANNEL_ID else f"未知频道({channel_id})"
    logger.info(f"频道: {channel_name} (ID: {channel_id})")
    logger.info(f"目标机器人: {target_bot_id}")
    
    # 使用代理配置
    proxy = None
    if use_proxy:
        proxy = ('socks5', '127.0.0.1', 7890)
        logger.info(f"使用代理: {proxy}")
    
    # 加载消息数据
    try:
        with open(message_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            messages = data.get("messages", [])
        
        logger.info(f"已加载消息数据，共 {len(messages)} 条")
        
        # 登录 Telegram
        logger.info("正在登录 Telegram...")
        api_id = int(os.environ.get("TG_API_ID", "0"))
        api_hash = os.environ.get("TG_API_HASH", "")
        phone = os.environ.get("TG_PHONE", "")
        if not api_id or not api_hash or not phone:
            logger.warning("未设置 TG_API_ID/TG_API_HASH/TG_PHONE，跳过消息发送测试")
            return 0

        client = await telegram_login(
            api_id,
            api_hash,
            phone,
            session_name='sol_monitor_test_process_send',
            proxy=proxy
        )
        
        # 确认登录成功
        if not client.is_connected():
            logger.error("Telegram 登录失败，客户端未连接")
            return 0
        
        logger.info("Telegram 登录成功")
        
        # 处理消息
        processed_count = 0
        success_count = 0
        sent_addresses = []
        
        # 确定处理的消息数量
        max_count = 10 if test_mode else len(messages)
        
        for i, msg in enumerate(messages):
            if i >= max_count:
                break
                
            processed_count += 1
            logger.info(f"处理消息 {i+1}/{max_count}...")
            
            success, contract_address = await process_and_send_message(
                client, msg, channel_id, target_bot_id
            )
            
            if success:
                success_count += 1
                if contract_address:
                    sent_addresses.append(contract_address)
                
                # 在测试模式下，如果已经找到5个成功案例，就停止处理
                if test_mode and success_count >= 5:
                    logger.info(f"已找到 {success_count} 个符合条件的消息，测试模式下停止处理")
                    break
            
            # 等待一小段时间，避免发送过快
            await asyncio.sleep(0.5)
        
        # 显示统计信息
        logger.info("\n" + "=" * 30)
        logger.info(f"处理消息总数: {processed_count}")
        logger.info(f"符合条件消息数: {success_count}")
        logger.info(f"发送合约地址数: {len(sent_addresses)}")
        
        if sent_addresses:
            logger.info("\n发送的合约地址:")
            for i, addr in enumerate(sent_addresses):
                logger.info(f"{i+1}. {addr}")
        
        # 断开连接
        await client.disconnect()
        logger.info("测试完成，客户端已断开连接")
        
        return success_count
        
    except Exception as e:
        logger.error(f"测试过程中出错: {str(e)}")
        logger.exception(e)
        return 0

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='测试消息处理和发送功能')
    parser.add_argument('--file', type=str, default="tests/聪明钱历史消息result.json", help='消息数据文件路径')
    parser.add_argument('--channel', type=int, default=SMART_MONEY_CHANNEL_ID, help='频道ID')
    parser.add_argument('--bot', type=str, default=TARGET_BOT_ID, help='目标机器人ID')
    parser.add_argument('--no-proxy', action='store_true', help='不使用代理')
    parser.add_argument('--full', action='store_true', help='完整测试模式，处理所有消息')
    return parser.parse_args()

async def main():
    """主函数"""
    args = parse_args()
    
    # 执行测试
    success_count = await run_test(
        message_file=args.file,
        channel_id=args.channel,
        target_bot_id=args.bot,
        use_proxy=not args.no_proxy,
        test_mode=not args.full
    )
    
    # 显示测试结果
    if success_count > 0:
        logger.info(f"===== 测试成功，成功处理并发送 {success_count} 条消息 =====")
    else:
        logger.error("xxxxx 测试失败，没有成功处理和发送消息 xxxxx")
    
    return 0 if success_count > 0 else 1

if __name__ == "__main__":
    # 运行测试
    exit_code = asyncio.run(main())
    sys.exit(exit_code) 
