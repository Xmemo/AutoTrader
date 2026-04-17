import asyncio
import logging
import os
import sys
import signal
import time
from datetime import datetime, timedelta

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from modules.login import telegram_login, setup_logger
from modules.channel_monitor import ChannelMonitor

TARGET_BOT_ID = "your_target_bot_username_or_id"
SMART_MONEY_CHANNEL_ID = -1001111111111
GOLDEN_DOG_CHANNEL_ID = -1002222222222

# 设置日志
logger = setup_logger(logging.INFO)

# 全局变量
running = True
client = None
monitor = None
start_time = None

# 配置
CONFIG = {
    'api_id': int(os.environ.get("TG_API_ID", "0")),
    'api_hash': os.environ.get("TG_API_HASH", ""),
    'phone': os.environ.get("TG_PHONE", ""),
    'proxy': {
        'type': 'socks5',
        'addr': os.environ.get("TG_PROXY_HOST", '127.0.0.1'),
        'port': int(os.environ.get("TG_PROXY_PORT", '7890'))
    },
    'target_bot_id': TARGET_BOT_ID,
    'channels': [SMART_MONEY_CHANNEL_ID, GOLDEN_DOG_CHANNEL_ID],
    'session_name': 'continuous_test',
    'test_duration': int(os.environ.get('TEST_DURATION', 3600))  # 默认运行1小时
}

def signal_handler(sig, frame):
    """处理中断信号"""
    global running
    logger.info("收到中断信号，准备退出...")
    running = False

async def status_reporter():
    """定期报告状态"""
    global start_time, monitor
    
    while running:
        try:
            # 计算运行时间
            current_time = datetime.now()
            elapsed = current_time - start_time
            hours, remainder = divmod(elapsed.total_seconds(), 3600)
            minutes, seconds = divmod(remainder, 60)
            
            logger.info(f"持续运行时间: {int(hours)}小时 {int(minutes)}分钟 {int(seconds)}秒")
            
            if monitor:
                logger.info(f"连接状态: {'已连接' if client.is_connected() else '未连接'}")
                last_msg_time = monitor.last_message_time
                time_since_last_msg = current_time - last_msg_time
                logger.info(f"距离上次收到消息: {time_since_last_msg.total_seconds():.1f}秒")
                monitor.display_stats()
            
            # 每10分钟报告一次
            await asyncio.sleep(600)
            
        except Exception as e:
            logger.error(f"状态报告错误: {str(e)}")
            await asyncio.sleep(60)

async def main():
    """主函数"""
    global client, monitor, running, start_time
    
    # 注册信号处理器
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    logger.info("===== 开始持续监控测试 =====")
    
    # 记录开始时间
    start_time = datetime.now()
    
    try:
        # 设置代理
        proxy = None
        if CONFIG.get('proxy'):
            proxy_config = CONFIG['proxy']
            proxy = (proxy_config['type'], proxy_config['addr'], proxy_config['port'])
            logger.info(f"使用代理: {proxy}")
        
        # 登录 Telegram
        logger.info("开始登录Telegram...")
        client = await telegram_login(
            CONFIG['api_id'], 
            CONFIG['api_hash'], 
            CONFIG['phone'], 
            session_name=CONFIG.get('session_name', 'continuous_test'),
            proxy=proxy
        )
        
        logger.info("登录成功，创建监控器...")
        
        # 创建监控器
        monitor = ChannelMonitor(client, CONFIG.get('target_bot_id'))
        
        # 添加频道
        for channel_id in CONFIG.get('channels', []):
            monitor.add_channel(channel_id)
        
        # 启动状态报告器
        asyncio.create_task(status_reporter())
        
        # 开始监控
        logger.info("开始监控...")
        monitor_task = asyncio.create_task(monitor.start())
        
        # 检查测试是否应该继续运行
        end_time = start_time + timedelta(seconds=CONFIG['test_duration'])
        
        while running:
            # 如果设置了测试持续时间且已达到，则停止
            if datetime.now() >= end_time:
                logger.info(f"已达到设定的测试时间 {CONFIG['test_duration']}秒，准备退出...")
                running = False
                break
            
            await asyncio.sleep(1)
        
        # 停止监控
        logger.info("停止监控...")
        if monitor:
            await monitor.stop()
        
        # 断开连接
        if client and client.is_connected():
            await client.disconnect()
            logger.info("已断开Telegram连接")
        
        # 输出最终统计信息
        if monitor:
            logger.info("最终监控统计:")
            monitor.display_stats()
        
        # 显示总运行时间
        total_time = datetime.now() - start_time
        hours, remainder = divmod(total_time.total_seconds(), 3600)
        minutes, seconds = divmod(remainder, 60)
        logger.info(f"总运行时间: {int(hours)}小时 {int(minutes)}分钟 {int(seconds)}秒")
        
        logger.info("===== 持续监控测试完成 =====")
        
    except Exception as e:
        logger.error(f"测试过程中发生错误: {str(e)}")
        if client and client.is_connected():
            await client.disconnect()

def run_test():
    """运行测试的入口点"""
    try:
        if not CONFIG['api_id'] or not CONFIG['api_hash'] or not CONFIG['phone']:
            logger.warning("未设置 TG_API_ID/TG_API_HASH/TG_PHONE，跳过持续监控测试")
            return
        # 打印测试配置
        logger.info("测试配置:")
        for key, value in CONFIG.items():
            if key in ('api_id', 'api_hash', 'phone'):
                # 敏感信息不完全显示
                if key == 'api_id':
                    logger.info(f"  {key}: {'*' * len(str(value))}")
                else:
                    masked = value[:3] + '*' * (len(value) - 6) + value[-3:]
                    logger.info(f"  {key}: {masked}")
            elif key == 'proxy':
                if value:
                    logger.info(f"  {key}: {value['type']}://{value['addr']}:{value['port']}")
                else:
                    logger.info(f"  {key}: None")
            else:
                logger.info(f"  {key}: {value}")
        
        logger.info(f"测试将运行 {CONFIG['test_duration']} 秒")
        
        # 运行测试
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("测试被用户中断")
    except Exception as e:
        logger.error(f"运行测试时发生错误: {str(e)}")

if __name__ == '__main__':
    run_test() 
