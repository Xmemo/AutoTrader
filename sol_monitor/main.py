import asyncio
import argparse
import logging
import sys
import os
import json
import signal
# import joblib # 不再需要加载模型

from modules.login import setup_logger, telegram_login
from modules.channel_monitor import ChannelMonitor
from assets import TARGET_BOT_ID, DEFAULT_MONITORED_CHANNEL_IDS

# 获取 main.py 文件所在的目录
script_dir = os.path.dirname(os.path.abspath(__file__))

# 全局变量
CONFIG_FILE = os.path.join(script_dir, 'config.json')
DEFAULT_CONFIG = {
    'api_id': 0,
    'api_hash': '',
    'phone': '',
    'proxy': {
        'type': 'socks5',
        'addr': '127.0.0.1',
        'port': 7890
    },
    'target_bot_id': TARGET_BOT_ID,
    'channels': DEFAULT_MONITORED_CHANNEL_IDS,
    'channel_rules': {}
}

logger = None
client = None
monitor = None
running = False

async def load_config():
    """载入配置文件，如果不存在则创建默认配置"""
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
                config = json.load(f)
            logger.info("成功加载配置文件")
            return config
        except Exception as e:
            logger.error(f"加载配置文件失败: {str(e)}")
            logger.info("将使用默认配置")
            return DEFAULT_CONFIG
    else:
        logger.info("配置文件不存在，创建默认配置")
        await save_config(DEFAULT_CONFIG)
        return DEFAULT_CONFIG

async def save_config(config):
    """保存配置到文件"""
    try:
        with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=4, ensure_ascii=False)
        logger.info("成功保存配置文件")
    except Exception as e:
        logger.error(f"保存配置文件失败: {str(e)}")

async def start_monitor():
    """启动监控"""
    global running, monitor, client
    
    if running:
        logger.warning("监控已经在运行中")
        return
    
    try:
        # 加载配置
        config = await load_config()
        
        # 设置代理
        proxy = None
        if config.get('proxy'):
            proxy_config = config['proxy']
            proxy = (proxy_config['type'], proxy_config['addr'], proxy_config['port'])
            logger.info(f"使用代理: {proxy}")
        
        # 登录 Telegram
        client = await telegram_login(
            config['api_id'], 
            config['api_hash'], 
            config.get('phone'), 
            session_name=config.get('session_name', 'sol_monitor'),
            proxy=proxy
        )
        
        # 创建监控器
        monitor = ChannelMonitor(client, config.get('target_bot_id'), channel_rules=config.get('channel_rules', {}))
        
        # 添加频道
        for channel_id in config.get('channels', []):
            # !!! 修改: 确保频道ID是正确的负数形式 (-100...) !!!
            if isinstance(channel_id, int) and channel_id > 0:
                corrected_channel_id = int(f"-100{channel_id}")
                logger.info(f"修正频道ID: {channel_id} -> {corrected_channel_id}")
            elif isinstance(channel_id, str) and channel_id.isdigit() and int(channel_id) > 0:
                corrected_channel_id = int(f"-100{channel_id}")
                logger.info(f"修正频道ID (字符串): {channel_id} -> {corrected_channel_id}")
            elif isinstance(channel_id, int) and channel_id < -1000000000: # 假设已经是正确的格式
                corrected_channel_id = channel_id
            else:
                logger.warning(f"无法处理的频道ID格式: {channel_id} (类型: {type(channel_id)}). 跳过添加.")
                continue
            monitor.add_channel(corrected_channel_id)
        
        # 开始监控 (创建后台任务)
        asyncio.create_task(monitor.start())
        running = True # 设置运行状态
        logger.info("监控任务已启动")
        
    except Exception as e:
        logger.error(f"启动监控时出错: {str(e)}")
        running = False

async def stop_monitor():
    """停止监控"""
    global running, monitor
    
    if not running:
        # logger.warning("监控未运行") # Can be noisy if called during shutdown when already stopped
        return
    
    logger.info("正在停止监控...")
    try:
        if monitor:
            await monitor.stop()
        running = False
        logger.info("监控已停止")
    except Exception as e:
        logger.error(f"停止监控时出错: {str(e)}")

async def main():
    """主函数 - 初始化并运行监控直到收到停止信号"""
    parser = argparse.ArgumentParser(description='SOL 合约监控工具')
    parser.add_argument('--config', type=str, help='配置文件路径')
    args = parser.parse_args()
    
    global logger, running, monitor
    # 设置日志级别为 DEBUG
    logger = setup_logger(log_level=logging.DEBUG)
    logger.info("日志级别设置为 DEBUG")
    
    # 如果指定了配置文件，覆盖默认路径
    global CONFIG_FILE
    if args.config:
        CONFIG_FILE = args.config
        logger.info(f"使用指定的配置文件: {CONFIG_FILE}")
    
    stop_event = asyncio.Event()
    
    def signal_handler(sig, frame):
        logger.info(f"收到信号 {sig}, 准备停止...")
        # Use call_soon_threadsafe if signal handler runs in a different thread
        # For simplicity, assume asyncio integrates signals well enough for set()
        if not stop_event.is_set():
             stop_event.set()
        else:
             logger.warning("停止信号已收到，请等待程序退出...")
    
    # Register signal handlers for graceful shutdown
    signal.signal(signal.SIGINT, signal_handler)  # Handle Ctrl+C
    signal.signal(signal.SIGTERM, signal_handler) # Handle termination signals
    
    try:
        logger.info("尝试启动监控...")
        await start_monitor() # Attempts to log in and start the monitor task
        
        if running:
             logger.info("监控已启动，等待停止信号 (Ctrl+C)...")
             await stop_event.wait() # Keep main coroutine alive until signal
             logger.info("停止事件被触发")
        else:
             logger.error("监控启动失败，程序将退出。")
    
    except asyncio.CancelledError:
         logger.info("主任务被取消。")
    except Exception as e:
        logger.error(f"主函数发生未处理的异常: {str(e)}")
        logger.exception(e) # Log the full traceback for debugging
    finally:
        logger.info("开始执行清理和停止流程...")
        # Ensure monitor is stopped regardless of how main exits
        if monitor and running: # Check if monitor exists and thinks it's running
             logger.info("正在调用 stop_monitor...")
             await stop_monitor()
        elif monitor:
             logger.info("监控对象存在但未标记为运行状态。")
        else:
             logger.info("监控未初始化，无需停止。")
        logger.info("程序退出。")

if __name__ == '__main__':
    # asyncio.run handles loop creation, signal handling setup (platform dependent),
    # and ensures the loop is properly closed.
    asyncio.run(main())
    sys.exit(0) # Explicitly exit after asyncio.run completes 
