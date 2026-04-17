import sys
import os
import asyncio
import logging
import argparse

# 添加项目根目录到 Python 路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.login import setup_logger, telegram_login

TARGET_BOT_ID = "your_target_bot_username_or_id"

logger = setup_logger()

async def test_send_contract(contract_address, target_bot_id, use_proxy=True):
    """
    测试发送合约地址到目标机器人
    :param contract_address: 要发送的合约地址
    :param target_bot_id: 目标机器人的ID
    :param use_proxy: 是否使用代理
    :return: 是否发送成功
    """
    logger.info("开始测试发送合约地址")
    logger.info(f"合约地址: {contract_address}")
    logger.info(f"目标机器人: {target_bot_id}")
    
    # 使用代理配置
    proxy = None
    if use_proxy:
        proxy = ('socks5', '127.0.0.1', 7890)
        logger.info(f"使用代理: {proxy}")
    
    try:
        # 登录 Telegram
        logger.info("正在登录 Telegram...")
        api_id = int(os.environ.get("TG_API_ID", "0"))
        api_hash = os.environ.get("TG_API_HASH", "")
        phone = os.environ.get("TG_PHONE", "")
        if not api_id or not api_hash or not phone:
            logger.warning("未设置 TG_API_ID/TG_API_HASH/TG_PHONE，跳过发送测试")
            return False

        client = await telegram_login(
            api_id,
            api_hash,
            phone,
            session_name='sol_monitor_test_send',
            proxy=proxy
        )
        
        # 确认登录成功
        if not client.is_connected():
            logger.error("Telegram 登录失败，客户端未连接")
            return False
        
        logger.info("Telegram 登录成功")
        
        # 发送合约地址
        logger.info(f"正在发送合约地址到 {target_bot_id}...")
        await client.send_message(target_bot_id, contract_address)
        
        logger.info("合约地址发送成功!")
        
        # 等待一下，确保消息发送完成
        await asyncio.sleep(2)
        
        # 断开连接
        await client.disconnect()
        logger.info("测试完成，客户端已断开连接")
        return True
        
    except Exception as e:
        logger.error(f"发送合约地址时出错: {str(e)}")
        logger.exception(e)
        return False

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='测试发送合约地址功能')
    parser.add_argument('--contract', type=str, required=True, help='要发送的合约地址')
    parser.add_argument('--bot', type=str, default=TARGET_BOT_ID, help='目标机器人ID')
    parser.add_argument('--no-proxy', action='store_true', help='不使用代理')
    return parser.parse_args()

async def main():
    """主函数"""
    args = parse_args()
    
    # 执行测试
    success = await test_send_contract(
        contract_address=args.contract,
        target_bot_id=args.bot,
        use_proxy=not args.no_proxy
    )
    
    # 显示测试结果
    if success:
        logger.info("===== 测试成功，合约地址已成功发送 =====")
    else:
        logger.error("xxxxx 测试失败，合约地址发送失败 xxxxx")
    
    return 0 if success else 1

if __name__ == "__main__":
    # 运行测试
    exit_code = asyncio.run(main())
    sys.exit(exit_code) 
