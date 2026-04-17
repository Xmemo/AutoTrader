import asyncio
import sys
import os

# 添加项目根目录到 Python 路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.login import setup_logger, telegram_login

async def test_login():
    """测试 Telegram 登录功能"""
    # 设置日志
    logger = setup_logger()
    logger.info("开始测试登录模块")
    
    # 测试参数
    api_id = int(os.environ.get("TG_API_ID", "0"))
    api_hash = os.environ.get("TG_API_HASH", "")
    phone = os.environ.get("TG_PHONE", "")
    session_name = 'test_session'
    proxy = ('socks5', os.environ.get("TG_PROXY_HOST", "127.0.0.1"), int(os.environ.get("TG_PROXY_PORT", "7890")))

    if not api_id or not api_hash or not phone:
        logger.warning("未设置 TG_API_ID/TG_API_HASH/TG_PHONE，跳过登录测试")
        return
    
    try:
        # 尝试登录
        client = await telegram_login(api_id, api_hash, phone, session_name, proxy)
        
        # 检查是否成功连接
        if client.is_connected():
            logger.info("登录测试成功：客户端已连接")
            
            # 获取自己的信息，进一步验证
            me = await client.get_me()
            logger.info(f"登录账号信息: ID={me.id}, 用户名={me.username}, 名字={me.first_name}")
            
            # 断开连接
            await client.disconnect()
            logger.info("客户端已断开连接")
        else:
            logger.error("登录测试失败：客户端未连接")
    
    except Exception as e:
        logger.error(f"登录测试出错: {str(e)}")
    
    logger.info("登录模块测试完成")

if __name__ == "__main__":
    asyncio.run(test_login()) 
