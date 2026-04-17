import sys
import logging
import asyncio
from telethon import TelegramClient
from telethon.errors import SessionPasswordNeededError
import socks
import os
from telethon.sessions import StringSession

logger = logging.getLogger('sol_monitor')
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

async def ainput(prompt: str = '') -> str:
    """异步输入函数"""
    loop = asyncio.get_event_loop()
    print(prompt, end='', flush=True)
    return (await loop.run_in_executor(None, sys.stdin.readline)).rstrip('\n')

async def telegram_login(api_id, api_hash, phone=None, session_name='sol_monitor', proxy=None):
    """
    登录 Telegram 账号
    :param api_id: Telegram API ID
    :param api_hash: Telegram API Hash
    :param phone: 手机号（如果为None则会提示输入）
    :param session_name: 会话文件名
    :param proxy: 代理设置，格式为 ('socks5', '127.0.0.1', 7890)
    :return: 登录成功的客户端对象
    """
    logger.info('开始Telegram登录流程...')
    
    # 创建会话目录
    sessions_dir = os.path.join(BASE_DIR, 'sessions')
    os.makedirs(sessions_dir, exist_ok=True)
    session_path = os.path.join(sessions_dir, session_name)
    string_session_path = os.path.join(sessions_dir, f"{session_name}_string.txt")
    
    # 检查是否有保存的字符串会话
    string_session = None
    if os.path.exists(string_session_path):
        try:
            with open(string_session_path, 'r') as f:
                string_session = f.read().strip()
                logger.info('找到保存的会话字符串')
        except Exception as e:
            logger.warning(f'读取会话字符串失败: {str(e)}')
    
    # 设置代理
    if proxy:
        if string_session:
            client = TelegramClient(StringSession(string_session), api_id, api_hash, proxy=proxy)
        else:
            client = TelegramClient(session_path, api_id, api_hash, proxy=proxy)
    else:
        if string_session:
            client = TelegramClient(StringSession(string_session), api_id, api_hash)
        else:
            client = TelegramClient(session_path, api_id, api_hash)
    
    await client.connect()
    
    # 检查是否已经登录
    if await client.is_user_authorized():
        logger.info(f'会话已登录')
        # 如果使用的是.session文件但没有字符串会话，则保存字符串会话
        if not string_session and not isinstance(client.session, StringSession):
            await save_string_session(client, string_session_path)
        return client
    
    # 如果没有登录，开始登录流程
    if not phone:
        phone = (await ainput('请输入您的Telegram手机号 (格式如: +8613800138000): ')).strip()
    
    try:
        await client.send_code_request(phone)
        logger.info('验证码已发送到您的Telegram账号')
        code = (await ainput('请输入您收到的验证码: ')).strip()
        
        try:
            await client.sign_in(phone, code)
        except SessionPasswordNeededError:
            logger.info('检测到两步验证，需要输入密码')
            password = (await ainput('请输入您的两步验证密码: ')).strip()
            await client.sign_in(password=password)
        
        logger.info('Telegram登录成功！')
        
        # 保存字符串会话，以便下次直接使用
        await save_string_session(client, string_session_path)
        
        return client
    except Exception as e:
        error_message = repr(e)
        logger.error(f'登录过程中发生错误：{error_message}')
        raise

async def save_string_session(client, path):
    """
    保存字符串会话到文件
    :param client: Telegram客户端
    :param path: 保存路径
    """
    try:
        session_string = client.session.save()
        if session_string:
            with open(path, 'w') as f:
                f.write(session_string)
            logger.info(f'会话字符串已保存到: {path}')
        else:
            logger.warning('获取到的会话字符串为空，不保存')
    except Exception as e:
        logger.error(f'保存会话字符串失败: {str(e)}')

def setup_logger(log_level=logging.DEBUG):
    """
    设置日志系统
    :param log_level: 日志级别
    :return: logger对象
    """
    logger = logging.getLogger('sol_monitor')
    logger.setLevel(log_level)
    
    # 文件处理器
    logs_dir = os.path.join(BASE_DIR, 'logs')
    os.makedirs(logs_dir, exist_ok=True)
    fh = logging.FileHandler(os.path.join(logs_dir, 'sol_monitor.log'), encoding='utf-8')
    fh.setLevel(log_level)
    
    # 控制台处理器
    ch = logging.StreamHandler(stream=sys.stdout)
    ch.setLevel(log_level)
    
    # 设置日志格式
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    # 避免重复初始化时叠加处理器
    if logger.handlers:
        logger.handlers.clear()

    # 添加处理器
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger 
