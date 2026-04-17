import re
import logging

logger = logging.getLogger('sol_monitor')

# Solana 合约地址的正则表达式模式（通常是一个 base58 编码的字符串）
SOLANA_CONTRACT_PATTERN = r'[1-9A-HJ-NP-Za-km-z]{32,44}'

def extract_contract_from_sol_smart_money(message_text):
    """
    从聪明钱类消息中提取合约地址
    :param message_text: 消息文本
    :return: 提取到的合约地址，如果没有找到则返回 None
    """
    try:
        # 查找 "💊CA：" 后面的合约地址
        ca_match = re.search(r'💊CA：\s*([^\s]+)', message_text)
        if ca_match:
            contract_address = ca_match.group(1).strip()
            # 验证是否为有效的 Solana 地址
            if re.match(SOLANA_CONTRACT_PATTERN, contract_address):
                logger.debug(f"从聪明钱监控成功提取合约地址: {contract_address}")
                return contract_address
        
        logger.debug("未能从聪明钱监控消息中提取到合约地址")
        return None
    except Exception as e:
        logger.error(f"提取聪明钱监控合约地址时出错: {str(e)}")
        return None

def extract_contract_from_sol_golden_dog(message_text):
    """
    从金狗信号类消息中提取合约地址
    :param message_text: 消息文本
    :return: 提取到的合约地址，如果没有找到则返回 None
    """
    try:
        # 查找 "合约地址 (点击复制): " 后面的合约地址
        ca_match = re.search(r'合约地址\s*\(点击复制\):\s*([^\s]+)', message_text)
        if ca_match:
            contract_address = ca_match.group(1).strip()
            # 验证是否为有效的 Solana 地址
            if re.match(SOLANA_CONTRACT_PATTERN, contract_address):
                logger.debug(f"从金狗信号成功提取合约地址: {contract_address}")
                return contract_address
        
        logger.debug("未能从金狗信号消息中提取到合约地址")
        return None
    except Exception as e:
        logger.error(f"提取金狗信号合约地址时出错: {str(e)}")
        return None

def extract_contract_address(message_text, channel_id):
    """
    根据频道ID从消息中提取合约地址
    :param message_text: 消息文本
    :param channel_id: 频道ID
    :return: 提取到的合约地址，如果没有找到则返回 None
    """
    if "💊CA：" in message_text:
        return extract_contract_from_sol_smart_money(message_text)
    if "合约地址 (点击复制):" in message_text:
        return extract_contract_from_sol_golden_dog(message_text)

    logger.warning(f"无法根据消息内容判断合约地址提取方式，频道: {channel_id}")
    return None 
