import re
import logging
# import joblib  # ML 模型不再需要，注释掉或删除
# import os      # 如果 joblib 是唯一用途，也可以注释掉或删除
from .contract_extractor import extract_contract_address

logger = logging.getLogger('sol_monitor')

# 已处理的消息集合，避免重复处理
processed_messages = set()

CHANNEL_RULE_TYPES = {
    "smart_money": "smart_money",
    "golden_dog": "golden_dog",
}

# --- 移除 ML 模型特征处理 相关代码 ---
# # 定义逻辑回归模型特征顺序
# FEATURE_ORDER = [...]
# # 高盈利阈值...
# HIGH_PROFIT_THRESHOLD = ...
# # 正则表达式预编译 (Smart Money, Target Line, Profit Multiple)
# RE_SMART_MONEY = re.compile(...)
# RE_TARGET_LINE = re.compile(...)
# RE_PROFIT_MULTIPLE = re.compile(...)
# def extract_base_features(text): ...
# def calculate_derived_features(base_features): ...
# def prepare_features_for_model(base_features, derived_features): ...
# --- 结束：移除 ML 模型特征处理 -- -

# --- 新的基于规则的筛选逻辑 ---
# 预编译正则表达式以提高效率 (修正反斜杠)
RE_SMART_MONEY_A = re.compile(r'总计聪明钱[:：]\s*(\d+)')
# 修正: 去掉多余的反斜杠, 改进数字和空格匹配
RE_GREEN_RED_D_E = re.compile(
    r'总计\s*🟩🟥\s*[:：]\s*'  # 匹配起始部分 "总计 🟩🟥：" (带可选空格)
    r'\d+/\d+次\s+'          # 匹配 "b/c次 " (必须有空格)
    r'([\d,.]+)'             # 捕获 d (允许数字、逗号、点)
    r'\s*/\s*'               # 匹配 " / " (带可选空格)
    r'([\d,.]+)'             # 捕获 e (允许数字、逗号、点)
    r'\s*SOL'                # 匹配 "SOL" (前面允许可选空格)
)
# 修正: 不再直接使用 RE_BLUE_HEART_F 来查找f
# RE_BLUE_HEART_F = re.compile(r'💙\s*[:：]\s*(\d+\.?\d*)%') # 匹配 "💙：数字%" (带可选空格)
# 新增：匹配包含 f 值的 "总计🟩🟥" 行
RE_TOTAL_LINE_F = re.compile(r'^总计\s*🟩🟥.*💙\s*[:：]\s*(\d+\.?\d*)%', re.MULTILINE)

def filter_sol_smart_money_new_rules(message_text):
    """
    使用新的规则筛选 SOL 聪明钱监控 BOT 的消息
    规则: a >= 4 且 1 - e/d + f >= 1.44  (f 为小数形式, 如 0.63)
    """
    try:
        match_a = RE_SMART_MONEY_A.search(message_text)
        match_d_e = RE_GREEN_RED_D_E.search(message_text)
        # 修改：使用新的正则表达式查找包含 f 的行
        match_f = RE_TOTAL_LINE_F.search(message_text)

        if not (match_a and match_d_e and match_f):
            log_parts = []
            if not match_a: log_parts.append("无法提取'a'(总计聪明钱)")
            if not match_d_e: log_parts.append("无法提取'd/e'(总计买卖SOL)")
            if not match_f: log_parts.append("无法提取'f'(总计行中的💙百分比)")
            logger.debug(f"消息格式不匹配新的筛选规则: {', '.join(log_parts)}")
            return False, f"格式不匹配新规则 ({', '.join(log_parts)})"

        # 需要处理可能带逗号的数字
        d_str = match_d_e.group(1).replace(',', '')
        e_str = match_d_e.group(2).replace(',', '')
        a = int(match_a.group(1))
        d = float(d_str)
        e = float(e_str)
        # 修改：从新的匹配组中提取 f 并转换为小数
        f_percent = float(match_f.group(1))
        f = f_percent / 100.0  # 将百分比转换为小数

        # 添加除零保护
        epsilon = 1e-9
        if abs(d) < epsilon:
            logger.warning(f"筛选时发生除零错误: d ({d}) 接近于零。消息: {message_text[:100]}...")
            return False, "计算错误 (除零)"

        # 计算指标
        metric = 1 - (e / d) + f

        # 应用筛选规则
        condition_a = a >= 4
        condition_metric = metric >= 1.6

        log_msg = f"筛选值: a={a}, d={d}, e={e}, f={f:.4f}, metric={metric:.4f}. 条件: a>=4 ({condition_a}), metric>=1.6 ({condition_metric})"

        if condition_a and condition_metric:
            logger.info(f"符合新规则: {log_msg}")
            return True, log_msg
        else:
            logger.info(f"不符合新规则: {log_msg}")
            return False, log_msg

    except (ValueError, TypeError, IndexError) as e:
        logger.error(f"使用新规则筛选消息时出错: {e}. 消息: {message_text[:100]}...")
        return False, f"筛选出错: {str(e)}"
    except Exception as e:
        logger.error(f"使用新规则筛选消息时发生意外错误: {e}")
        return False, f"意外筛选错误: {str(e)}"

# --- 结束: 新的基于规则的筛选逻辑 ---


def resolve_channel_rule(chat_id, channel_rules):
    """Resolve the configured rule for a channel ID."""
    if not channel_rules:
        return None

    if chat_id in channel_rules:
        return channel_rules[chat_id]

    chat_id_str = str(chat_id)
    if chat_id_str in channel_rules:
        return channel_rules[chat_id_str]

    return None


async def process_message(event, client, target_bot_id=None, channel_rules=None, ml_model=None): # ml_model 参数保留但不再使用
    """处理新消息，提取合约地址并转发到目标机器人"""
    
    # 获取消息ID和频道ID
    message_id = event.message.id
    chat_id = event.chat_id
    
    # 避免重复处理同一条消息
    if (chat_id, message_id) in processed_messages:
        logger.debug(f"消息 {message_id} (频道 {chat_id}) 已处理过，跳过")
        return False
    
    # 从消息中提取纯文本内容
    message_text = extract_plain_text(event.message.message)
    if not message_text:
        logger.debug(f"消息 {message_id} (频道 {chat_id}) 不含文本内容")
        return False
        
    logger.debug(f"开始处理消息 {message_id} from channel {chat_id}")

    # 根据配置的频道规则决定筛选策略
    rule_type = resolve_channel_rule(chat_id, channel_rules)
    should_process = False
    log_info = "默认不处理"

    if rule_type == CHANNEL_RULE_TYPES["smart_money"]:
        logger.debug(f"消息来自已配置的聪明钱频道 {chat_id}, 应用规则筛选...")
        should_process, log_info = filter_sol_smart_money_new_rules(message_text)
        logger.info(f"频道 {chat_id} 消息筛选结果: {log_info}")
    elif rule_type == CHANNEL_RULE_TYPES["golden_dog"]:
        logger.debug(f"消息来自已配置的金狗信号频道 {chat_id}, 应用规则筛选...")
        should_process, log_info = filter_sol_golden_dog(message_text)
        logger.info(f"频道 {chat_id} 消息筛选结果: {log_info}")
    elif rule_type:
        logger.debug(f"频道 {chat_id} 使用未知规则类型 {rule_type}，跳过")
    else:
        logger.debug(f"消息来自未配置的频道 {chat_id}，跳过特定规则筛选")

    # 如果不符合条件，则直接返回
    if not should_process:
        logger.debug(f"消息 {message_id} (频道 {chat_id}) 不符合处理条件")
        processed_messages.add((chat_id, message_id)) # 标记为已处理（即使未转发）
        return False

    # --- 如果符合条件，提取合约地址并转发 ---
    contract_address = extract_contract_address(message_text, chat_id)
    
    if contract_address:
        logger.info(f"提取到合约地址: {contract_address}，来自频道 {chat_id}")
        
        if target_bot_id:
            try:
                # 获取目标机器人实体
                bot_entity = await client.get_entity(target_bot_id)
                
                # 准备要发送的消息内容
                forward_message = f"{contract_address}"
                
                # 发送消息到目标机器人
                await client.send_message(bot_entity, forward_message)
                logger.info(f"已成功将合约地址 {contract_address} 发送给机器人 {target_bot_id}")
                
                # 添加到已处理集合
                processed_messages.add((chat_id, message_id))
                return True # 表示消息被成功处理和转发
                
            except Exception as e:
                logger.error(f"发送消息到机器人 {target_bot_id} 时出错: {str(e)}")
                # 即使发送失败，也标记为已处理，避免重试风暴
                processed_messages.add((chat_id, message_id))
                return False
        else:
            logger.warning("未配置目标机器人ID，无法转发合约地址")
            processed_messages.add((chat_id, message_id))
            return False # 无法转发视为未完全处理
            
    else:
        logger.debug(f"消息 {message_id} (频道 {chat_id}) 符合筛选条件，但未提取到合约地址")
        processed_messages.add((chat_id, message_id))
        return False # 未提取到地址，未转发

def extract_plain_text(text_data):
    """从复杂的文本字段结构中提取纯文本
    :param text_data: 消息的文本数据，可能是字符串或包含复杂结构的列表/字典
    :return: 提取的纯文本
    """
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
    elif isinstance(text_data, dict) and "text" in text_data:
        return text_data["text"]
    return ""

def filter_sol_golden_dog(message_text):
    """
    筛选高动量入场类消息
    条件：聪明钱数量 >= 10 且 购买金额 >= 5 SOL
    :param message_text: 消息文本
    :return: 是否符合条件, 筛选信息(用于日志)
    """
    try:
        # 确保输入是字符串
        if not isinstance(message_text, str):
            return False, "消息格式不是字符串"
            
        # 提取聪明钱数量
        smart_money_match = re.search(r'🌞(\d+)个聪明钱正在买它！🌞', message_text)
        if not smart_money_match:
            return False, "未找到聪明钱数量信息"
        
        smart_money_count = int(smart_money_match.group(1))
        
        # 提取购买金额
        purchase_amount_match = re.search(r'购买金额💳\s*(\d+\.?\d*)\s*SOL', message_text)
        if not purchase_amount_match:
            return False, "未找到购买金额信息"
        
        purchase_amount = float(purchase_amount_match.group(1))
        
        # 检查是否符合条件
        if smart_money_count >= 10 and purchase_amount >= 5:
            return True, f"符合条件：聪明钱数量={smart_money_count}, 购买金额={purchase_amount} SOL"
        else:
            return False, f"不符合条件：聪明钱数量={smart_money_count}, 购买金额={purchase_amount} SOL"
    
    except Exception as e:
        logger.error(f"筛选金狗信号消息时出错: {str(e)}")
        return False, f"筛选出错: {str(e)}"
