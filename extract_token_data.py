import json
import re
from datetime import datetime

# 加载JSON数据
data = json.load(open('./聪明钱0408-0410result.json'))

# 存储提取的代币数据
tokens_data = []

# 处理前10个消息
for i in range(min(10, len(data['messages']))):
    message = data['messages'][i]
    
    # 将消息文本中的所有部分合并为一个字符串
    message_text = '\n'.join([
        part if isinstance(part, str) else part.get('text', '') 
        for part in message['text']
    ])
    
    # 提取合约地址
    contract_address_match = re.search(r'CA：\n(.*?)$', message_text, re.MULTILINE)
    contract_address = contract_address_match.group(1) if contract_address_match else 'N/A'
    
    # 提取代币符号
    symbol_match = re.search(r'Symbol: \n(.*?)$', message_text, re.MULTILINE)
    symbol = symbol_match.group(1) if symbol_match else 'N/A'
    
    # 提取聪明钱数量
    smart_money_match = re.search(r'总计聪明钱： (\d+)', message_text)
    smart_money_count = smart_money_match.group(1) if smart_money_match else 'N/A'
    
    # 提取蓝心百分比
    blue_heart_match = re.search(r'总计🟩🟥：.*?💙：(\d+)%', message_text)
    blue_heart_pct = blue_heart_match.group(1) if blue_heart_match else 'N/A'
    
    # 提取FDV市值
    fdv_match = re.search(r'FDV市值: (\d+) USDT', message_text)
    fdv = fdv_match.group(1) if fdv_match else 'N/A'
    
    # 获取时间戳
    timestamp = message['date_unixtime']
    formatted_date = datetime.fromtimestamp(int(timestamp)).strftime('%Y-%m-%d %H:%M:%S')
    
    # 提取"盈利倍数"（如果有的话）这需要从API获取，这里我们模拟
    
    # 创建代币数据字典
    token_data = {
        'index': i,
        'contract': contract_address,
        'symbol': symbol,
        'smart_money_count': smart_money_count,
        'blue_heart_pct': blue_heart_pct,
        'fdv_market_cap': fdv,
        'timestamp': timestamp,
        'formatted_date': formatted_date
    }
    
    tokens_data.append(token_data)

# 打印结果
print("前10个代币的数据提取结果:")
print(json.dumps(tokens_data, indent=2, ensure_ascii=False))

# 如果需要保存到文件
with open('extracted_tokens.json', 'w', encoding='utf-8') as f:
    json.dump(tokens_data, f, indent=2, ensure_ascii=False) 