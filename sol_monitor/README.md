# SOL 合约监控工具

一个基于 Python 的 Telegram 消息监控工具，可以监听你自己配置的 Telegram 频道，筛选符合条件的信息，提取合约地址并发送到你自己的目标机器人。

## 功能特点

- 通过会话字符串和代理登录 Telegram
- 监听你配置的频道
- 根据定制规则筛选消息
- 从消息中提取 Solana 合约地址
- 将合约地址发送到你自己的目标机器人
- 详细的日志记录
- 命令行控制界面
- **研究版保留回测与训练脚本，但公开仓库不附带模型文件和样本数据**

## 目录结构

```
sol_monitor/
├── assets.py            # 监测资产注册表
├── ASSETS.md            # 监测资产说明
├── modules/              # 功能模块
│   ├── __init__.py
│   ├── login.py          # 登录模块
│   ├── channel_monitor.py # 频道监听模块
│   ├── message_handler.py # 消息处理模块
│   └── contract_extractor.py # 合约地址提取模块
├── config.example.json   # 配置模板
├── models/               # 机器学习相关脚本与本地生成产物目录
├── tests/                # 测试模块
│   ├── __init__.py
│   ├── test_login.py
│   ├── test_channel_monitor.py
│   ├── test_message_handler.py
│   └── test_contract_extractor.py
├── __init__.py
├── main.py               # 主程序
├── run_test_lr.py        # 逻辑回归模型测试脚本
└── README.md
```

## 安装

1. 克隆项目到本地：

```bash
git clone https://github.com/yourusername/sol_monitor.git
cd sol_monitor
```

2. 安装依赖：

```bash
pip install -r requirements.txt
```

## 配置

首次运行会自动创建 `config.json`。建议先复制 `config.example.json` 作为模板再修改：

```json
{
    "api_id": 你的API_ID,
    "api_hash": "你的API_HASH",
    "phone": "你的电话号码",
    "proxy": {
        "type": "socks5",
        "addr": "127.0.0.1",
        "port": 7890
    },
    "target_bot_id": "your_target_bot_username_or_id",
    "channels": [],
    "channel_rules": {}
}
```

## 使用方法

1. 运行主程序：

```bash
python main.py
```

2. 使用命令控制机器人：
   - `start` - 启动监控
   - `stop` - 停止监控
   - `stats` - 显示统计信息
   - `exit` - 退出程序

## 监控规则

频道规则由你在 `config.json` 里定义，仓库不再内置固定频道。
你可以把自己的频道按不同规则映射为 `smart_money` 或 `golden_dog`。

## 机器学习模型

当前主运行链路不依赖机器学习模型。仓库保留的是研究代码，不直接附带模型文件或分析产物。

如果你要复现实验，可以运行仓库里的训练与分析脚本，自己生成模型和图表。

> 说明：这个目录更适合作为公开运行版 + 研究代码仓。公开时不要把个人样本、模型产物或本地结果文件直接提交进来。

测试逻辑回归模型性能：

```bash
python run_test_lr.py
```

## 测试

运行单个模块测试：

```bash
python -m tests.test_login
python -m tests.test_contract_extractor
python -m tests.test_message_handler
```

如果要运行会话相关测试，设置以下环境变量：

```bash
export TG_API_ID=你的API_ID
export TG_API_HASH=你的API_HASH
export TG_PHONE=你的手机号
export TG_PROXY_HOST=127.0.0.1
export TG_PROXY_PORT=7890
```
