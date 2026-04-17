# GMGNbotv6 GitHub 发布说明

## 仓库一句话简介

一个用于监控 Telegram SOL 相关信号频道、提取合约地址并转发到目标机器人的 Python 工具，附带研究代码、回测脚本与特征分析脚本。

## GitHub Repository Description

Telegram SOL signal monitor that filters high-signal messages, extracts Solana contract addresses, and forwards them to a target bot. Includes research code, backtest scripts, and feature analysis scripts.

## 推荐仓库标题

`GMGNbotv6`

如果你想更明确一点，也可以用：

- `sol-monitor`
- `telegram-sol-signal-monitor`
- `gmgn-sol-monitor`

## 推荐标签

- `python`
- `telegram`
- `solana`
- `monitoring`
- `automation`
- `backtesting`
- `machine-learning`
- `crypto-research`

## 发布摘要

`GMGNbotv6` 是一个围绕 Telegram SOL 信号场景构建的监控与转发工具。它会监听你自己配置的频道，按规则过滤消息，抽取 Solana 合约地址，并转发到你自己的目标机器人。

仓库同时保留了研究代码，包括：

- 回测脚本
- 特征工程与分析脚本
- 模型训练脚本
- 分析脚本

这使它既可以作为可运行工具，也可以作为信号研究仓库使用。

## 主要功能

- 监听指定 Telegram 频道
- 根据规则筛选高价值消息
- 提取 Solana 合约地址
- 转发到目标机器人
- 支持会话登录与代理
- 保留回测与研究脚本
- 提供资产清单与配置模板

## 仓库结构说明

- `sol_monitor/`
  - 主运行入口
  - 资产注册表
  - 配置模板
  - 监控模块
  - 测试脚本
- 根目录脚本
  - 特征工程
  - 回测
  - 模型训练
  - 分析
- 研究代码
  - 可复现生成模型、图表和结果文件的脚本

## 开源前说明

本仓库已按公开发布标准整理，避免提交真实配置、会话文件和运行日志。公开前仍建议检查以下内容：

- `config.json` 是否未提交
- `sessions/` 是否为空
- `logs/` 是否为空
- 研究脚本的默认输出路径是否符合你的本地环境

## 安装与运行

```bash
cd sol_monitor
pip install -r requirements.txt
python main.py
```

首次运行时，程序会生成默认配置或读取你准备好的 `config.json`。

## 建议的 README 开场白

```md
# GMGNbotv6

这是一个 Telegram SOL 信号监控与合约地址转发仓库。
它的主线功能是监听指定频道，按规则筛选消息，提取 Solana 合约地址，并转发到目标机器人。

仓库同时保留了研究代码、回测脚本和特征分析脚本，便于复现和继续迭代。
```

## 建议的 Releases 说明

### v1.0.0

首次公开版本，包含：

- Telegram 监控主线
- 资产注册表
- 配置模板
- 测试脚本
- 研究代码与分析脚本

### 发布备注

此版本以公开可读、可运行、可复现为目标。敏感配置、session 文件与日志文件已从公开发布范围中移除。
