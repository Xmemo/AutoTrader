# GMGNbotv6

[English](README.en.md) | 中文

Telegram SOL 信号监控与合约转发工具。

它监听你自己配置的 Telegram 频道，筛选高价值消息，提取 Solana 合约地址，并转发到你的目标机器人。

## 适合谁

- 想把 Telegram 信号流接入自动化工作流的交易用户
- 想保留回测、特征分析和模型训练脚本的研究型用户
- 想要一个干净、可公开、可复现的信号监控模板的人

## 主要特性

- 可配置的频道监控
- 基于规则的消息筛选
- Solana 合约地址提取
- 转发到你自己的机器人
- 保留回测与特征分析脚本

## 快速开始

```bash
cd sol_monitor
pip install -r requirements.txt
python main.py
```

先复制 `sol_monitor/config.example.json`，再按你的环境创建 `config.json`。

## 仓库结构

- `sol_monitor/`：运行主线、模块、测试和配置模板
- 根目录脚本：回测、训练、特征工程与分析
- `SECURITY.md`：公开发布前的安全说明
- `RELEASE_TREE.md`：推荐公开发布目录

## 公开原则

- 不包含真实 API 凭据
- 不包含 session 文件
- 不包含运行日志
- 不包含模型产物或样本数据

## 许可证

MIT
