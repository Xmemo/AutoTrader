# GMGNbotv6

[中文](README.md) | English

Telegram SOL signal monitoring and contract forwarding.

This repository watches the Telegram channels you configure, filters for high-signal messages, extracts Solana contract addresses, and forwards them to your own bot.

## Who it is for

- Traders who want to route Telegram signal flows into automation
- Researchers who want to keep backtests, feature analysis, and training scripts together
- Anyone who wants a clean, publishable, reproducible signal-monitoring template

## Highlights

- Configurable Telegram channel monitoring
- Rule-based message filtering
- Solana contract address extraction
- Forwarding to your own bot
- Backtest and feature-analysis scripts included

## Quick Start

```bash
cd sol_monitor
pip install -r requirements.txt
python main.py
```

Copy `sol_monitor/config.example.json` and create your own `config.json`.

## Repository Layout

- `sol_monitor/`: runtime monitor, modules, tests, and config template
- Root scripts: backtesting, training, feature engineering, and analysis
- `SECURITY.md`: safe publishing guidance
- `RELEASE_TREE.md`: recommended public tree

## Public Release Policy

- No real API credentials
- No session files
- No runtime logs
- No bundled model artifacts or sample dumps

## License

MIT
