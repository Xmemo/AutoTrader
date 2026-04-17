# Final Publish Tree

Recommended publishable tree for GitHub:

```text
GMGNbotv6-main/
├── README.md
├── README.en.md
├── SECURITY.md
├── LICENSE
├── GITHUB_PUBLISH.md
├── .gitignore
├── sol_monitor/
│   ├── README.md
│   ├── README_TEST.md
│   ├── ASSETS.md
│   ├── assets.py
│   ├── config.example.json
│   ├── main.py
│   ├── requirements.txt
│   ├── run_test.py
│   ├── run_test_lr.py
│   ├── __init__.py
│   ├── modules/
│   └── tests/
├── backtest.py
├── backtest_model.py
├── backtest_strategies.py
├── csv_backtest.py
├── evaluate_model.py
├── extract_data.py
├── extract_token_data.py
├── feature_engineering.py
├── feature_importance_analysis.py
├── optimize_logistic_regression.py
├── relationship_analysis.py
├── smart_money_analysis.py
├── test_lr_metrics.py
├── train_new_model.py
├── train_stable_model.py
└── generated artifacts excluded
```

## Exclude from Public Release

- `config.json`
- `sessions/`
- `logs/`
- `temp/`
- generated `.joblib`, `.csv`, `.png`, `.json` artifacts
- local `.DS_Store` files
- private sample datasets
- `token_analysis_result.md`
- `token_data_analysis.md`

## Notes

The tree above keeps the code and documentation surface public while excluding local runtime data and generated research outputs.
