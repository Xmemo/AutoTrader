import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. 数据加载与预处理
def load_and_preprocess(filepath):
    df = pd.read_csv(filepath)
    
    # 数据清洗
    df = df.rename(columns={
        'Total_Smart_Money': 'SmartMoney',
        'SB': 'SB_Ratio',
        'Total_Blue_Heart_Percent1': 'BlueHeartPct1',
        '盈利倍数': 'ProfitMultiple'
    })
    
    # 处理百分比符号
    df['SB_Ratio'] = df['SB_Ratio'].str.replace('%', '').astype(float) / 100
    df['BlueHeartPct1'] = df['BlueHeartPct1'].str.replace('%', '').astype(float) / 100
    
    # 创建目标变量
    df['Target'] = (df['ProfitMultiple'] >= 2).astype(int)
    
    # 删除无效行
    df = df[~df['ProfitMultiple'].isna()]
    
    return df

# 2. 探索性数据分析
def perform_eda(df):
    # 描述性统计
    print("\n描述性统计 (Target=1 vs Target=0):")
    print(df.groupby('Target')[['SmartMoney', 'SB_Ratio', 'BlueHeartPct1']].describe())
    
    # 可视化
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    sns.boxplot(x='Target', y='SmartMoney', data=df)
    plt.title('SmartMoney by Target')
    
    plt.subplot(1, 3, 2)
    sns.boxplot(x='Target', y='SB_Ratio', data=df)
    plt.title('SB_Ratio by Target')
    
    plt.subplot(1, 3, 3)
    sns.boxplot(x='Target', y='BlueHeartPct1', data=df)
    plt.title('BlueHeartPct1 by Target')
    
    plt.tight_layout()
    plt.savefig('eda_plots.png')
    print("\nEDA图表已保存为 eda_plots.png")

# 3. 信号构建与评估
def build_and_evaluate_signal(df):
    # 定义信号V1
    signal_v1 = (df['SmartMoney'] >= 6) & (df['SB_Ratio'] >= 0.5) & (df['BlueHeartPct1'] >= 0.5)
    
    # 计算信号表现
    signal_df = df[signal_v1]
    total_signals = len(signal_df)
    correct_signals = signal_df['Target'].sum()
    precision = correct_signals / total_signals if total_signals > 0 else 0
    
    print(f"\n信号V1表现:")
    print(f"触发次数: {total_signals}")
    print(f"正确预测次数: {correct_signals}")
    print(f"准确率(Precision): {precision:.2%}")
    
    return signal_v1

# 4. 分批止盈策略回测
def backtest_strategy(df, signal):
    # 筛选信号触发的交易
    trades = df[signal].copy()
    
    # 定义分批止盈策略
    def apply_take_profit(row):
        profit_multiple = row['ProfitMultiple']
        if profit_multiple >= 8:
            return 0.5 * 7 + 0.3 * 5 + 0.2 * 2  # 8倍以上: 50%@7x, 30%@5x, 20%@2x
        elif profit_multiple >= 5:
            return 0.6 * 4 + 0.4 * 2  # 5-8倍: 60%@4x, 40%@2x
        elif profit_multiple >= 2:
            return 0.7 * 2 + 0.3 * 1.5  # 2-5倍: 70%@2x, 30%@1.5x
        else:
            return 0  # 亏损
        
    # 计算每笔交易的实际收益
    trades['ActualReturn'] = trades.apply(apply_take_profit, axis=1)
    
    # 考虑交易成本(1%)
    trades['NetReturn'] = trades['ActualReturn'] - 0.01
    
    # 策略表现评估
    total_trades = len(trades)
    winning_trades = (trades['NetReturn'] > 0).sum()
    win_rate = winning_trades / total_trades
    avg_return = trades['NetReturn'].mean()
    total_return = trades['NetReturn'].sum()
    
    print("\n策略回测结果:")
    print(f"总交易次数: {total_trades}")
    print(f"盈利交易次数: {winning_trades}")
    print(f"胜率: {win_rate:.2%}")
    print(f"平均每笔交易净收益: {avg_return:.2f}x")
    print(f"总净收益: {total_return:.2f}x")

# 主函数
def main():
    # 加载并预处理数据
    df = load_and_preprocess('extracted_smart_money_data.csv')
    
    # 执行EDA
    perform_eda(df)
    
    # 构建并评估信号
    signal_v1 = build_and_evaluate_signal(df)
    
    # 回测策略
    backtest_strategy(df, signal_v1)

if __name__ == "__main__":
    main() 