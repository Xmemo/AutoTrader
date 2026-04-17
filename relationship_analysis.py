import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt
import seaborn as sns

# 1. 数据加载和预处理
df = pd.read_csv('extracted_smart_money_data.csv')
df['SB_Ratio'] = df['SB'].str.replace('%','').astype(float)/100
df['BlueHeartPct1'] = df['Total_Blue_Heart_Percent1'].str.replace('%','').astype(float)/100
df['Target'] = (df['盈利倍数'] >= 2).astype(int)
X = df[['Total_Smart_Money','SB_Ratio','BlueHeartPct1']].rename(columns={'Total_Smart_Money':'SmartMoney'})
y = df['Target']

# 2. 线性回归分析
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
model = LogisticRegression()
model.fit(X_scaled, y)

print('逻辑回归系数（标准化后）:')
print(f'SmartMoney: {model.coef_[0][0]:.2f}')
print(f'SB_Ratio: {model.coef_[0][1]:.2f}')
print(f'BlueHeartPct1: {model.coef_[0][2]:.2f}')

# 3. 决策树分析
tree = DecisionTreeClassifier(max_depth=3)
tree.fit(X, y)
plt.figure(figsize=(12,6))
plot_tree(tree, feature_names=X.columns, class_names=['Loss','Profit'], filled=True)
plt.savefig('decision_tree.png')
print('\n决策树规则已保存为 decision_tree.png')

# 4. 特征重要性
print('\n特征重要性（决策树）:')
for name, importance in zip(X.columns, tree.feature_importances_):
    print(f'{name}: {importance:.2f}')

# 5. 混合信号测试
def hybrid_signal(df):
    condition1 = df['BlueHeartPct1'] > 0.5
    condition2 = (df['SB_Ratio'] <= 0.35) | (df['BlueHeartPct1'] > 0.7)
    return condition1 & condition2

df['HybridSignal'] = hybrid_signal(df)
hybrid_precision = df[df['HybridSignal']]['Target'].mean()
print(f"\n混合信号准确率: {hybrid_precision:.2%}")

# 6. 交互可视化（修正版）
plt.figure(figsize=(10, 6))
df['BlueHeart_Group'] = df['BlueHeartPct1'].apply(lambda x: 'High' if x > 0.5 else 'Low')

# High组可视化
plt.subplot(1, 2, 1)
sns.regplot(x='SB_Ratio', y='Target', 
            data=df[df['BlueHeart_Group'] == 'High'],
            logistic=True,
            scatter_kws={'alpha': 0.3, 'color': 'blue'},
            line_kws={'color': 'red'})
plt.title('BlueHeartPct1 > 0.5')
plt.ylim(-0.1, 1.1)

# Low组可视化
plt.subplot(1, 2, 2)
sns.regplot(x='SB_Ratio', y='Target', 
            data=df[df['BlueHeart_Group'] == 'Low'],
            logistic=True,
            scatter_kws={'alpha': 0.3, 'color': 'green'},
            line_kws={'color': 'orange'})
plt.title('BlueHeartPct1 ≤ 0.5')
plt.ylim(-0.1, 1.1)

plt.tight_layout()
plt.savefig('interaction_plot.png')
print("交互可视化已保存为 interaction_plot.png")

# 7. 优化混合信号
def hybrid_signal_v2(df):
    condition1 = df['BlueHeartPct1'] > 0.5
    condition2 = df['SB_Ratio'] <= 0.4  # 放宽阈值
    return condition1 & condition2

df['HybridSignalV2'] = hybrid_signal_v2(df)
hybrid_precision_v2 = df[df['HybridSignalV2']]['Target'].mean()
print(f"\n优化后混合信号准确率: {hybrid_precision_v2:.2%}")

# 8. 动态评分信号
def dynamic_score(df):
    score = 0.7 * df['BlueHeartPct1'] + 0.3 * (1 - df['SB_Ratio'])
    return score > 0.6  # 阈值可调整

df['DynamicScoreSignal'] = dynamic_score(df)
dynamic_precision = df[df['DynamicScoreSignal']]['Target'].mean()
print(f"动态评分信号准确率: {dynamic_precision:.2%}")

# 9. 统一静态止盈策略
def static_take_profit(profit_multiple):
    """固定止盈规则：
    - ≥5倍: 50%@5x + 30%@3x + 20%@2x
    - 2-5倍: 70%@2x + 30%@1.5x
    - <2倍: 亏损"""
    if profit_multiple >= 5:
        return 0.5 * 5 + 0.3 * 3 + 0.2 * 2
    elif profit_multiple >= 2:
        return 0.7 * 2 + 0.3 * 1.5
    else:
        return 0

def backtest_unified_strategy(df):
    # 信号规则
    df['Signal'] = (df['BlueHeartPct1'] > 0.5) & (df['SB_Ratio'] <= 0.4)
    
    # 计算止盈收益
    df['ActualReturn'] = df['ProfitMultiple'].apply(static_take_profit)
    df['NetReturn'] = df['ActualReturn'] - 0.01  # 扣除1%交易成本
    
    # 打印结果
    print("\n[统一静态止盈策略]")
    print(f"触发次数: {df['Signal'].sum()}")
    print(f"盈利交易占比: {df[df['Signal']]['Target'].mean():.2%}")
    print(f"平均净收益: {df[df['Signal']]['NetReturn'].mean():.2f}x")
    print(f"总净收益: {df[df['Signal']]['NetReturn'].sum():.2f}x")

# 执行回测
backtest_unified_strategy(df) 