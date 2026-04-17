import pandas as pd
import joblib
import numpy as np

# Load the full dataset
df = pd.read_csv('extracted_smart_money_data.csv')

# --- Data Cleaning and Feature Engineering (same as train_model.py) ---
# Remove '%' sign and convert to numeric, handling errors
def clean_percentage(x):
    if isinstance(x, str):
        return float(x.replace('%', '').strip()) / 100
    return x

df['Top10_Holder_Percent'] = df['Top10_Holder_Percent'].apply(clean_percentage)
# Use the correct column name 'Total_Blue_Heart_Percent1' based on the CSV header
# Assuming 'Total_Blue_Heart_Percent1' is the intended column with percentage strings
df['Total_Blue_Heart_Percent1'] = df['Total_Blue_Heart_Percent1'].apply(clean_percentage)

# Clean 'SB' column - remove '%' and convert, handle potential non-numeric values
# Keep the column name as 'SB' after cleaning, as expected by the model
df['SB'] = df['SB'].astype(str).str.replace('%', '', regex=False)
df['SB'] = pd.to_numeric(df['SB'], errors='coerce')

# Handle potential non-numeric types or missing values in other columns before conversion
numeric_cols = ['Holder_Count', 'FDV_Market_Cap_USDT', 'Total_Smart_Money',
                'Total_Buy_SOL', 'Total_Sell_SOL', '盈利倍数']
for col in numeric_cols:
     df[col] = pd.to_numeric(df[col], errors='coerce')

# Fill missing values (using median for simplicity, same as training)
# Use the cleaned 'Total_Blue_Heart_Percent1' for filling NAs
# Also fill the cleaned 'SB' column
feature_cols_for_na = ['Holder_Count', 'Top10_Holder_Percent', 'FDV_Market_Cap_USDT',
                       'Total_Smart_Money', 'Total_Buy_SOL', 'Total_Sell_SOL',
                       'SB', 'Total_Blue_Heart_Percent1'] # Use cleaned 'SB'

for col in feature_cols_for_na:
    median_val = df[col].median()
    # Use assignment instead of inplace=True to avoid the warning
    df[col] = df[col].fillna(median_val)

# Define base features (ensure correct column names are used)
base_features = ['Holder_Count', 'Top10_Holder_Percent', 'FDV_Market_Cap_USDT',
            'Total_Smart_Money', 'Total_Buy_SOL', 'Total_Sell_SOL',
            'SB', 'Total_Blue_Heart_Percent1'] # Use cleaned 'SB'

# --- Feature Engineering (Calculate ALL potentially needed features) ---
# It's safer to calculate all features seen in various attempts and let the model select
epsilon = 1e-6 # To avoid division by zero

# Calculate all derived features mentioned in previous errors and attempts
df['TSM_div_Holders'] = df['Total_Smart_Money'] / (df['Holder_Count'] + epsilon)
df['TSM_div_FDV'] = df['Total_Smart_Money'] / (df['FDV_Market_Cap_USDT'] + epsilon)
df['BuySellRatio'] = df['Total_Buy_SOL'] / (df['Total_Sell_SOL'] + epsilon)
df['SB_div_TSM'] = df['SB'] / (df['Total_Smart_Money'] + epsilon) # Use cleaned 'SB'
df['SB_div_BlueHeart'] = df['SB'] / (df['Total_Blue_Heart_Percent1'] + epsilon) # Use cleaned 'SB'
df['BlueHeart_div_TSM'] = df['Total_Blue_Heart_Percent1'] / (df['Total_Smart_Money'] + epsilon)
df['SB_minus_BlueHeart'] = df['SB'] - df['Total_Blue_Heart_Percent1'] # Use cleaned 'SB'
df['BlueHeart_minus_SB'] = df['Total_Blue_Heart_Percent1'] - df['SB'] # Use cleaned 'SB'
df['TSM_minus_BlueHeart'] = df['Total_Smart_Money'] - df['Total_Blue_Heart_Percent1']
df['BlueHeart_minus_TSM'] = df['Total_Blue_Heart_Percent1'] - df['Total_Smart_Money']
df['SB_minus_TSM'] = df['SB'] - df['Total_Smart_Money'] # Use cleaned 'SB'
df['SB_mul_BlueHeart'] = df['SB'] * df['Total_Blue_Heart_Percent1'] # Use cleaned 'SB'
df['SB_plus_BlueHeart'] = df['SB'] + df['Total_Blue_Heart_Percent1'] # Use cleaned 'SB'
df['TSM_div_BlueHeart'] = df['Total_Smart_Money'] / (df['Total_Blue_Heart_Percent1'] + epsilon)
# Add features from the latest error message
df['TSM_div_SB'] = df['Total_Smart_Money'] / (df['SB'] + epsilon) # Use cleaned 'SB'
df['TSM_minus_SB'] = df['Total_Smart_Money'] - df['SB'] # Use cleaned 'SB'
df['TSM_mul_BlueHeart'] = df['Total_Smart_Money'] * df['Total_Blue_Heart_Percent1']
df['TSM_mul_SB'] = df['Total_Smart_Money'] * df['SB'] # Use cleaned 'SB'
df['TSM_plus_BlueHeart'] = df['Total_Smart_Money'] + df['Total_Blue_Heart_Percent1']
# Add the missing TSM_plus_SB feature
df['TSM_plus_SB'] = df['Total_Smart_Money'] + df['SB'] # Use cleaned 'SB'

# Handle potential infinities and NaNs created during feature engineering for ALL derived features
all_derived_features_cols = [
    'TSM_div_Holders', 'TSM_div_FDV', 'BuySellRatio', 'SB_div_TSM',
    'SB_div_BlueHeart', 'BlueHeart_div_TSM', 'SB_minus_BlueHeart',
    'BlueHeart_minus_SB', 'TSM_minus_BlueHeart', 'BlueHeart_minus_TSM',
    'SB_minus_TSM', 'SB_mul_BlueHeart', 'SB_plus_BlueHeart', 'TSM_div_BlueHeart',
    'TSM_div_SB', 'TSM_minus_SB', 'TSM_mul_BlueHeart', 'TSM_mul_SB', 'TSM_plus_BlueHeart', # Added all
    'TSM_plus_SB' # Add the newly added feature here as well
]
df[all_derived_features_cols] = df[all_derived_features_cols].replace([np.inf, -np.inf], np.nan)
for col in all_derived_features_cols:
    # Check if column exists before filling NA, in case some weren't calculated (though they should be)
    if col in df.columns:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val) # Use assignment

# --- Load the Trained Model ---
# Load the correct model file
model = joblib.load('final_gb_model.joblib')

# --- Get Expected Feature Names from Model ---
# Access the final estimator (GradientBoostingClassifier) in the pipeline
# The feature names are typically stored in the fitted classifier or potentially the scaler if used
expected_features = None
if hasattr(model, 'feature_names_in_'):
    expected_features = model.feature_names_in_
elif hasattr(model, 'steps'): # Check if it's a pipeline
    # Try accessing from the last step (classifier)
    final_estimator = model.steps[-1][1]
    if hasattr(final_estimator, 'feature_names_in_'):
        expected_features = final_estimator.feature_names_in_
    else:
        # If not in classifier, maybe in a scaler (usually first or second step)
        # This part might need adjustment depending on the exact pipeline structure
        try:
            # Assuming scaler might be the first step after feature calculation
            scaler = model.steps[0][1] # Or model.named_steps['scaler_name'] if named
            if hasattr(scaler, 'feature_names_in_'):
                 expected_features = scaler.feature_names_in_
        except Exception:
            pass # Could not find feature names in pipeline steps

if expected_features is None:
    print("Error: Could not extract expected feature names from the loaded model.")
    # Fallback or raise error - For now, try using the last known good list (might fail again)
    # This is a guess based on the last successful *training* run, not guaranteed for backtest.py
    # expected_features = ['Holder_Count', 'Top10_Holder_Percent', 'FDV_Market_Cap_USDT', 'Total_Smart_Money', 'Total_Buy_SOL', 'Total_Sell_SOL', 'SB', 'Total_Blue_Heart_Percent1', 'TSM_div_Holders', 'TSM_div_FDV', 'BuySellRatio', 'SB_div_TSM', 'SB_div_BlueHeart', 'BlueHeart_div_TSM', 'SB_minus_BlueHeart', 'BlueHeart_minus_SB', 'TSM_minus_BlueHeart', 'BlueHeart_minus_TSM', 'SB_minus_TSM', 'SB_mul_BlueHeart', 'SB_plus_BlueHeart', 'TSM_div_BlueHeart', 'TSM_div_SB', 'TSM_minus_SB', 'TSM_mul_BlueHeart', 'TSM_mul_SB', 'TSM_plus_BlueHeart']
    raise ValueError("Failed to determine feature names expected by the model.")


# Ensure the DataFrame used for prediction has exactly the expected features in the correct order
X_full = df[expected_features]


# --- Generate Signals ---
signals = model.predict(X_full) # 1 for predicted profitable, 0 otherwise

# --- Evaluate Signal Quality ---
df['signal'] = signals
df['actual_profit_flag'] = (df['盈利倍数'] > 0).astype(int) # 1 if actually profitable, 0 otherwise

# Filter data where a 'buy' signal was generated
signalled_trades = df[df['signal'] == 1]

if not signalled_trades.empty:
    num_signals = len(signalled_trades)
    num_correct_signals = signalled_trades['actual_profit_flag'].sum()
    win_rate = num_correct_signals / num_signals if num_signals > 0 else 0

    # Calculate average profit multiple for *winning* signalled trades
    winning_trades = signalled_trades[signalled_trades['actual_profit_flag'] == 1]
    avg_profit_multiple_winners = winning_trades['盈利倍数'].mean() if not winning_trades.empty else 0

    # Calculate average profit multiple for *all* signalled trades
    avg_profit_multiple_all = signalled_trades['盈利倍数'].mean()

    print("--- Backtest Results (Signal Evaluation) ---")
    print(f"Total data points: {len(df)}")
    print(f"Number of 'Buy' signals generated: {num_signals}")
    print(f"Number of correctly predicted profitable signals: {num_correct_signals}")
    print(f"Signal Win Rate (盈利倍数 > 0): {win_rate:.2%}")
    print(f"Average 盈利倍数 for winning signals: {avg_profit_multiple_winners:.2f}")
    print(f"Average 盈利倍数 for all signals: {avg_profit_multiple_all:.2f}")

    # Optional: Display signals vs actual outcome counts
    print("Signal vs Actual Outcome Counts:")
    print(pd.crosstab(df['signal'], df['actual_profit_flag'], rownames=['Predicted Signal'], colnames=['Actual Profitable (>0)']))

else:
    print("--- Backtest Results (Signal Evaluation) ---")
    print("No 'Buy' signals were generated by the model for the entire dataset.") 