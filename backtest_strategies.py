import pandas as pd
import numpy as np
import joblib
import sys
import os
import random # Import random
from sklearn.exceptions import NotFittedError

print('--- Script Start: Backtesting Strategies ---')

# --- 1. Data Cleaning Function (Identical to analyze_data.py) ---
def clean_data(df):
    print('Starting data cleaning...')
    df_cleaned = df.copy()
    target_col_name = '盈利倍数'

    # Clean percentage columns
    for col in ['SB', 'Total_Blue_Heart_Percent', 'Total_Blue_Heart_Percent1']:
        if col in df_cleaned.columns:
            if df_cleaned[col].dtype == 'object':
                df_cleaned[col] = df_cleaned[col].astype(str).str.replace('%', '', regex=False)
                df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors='coerce')
            elif not pd.api.types.is_numeric_dtype(df_cleaned[col]):
                 df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors='coerce')

    # Clean 盈利倍数 column
    if target_col_name in df_cleaned.columns:
        if df_cleaned[target_col_name].dtype == 'object':
             df_cleaned[target_col_name] = df_cleaned[target_col_name].astype(str).str.rstrip(',') # Specific cleaning
             df_cleaned[target_col_name] = pd.to_numeric(df_cleaned[target_col_name], errors='coerce')
        elif not pd.api.types.is_numeric_dtype(df_cleaned[target_col_name]):
             df_cleaned[target_col_name] = pd.to_numeric(df_cleaned[target_col_name], errors='coerce')

    # Coerce other potential object columns to numeric
    other_num_cols = ['Holder_Count', 'Top10_Holder_Percent', 'FDV_Market_Cap_USDT', 'Total_Smart_Money', 'Total_Buy_SOL', 'Total_Sell_SOL']
    for col in other_num_cols:
        if col in df_cleaned.columns:
            if df_cleaned[col].dtype == 'object':
                df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors='coerce')
            elif not pd.api.types.is_numeric_dtype(df_cleaned[col]):
                df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors='coerce')

    # Select relevant columns and drop rows with NaN in features or target
    required_cols_initial = ['Total_Smart_Money', 'SB', 'Total_Blue_Heart_Percent1', target_col_name]
    missing_req_cols = [col for col in required_cols_initial if col not in df_cleaned.columns]
    if missing_req_cols:
        raise ValueError(f"Missing required columns after initial load/cleaning: {missing_req_cols}")

    # Check for NaNs before dropna
    print(f"NaN counts before dropna in required columns:\n{df_cleaned[required_cols_initial].isnull().sum()}")
    original_rows = len(df_cleaned)
    df_cleaned = df_cleaned.dropna(subset=required_cols_initial)
    rows_after_dropna = len(df_cleaned)
    print(f"Dropped {original_rows - rows_after_dropna} rows due to NaNs in initial required columns.")

    print(f'Data cleaning finished. Shape after dropna: {df_cleaned.shape}')
    if df_cleaned.empty:
        raise ValueError("DataFrame is empty after cleaning and dropping NaNs.")
    return df_cleaned

# --- 2. Feature Engineering Function (Identical to analyze_data.py) ---
def engineer_features(df_cleaned):
    print('Starting feature engineering...')
    epsilon = 1e-6
    # Ensure required columns exist before engineering
    base_features = ['Total_Smart_Money', 'SB', 'Total_Blue_Heart_Percent1']
    missing_base_features = [col for col in base_features if col not in df_cleaned.columns]
    if missing_base_features:
         raise ValueError(f"Missing base features required for engineering: {missing_base_features}")

    df_engineered = df_cleaned.copy() # Work on a copy

    df_engineered['TSM_div_SB'] = df_engineered['Total_Smart_Money'] / (df_engineered['SB'] + epsilon)
    df_engineered['TSM_div_BlueHeart'] = df_engineered['Total_Smart_Money'] / (df_engineered['Total_Blue_Heart_Percent1'] + epsilon)
    df_engineered['SB_div_BlueHeart'] = df_engineered['SB'] / (df_engineered['Total_Blue_Heart_Percent1'] + epsilon)
    df_engineered['TSM_mul_SB'] = df_engineered['Total_Smart_Money'] * df_engineered['SB']
    df_engineered['TSM_mul_BlueHeart'] = df_engineered['Total_Smart_Money'] * df_engineered['Total_Blue_Heart_Percent1']
    df_engineered['SB_mul_BlueHeart'] = df_engineered['SB'] * df_engineered['Total_Blue_Heart_Percent1']
    df_engineered['TSM_plus_SB'] = df_engineered['Total_Smart_Money'] + df_engineered['SB']
    df_engineered['TSM_plus_BlueHeart'] = df_engineered['Total_Smart_Money'] + df_engineered['Total_Blue_Heart_Percent1']
    df_engineered['SB_plus_BlueHeart'] = df_engineered['SB'] + df_engineered['Total_Blue_Heart_Percent1']
    df_engineered['TSM_minus_SB'] = df_engineered['Total_Smart_Money'] - df_engineered['SB']
    df_engineered['SB_minus_TSM'] = df_engineered['SB'] - df_engineered['Total_Smart_Money']
    df_engineered['TSM_minus_BlueHeart'] = df_engineered['Total_Smart_Money'] - df_engineered['Total_Blue_Heart_Percent1']
    df_engineered['BlueHeart_minus_TSM'] = df_engineered['Total_Blue_Heart_Percent1'] - df_engineered['Total_Smart_Money']
    df_engineered['SB_minus_BlueHeart'] = df_engineered['SB'] - df_engineered['Total_Blue_Heart_Percent1']
    df_engineered['BlueHeart_minus_SB'] = df_engineered['Total_Blue_Heart_Percent1'] - df_engineered['SB']
    print('Feature engineering finished.')
    return df_engineered

# --- 3. Backtesting Function ---
def run_backtest(df_results, strategy_name, tp_strategy, stop_loss_percent, assumed_accuracy=0.55):
    print(f"\nRunning backtest for: {strategy_name} with assumed accuracy: {assumed_accuracy*100:.1f}%")
    trade_pnl_list = []
    stop_loss_decimal = stop_loss_percent
    target_col_name = '盈利倍数'
    correct_prediction_prob = assumed_accuracy

    # Iterate through rows where model originally predicted profitable
    profitable_trades_df = df_results[df_results['prediction'] == 1].copy()
    print(f"Number of potential trades (originally predicted profitable): {len(profitable_trades_df)}")

    if profitable_trades_df.empty:
        print("No trades originally predicted as profitable.")
        return []

    correct_signal_count = 0
    incorrect_signal_count = 0
    skipped_count = 0

    for index, row in profitable_trades_df.iterrows():
        trade_pnl = 0.0

        # Simulate model accuracy
        is_signal_correct = random.random() < correct_prediction_prob

        if is_signal_correct:
            # --- Correct Signal Simulation (Use actual outcome) ---
            actual_profit_multiplier = row[target_col_name]
            if pd.isna(actual_profit_multiplier):
                print(f"Skipping 'correct' trade at index {index} due to NaN 盈利倍数.")
                skipped_count += 1
                continue # Skip this iteration if actual profit is NaN

            correct_signal_count += 1 # Count only if not skipped
            actual_pl_percent = (actual_profit_multiplier - 1) * 100
            position_sold = 0.0

            # Apply Stop Loss based on actual outcome
            if actual_pl_percent <= stop_loss_decimal:
                trade_pnl = stop_loss_decimal
            else:
                # Apply Take Profit Strategy based on actual outcome
                for tp_level, sell_fraction in tp_strategy:
                    if position_sold >= 1.0 - 1e-9: break
                    if actual_pl_percent >= tp_level:
                        sell_amount = min(sell_fraction, 1.0 - position_sold)
                        trade_pnl += sell_amount * tp_level
                        position_sold += sell_amount
                    else:
                        remaining_position = 1.0 - position_sold
                        trade_pnl += remaining_position * actual_pl_percent
                        position_sold = 1.0
                        break
                if position_sold < 1.0 - 1e-9:
                    remaining_position = 1.0 - position_sold
                    trade_pnl += remaining_position * actual_pl_percent
                    # position_sold = 1.0 # Implicitly sold now
            # --- End Correct Signal Simulation ---
        else:
            incorrect_signal_count += 1
            # --- Incorrect Signal Simulation (Force Stop Loss) ---
            trade_pnl = stop_loss_decimal
            # --- End Incorrect Signal Simulation ---

        trade_pnl_list.append(trade_pnl)

    total_simulated_signals = correct_signal_count + incorrect_signal_count
    if total_simulated_signals > 0:
        print(f"Simulated {correct_signal_count} correct signals ({correct_signal_count/total_simulated_signals*100:.1f}%) and {incorrect_signal_count} incorrect signals ({incorrect_signal_count/total_simulated_signals*100:.1f}%)")
    else:
        print("No signals were simulated (all skipped or none predicted profitable).")
    if skipped_count > 0:
        print(f"Skipped {skipped_count} potential trades due to NaN profit data.")

    print(f"Backtest complete for {strategy_name}. Processed {len(trade_pnl_list)} simulated trades.")
    return trade_pnl_list

# --- 4. Performance Metrics Function ---
def calculate_metrics(pnl_list, strategy_name):
    print(f"\nCalculating metrics for: {strategy_name}")
    if not pnl_list:
        print("No trades to calculate metrics for.")
        return {
            "Strategy": strategy_name, "Num Trades": 0, "Total P/L (%)": 0,
            "Avg P/L (%)": 0, "Win Rate (%)": 0, "Avg Win (%)": 0,
            "Avg Loss (%)": 0, "Profit Factor": np.nan
        }

    num_trades = len(pnl_list)
    total_pnl = sum(pnl_list)
    avg_pnl = total_pnl / num_trades if num_trades > 0 else 0

    wins = [p for p in pnl_list if p > 0]
    losses = [p for p in pnl_list if p < 0]

    num_wins = len(wins)
    num_losses = len(losses)

    win_rate = (num_wins / num_trades) * 100 if num_trades > 0 else 0
    avg_win = sum(wins) / num_wins if num_wins > 0 else 0
    avg_loss = sum(losses) / num_losses if num_losses > 0 else 0

    total_profit = sum(wins)
    total_loss = abs(sum(losses))
    profit_factor = total_profit / total_loss if total_loss > 0 else np.inf # Handle zero loss case

    metrics = {
        "Strategy": strategy_name,
        "Num Trades": num_trades,
        "Total P/L (%)": round(total_pnl, 2),
        "Avg P/L (%)": round(avg_pnl, 2),
        "Win Rate (%)": round(win_rate, 2),
        "Avg Win (%)": round(avg_win, 2),
        "Avg Loss (%)": round(avg_loss, 2), # Avg loss is expected to be near SL
        "Profit Factor": round(profit_factor, 2) if profit_factor != np.inf else 'Inf'
    }
    return metrics

# --- Main Execution ---
if __name__ == "__main__":
    try:
        # --- Load Data ---
        filepath = 'extracted_smart_money_data.csv'
        print(f'Attempting to load: {filepath}')
        if not os.path.exists(filepath):
             raise FileNotFoundError(f"Data file not found at {filepath}")
        df = pd.read_csv(filepath)
        print(f'Loaded CSV. Initial shape: {df.shape}')

        # --- Clean Data ---
        df_cleaned = clean_data(df)

        # --- Feature Engineering ---
        df_engineered = engineer_features(df_cleaned)

        # --- Load Model ---
        model_filename = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sol_monitor', 'models', 'final_gb_model.joblib')
        print(f'\nLoading the trained model from {model_filename}...')
        if not os.path.exists(model_filename):
            raise FileNotFoundError(f"Model file not found at {model_filename}. Please run analyze_data.py first.")
        try:
            model_pipeline = joblib.load(model_filename)
            print('Model loaded successfully.')
        except Exception as load_error:
            raise RuntimeError(f"Failed to load model: {load_error}")


        # --- Get Predictions ---
        # Define the final feature list (Must match training)
        feature_cols = [
            'Total_Smart_Money', 'SB', 'Total_Blue_Heart_Percent1',
            'TSM_div_SB', 'TSM_div_BlueHeart', 'SB_div_BlueHeart',
            'TSM_mul_SB', 'TSM_mul_BlueHeart', 'SB_mul_BlueHeart',
            'TSM_plus_SB', 'TSM_plus_BlueHeart', 'SB_plus_BlueHeart',
            'TSM_minus_SB', 'SB_minus_TSM', 'TSM_minus_BlueHeart',
            'BlueHeart_minus_TSM', 'SB_minus_BlueHeart', 'BlueHeart_minus_SB'
        ]
        # Ensure all feature columns exist after engineering
        missing_features = [col for col in feature_cols if col not in df_engineered.columns]
        if missing_features:
            raise ValueError(f"Missing required feature columns for prediction: {missing_features}")

        X_predict = df_engineered[feature_cols]

        # Handle potential remaining NaNs/Infs in features before prediction
        if X_predict.isnull().values.any() or np.isinf(X_predict.values).any():
            print("Warning: NaNs or Infs found in features before prediction. Attempting to fill with median...")
             # Impute with median for simplicity in backtest (consider more robust methods if needed)
            from sklearn.impute import SimpleImputer
            imputer = SimpleImputer(strategy='median')
            X_predict = pd.DataFrame(imputer.fit_transform(X_predict), columns=X_predict.columns, index=X_predict.index)


        print(f'Generating predictions using the loaded model on {X_predict.shape[0]} data points...')
        try:
            predictions = model_pipeline.predict(X_predict)
        except NotFittedError:
             raise RuntimeError("The loaded model pipeline appears not to be fitted. Please ensure analyze_data.py ran correctly.")
        except ValueError as pred_err:
             print(f"ValueError during prediction: {pred_err}")
             print("Check if feature columns match exactly those used during training and if data types are correct.")
             sys.exit(1)


        df_results = df_engineered.copy()
        df_results['prediction'] = predictions
        print('Predictions generated.')
        print(f"Prediction distribution:\n{df_results['prediction'].value_counts(normalize=True)}")

        # --- Define Strategies & Run Backtests ---
        stop_loss = -50.0

        strategy_3_batch = [
            (100.0, 0.50), # TP1 +100%, Sell 50%
            (300.0, 0.30), # TP2 +300%, Sell 30%
            (700.0, 0.20)  # TP3 +700%, Sell 20%
        ]
        strategy_4_batch = [
            (80.0, 0.30),  # TP1 +80%, Sell 30%
            (150.0, 0.30), # TP2 +150%, Sell 30%
            (300.0, 0.20), # TP3 +300%, Sell 20%
            (700.0, 0.20)  # TP4 +700%, Sell 20%
        ]
        strategy_5_batch = [
            (60.0, 0.20),  # TP1 +60%, Sell 20%
            (120.0, 0.20), # TP2 +120%, Sell 20%
            (200.0, 0.20), # TP3 +200%, Sell 20%
            (400.0, 0.20), # TP4 +400%, Sell 20%
            (700.0, 0.20)  # TP5 +700%, Sell 20%
        ]

        # Update strategy names and pass assumed_accuracy
        results_3_batch = run_backtest(df_results, "3-Batch Strategy (55% Sim)", strategy_3_batch, stop_loss, assumed_accuracy=0.55)
        results_4_batch = run_backtest(df_results, "4-Batch Strategy (55% Sim)", strategy_4_batch, stop_loss, assumed_accuracy=0.55)
        results_5_batch = run_backtest(df_results, "5-Batch Strategy (55% Sim)", strategy_5_batch, stop_loss, assumed_accuracy=0.55)

        # --- Calculate and Print Metrics ---
        # Update strategy names for metrics
        metrics_3 = calculate_metrics(results_3_batch, "3-Batch Strategy (55% Sim)")
        metrics_4 = calculate_metrics(results_4_batch, "4-Batch Strategy (55% Sim)")
        metrics_5 = calculate_metrics(results_5_batch, "5-Batch Strategy (55% Sim)")

        print("\n--- Backtest Results Summary (Simulated 55% Accuracy) ---") # Update summary title
        results_df = pd.DataFrame([metrics_3, metrics_4, metrics_5])
        print(results_df.to_string(index=False))


    except FileNotFoundError as fnf_error:
        print(f"Error: {fnf_error}")
    except ValueError as val_error:
        print(f"ValueError: {val_error}")
    except RuntimeError as rt_error:
        print(f"RuntimeError: {rt_error}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        import traceback
        print(traceback.format_exc())

    print('\n--- Script End: Backtesting Strategies ---') 
