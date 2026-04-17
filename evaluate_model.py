import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import sys

print('--- Script Start: Evaluating Model ---')

# Reuse the clean_data function from analyze_data.py
def clean_data(df):
    print('Starting data cleaning...')
    df_cleaned = df.copy()
    for col in ['SB', 'Total_Blue_Heart_Percent', 'Total_Blue_Heart_Percent1']:
        if col in df_cleaned.columns:
            if df_cleaned[col].dtype == 'object':
                df_cleaned[col] = df_cleaned[col].astype(str).str.replace('%', '', regex=False)
                df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors='coerce')
            elif not pd.api.types.is_numeric_dtype(df_cleaned[col]):
                 df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors='coerce')

    target_col_name = '盈利倍数'
    if target_col_name in df_cleaned.columns:
        if df_cleaned[target_col_name].dtype == 'object':
            df_cleaned[target_col_name] = df_cleaned[target_col_name].astype(str).str.rstrip(',')
            df_cleaned[target_col_name] = pd.to_numeric(df_cleaned[target_col_name], errors='coerce')
        elif not pd.api.types.is_numeric_dtype(df_cleaned[target_col_name]):
            df_cleaned[target_col_name] = pd.to_numeric(df_cleaned[target_col_name], errors='coerce')

    other_num_cols = ['Holder_Count', 'Top10_Holder_Percent', 'FDV_Market_Cap_USDT', 'Total_Smart_Money', 'Total_Buy_SOL', 'Total_Sell_SOL']
    for col in other_num_cols:
        if col in df_cleaned.columns:
            if df_cleaned[col].dtype == 'object':
                df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors='coerce')
            elif not pd.api.types.is_numeric_dtype(df_cleaned[col]):
                df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors='coerce')

    required_cols_initial = ['Total_Smart_Money', 'SB', 'Total_Blue_Heart_Percent1', target_col_name]
    missing_req_cols = [col for col in required_cols_initial if col not in df_cleaned.columns]
    if missing_req_cols:
        raise ValueError(f"Missing required columns after initial load/cleaning: {missing_req_cols}")

    original_rows = len(df_cleaned)
    df_cleaned = df_cleaned.dropna(subset=required_cols_initial)
    rows_after_dropna = len(df_cleaned)
    print(f"Dropped {original_rows - rows_after_dropna} rows due to NaNs in initial required columns.")
    print(f'Data cleaning finished. Shape after dropna: {df_cleaned.shape}')

    if df_cleaned.empty:
        raise ValueError("DataFrame is empty after cleaning and dropping NaNs.")
    return df_cleaned

try:
    # --- Load and Prepare Data ---
    filepath = 'extracted_smart_money_data.csv'
    print(f'Attempting to load: {filepath}')
    df = pd.read_csv(filepath)
    print(f'Loaded CSV. Initial shape: {df.shape}')

    df_cleaned = clean_data(df)

    # --- Feature Engineering (Same as in training script) ---
    print('Starting feature engineering...')
    epsilon = 1e-6
    df_cleaned['TSM_div_SB'] = df_cleaned['Total_Smart_Money'] / (df_cleaned['SB'] + epsilon)
    df_cleaned['TSM_div_BlueHeart'] = df_cleaned['Total_Smart_Money'] / (df_cleaned['Total_Blue_Heart_Percent1'] + epsilon)
    df_cleaned['SB_div_BlueHeart'] = df_cleaned['SB'] / (df_cleaned['Total_Blue_Heart_Percent1'] + epsilon)
    df_cleaned['TSM_mul_SB'] = df_cleaned['Total_Smart_Money'] * df_cleaned['SB']
    df_cleaned['TSM_mul_BlueHeart'] = df_cleaned['Total_Smart_Money'] * df_cleaned['Total_Blue_Heart_Percent1']
    df_cleaned['SB_mul_BlueHeart'] = df_cleaned['SB'] * df_cleaned['Total_Blue_Heart_Percent1']
    df_cleaned['TSM_plus_SB'] = df_cleaned['Total_Smart_Money'] + df_cleaned['SB']
    df_cleaned['TSM_plus_BlueHeart'] = df_cleaned['Total_Smart_Money'] + df_cleaned['Total_Blue_Heart_Percent1']
    df_cleaned['SB_plus_BlueHeart'] = df_cleaned['SB'] + df_cleaned['Total_Blue_Heart_Percent1']
    df_cleaned['TSM_minus_SB'] = df_cleaned['Total_Smart_Money'] - df_cleaned['SB']
    df_cleaned['SB_minus_TSM'] = df_cleaned['SB'] - df_cleaned['Total_Smart_Money']
    df_cleaned['TSM_minus_BlueHeart'] = df_cleaned['Total_Smart_Money'] - df_cleaned['Total_Blue_Heart_Percent1']
    df_cleaned['BlueHeart_minus_TSM'] = df_cleaned['Total_Blue_Heart_Percent1'] - df_cleaned['Total_Smart_Money']
    df_cleaned['SB_minus_BlueHeart'] = df_cleaned['SB'] - df_cleaned['Total_Blue_Heart_Percent1']
    df_cleaned['BlueHeart_minus_SB'] = df_cleaned['Total_Blue_Heart_Percent1'] - df_cleaned['SB']
    print('Feature engineering finished.')

    # Create target variable
    df_cleaned['is_profitable'] = (df_cleaned['盈利倍数'] >= 2).astype(int)

    # Define features and target
    feature_cols = [
        'Total_Smart_Money', 'SB', 'Total_Blue_Heart_Percent1',
        'TSM_div_SB', 'TSM_div_BlueHeart', 'SB_div_BlueHeart',
        'TSM_mul_SB', 'TSM_mul_BlueHeart', 'SB_mul_BlueHeart',
        'TSM_plus_SB', 'TSM_plus_BlueHeart', 'SB_plus_BlueHeart',
        'TSM_minus_SB', 'SB_minus_TSM', 'TSM_minus_BlueHeart',
        'BlueHeart_minus_TSM', 'SB_minus_BlueHeart', 'BlueHeart_minus_SB'
    ]
    X = df_cleaned[feature_cols]
    y = df_cleaned['is_profitable']

    if X.empty or y.empty:
        raise ValueError('Features (X) or target (y) is empty before splitting.')

    # --- Split Data into Training and Test Sets ---
    # We split the *original* data to get a representative test set
    # Stratify ensures the proportion of classes is the same in train and test splits
    print('\nSplitting data into training and test sets...')
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    print(f'Training set shape: X_train={X_train.shape}, y_train={y_train.shape}')
    print(f'Test set shape: X_test={X_test.shape}, y_test={y_test.shape}')
    print(f'Test set target distribution:\n{y_test.value_counts(normalize=True)}')

    # --- Load the Trained Model ---
    model_filename = 'final_gb_model.joblib'
    print(f'\nLoading model from {model_filename}...')
    try:
        model = joblib.load(model_filename)
        print('Model loaded successfully.')
    except FileNotFoundError:
        print(f"Error: Model file '{model_filename}' not found. Please run the training script first.")
        sys.exit(1) # Exit if model not found
    except Exception as e:
        print(f"An error occurred while loading the model: {e}")
        sys.exit(1)

    # --- Make Predictions on the Test Set ---
    print('\nMaking predictions on the test set...')
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] # Probability for class 1

    # --- Evaluate the Model ---
    print('\nEvaluating model performance on the test set...')

    # Confusion Matrix
    print('\nConfusion Matrix:')
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    # For clarity:
    # [[TN, FP],
    #  [FN, TP]]
    tn, fp, fn, tp = cm.ravel()
    print(f'True Negatives (TN): {tn} (Correctly predicted not profitable)')
    print(f'False Positives (FP): {fp} (Incorrectly predicted profitable - Type I Error)')
    print(f'False Negatives (FN): {fn} (Incorrectly predicted not profitable - Type II Error)')
    print(f'True Positives (TP): {tp} (Correctly predicted profitable)')


    # Classification Report
    print('\nClassification Report:')
    print(classification_report(y_test, y_pred, target_names=['Not Profitable (0)', 'Profitable (1)']))

    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f'\nOverall Accuracy: {accuracy:.4f}')

    print('\n--- Script End: Evaluating Model ---')

except FileNotFoundError:
    print(f'Error: Data file not found at {filepath}')
except ValueError as ve:
    print(f'ValueError: {ve}')
except Exception as e:
    print(f'An unexpected error occurred: {e}')
    import traceback
    print(traceback.format_exc()) 