import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
import joblib # Import joblib
import sys
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, 
    precision_score, recall_score, f1_score
)

print('--- Script Start: Training Final Model with Train/Test Split ---')

def clean_data(df):
    print('Starting data cleaning...')
    # Create a copy to avoid SettingWithCopyWarning
    df_cleaned = df.copy()

    # Clean percentage columns
    for col in ['SB', 'Total_Blue_Heart_Percent', 'Total_Blue_Heart_Percent1']:
        if col in df_cleaned.columns:
            if df_cleaned[col].dtype == 'object':
                print(f'Cleaning column: {col}')
                # Apply cleaning only to object type columns
                df_cleaned[col] = df_cleaned[col].astype(str).str.replace('%', '', regex=False)
                df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors='coerce')
            elif pd.api.types.is_numeric_dtype(df_cleaned[col]):
                print(f'Column {col} is already numeric.')
            else:
                print(f'Column {col} has unexpected type: {df_cleaned[col].dtype}. Attempting numeric conversion.')
                df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors='coerce')

    # Clean 盈利倍数 column
    target_col_name = '盈利倍数'  # Use variable for column name
    if target_col_name in df_cleaned.columns:
        if df_cleaned[target_col_name].dtype == 'object':
            print(f'Cleaning column: {target_col_name}')
            df_cleaned[target_col_name] = df_cleaned[target_col_name].astype(str).str.rstrip(',')
            df_cleaned[target_col_name] = pd.to_numeric(df_cleaned[target_col_name], errors='coerce')
        elif pd.api.types.is_numeric_dtype(df_cleaned[target_col_name]):
            print(f'Column {target_col_name} is already numeric.')
        else:
            print(f'Column {target_col_name} has unexpected type: {df_cleaned[target_col_name].dtype}. Attempting numeric conversion.')
            df_cleaned[target_col_name] = pd.to_numeric(df_cleaned[target_col_name], errors='coerce')

    # Coerce other potential object columns to numeric
    other_num_cols = ['Holder_Count', 'Top10_Holder_Percent', 'FDV_Market_Cap_USDT', 'Total_Smart_Money', 'Total_Buy_SOL', 'Total_Sell_SOL']
    for col in other_num_cols:
        if col in df_cleaned.columns:
            if df_cleaned[col].dtype == 'object':
                print(f'Coercing column to numeric: {col}')
                df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors='coerce')
            elif pd.api.types.is_numeric_dtype(df_cleaned[col]):
                print(f'Column {col} is already numeric.')
            else:
                print(f'Column {col} has unexpected type: {df_cleaned[col].dtype}. Attempting numeric conversion.')
                df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors='coerce')

    # Select relevant columns and drop rows with NaN in features or target
    # Include *all* columns needed for feature engineering later
    required_cols_initial = ['Total_Smart_Money', 'SB', 'Total_Blue_Heart_Percent1', target_col_name]

    # Check if required columns exist before selecting and dropping NA
    missing_req_cols = [col for col in required_cols_initial if col not in df_cleaned.columns]
    if missing_req_cols:
        raise ValueError(f"Missing required columns after initial load/cleaning: {missing_req_cols}")

    # Check for NaNs *before* creating the target variable
    print(f"NaN counts before dropna in required columns:\n{df_cleaned[required_cols_initial].isnull().sum()}")

    original_rows = len(df_cleaned)
    # Drop NA based on the initial required columns only
    df_cleaned = df_cleaned.dropna(subset=required_cols_initial)
    rows_after_dropna = len(df_cleaned)
    print(f"Dropped {original_rows - rows_after_dropna} rows due to NaNs in initial required columns.")
    print(f'Data cleaning finished. Shape after dropna: {df_cleaned.shape}')

    if df_cleaned.empty:
        raise ValueError("DataFrame is empty after cleaning and dropping NaNs.")

    return df_cleaned

try:
    filepath = 'extracted_smart_money_data.csv'
    print(f'Attempting to load: {filepath}')
    df = pd.read_csv(filepath)
    print(f'Loaded CSV. Initial shape: {df.shape}')

    df_cleaned = clean_data(df)

    # --- Feature Engineering (Same as before) ---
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
    # -------------------------

    # Create target variable
    df_cleaned['is_profitable'] = (df_cleaned['盈利倍数'] >= 2).astype(int)

    # Define the final feature list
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

    print(f'Final dataset shape - Features: {X.shape}, Target: {y.shape}')
    print(f'Final target distribution:\n{y.value_counts(normalize=True)}')

    if X.empty or y.empty:
        raise ValueError('Features (X) or target (y) is empty before training.')

    # --- Split Data into Training and Test Sets ---
    print('\nSplitting data into training and test sets...')
    TEST_SIZE = 0.2 # Consistent test size
    RANDOM_STATE = 42 # Consistent random state
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=TEST_SIZE, 
        random_state=RANDOM_STATE, 
        stratify=y # Stratify to handle potential class imbalance
    )
    print(f'Training set shape: X_train={X_train.shape}, y_train={y_train.shape}')
    print(f'Test set shape: X_test={X_test.shape}, y_test={y_test.shape}')
    print(f'Training target distribution:\n{y_train.value_counts(normalize=True)}')
    print(f'Test set target distribution:\n{y_test.value_counts(normalize=True)}')

    if X_train.empty or y_train.empty:
        raise ValueError('Training features (X_train) or target (y_train) is empty after split.')
    if X_test.empty or y_test.empty:
        raise ValueError('Test features (X_test) or target (y_test) is empty after split.')
        
    # --- Define Final Model Pipeline with Best Parameters ---
    print('\nDefining the final Gradient Boosting pipeline...')
    # The pipeline will handle scaling internally.
    final_gb_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', GradientBoostingClassifier(
            learning_rate=0.1,
            max_depth=7,
            n_estimators=150,
            subsample=0.8,
            random_state=RANDOM_STATE # Ensure reproducibility if needed
        ))
    ])
    print('Pipeline defined.')

    # --- Train Final Model on Training Data Only ---
    print('\nTraining the final model on the TRAINING dataset...')
    final_gb_pipeline.fit(X_train, y_train) # Train ONLY on training data
    print('Final model training complete.')

    # --- Evaluate Model on Test Set ---
    print('\nEvaluating model performance on the unseen TEST set...')
    try:
        y_pred = final_gb_pipeline.predict(X_test)
        y_proba = final_gb_pipeline.predict_proba(X_test)[:, 1] # Probabilities for class 1

        print("\n--- Test Set Evaluation ---")
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        print(f"Confusion Matrix:\n{cm}")
        if cm.shape == (2, 2): # Ensure it's a 2x2 matrix
            tn, fp, fn, tp = cm.ravel()
            print(f'TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}')
        else:
            print("Confusion matrix is not 2x2, cannot unpack TN/FP/FN/TP.")

        # Classification Report
        print(f"\nClassification Report:\n{classification_report(y_test, y_pred, zero_division=0)}")
        
        # Individual Metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0) # For class 1
        recall = recall_score(y_test, y_pred, zero_division=0) # For class 1
        f1 = f1_score(y_test, y_pred, zero_division=0) # For class 1
        
        print(f'\nAccuracy: {accuracy:.4f}')
        print(f'Precision (Class 1): {precision:.4f}')
        print(f'Recall (Class 1): {recall:.4f}')
        print(f'F1-Score (Class 1): {f1:.4f}')

    except Exception as e:
        print(f"Error during model evaluation: {e}")
        
    # --- Save the Trained Model ---
    # Use a new filename to distinguish this properly trained model
    model_filename = 'full_feature_gb_model_trained.joblib' 
    print(f'\nSaving the trained model pipeline to {model_filename}...')
    joblib.dump(final_gb_pipeline, model_filename)
    print(f'Model successfully saved to {model_filename}')

except FileNotFoundError:
    print(f'Error: File not found at {filepath}')
except ValueError as ve:
    print(f'ValueError: {ve}')
except Exception as e:
    print(f'An unexpected error occurred: {e}')
    import traceback
    print(traceback.format_exc())

print('\n--- Script End: Training Final Model with Train/Test Split ---') 