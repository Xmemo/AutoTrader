# train_new_model.py
import pandas as pd
import numpy as np
import joblib
import logging
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE # Assuming user wants to continue using SMOTE

# Import the feature engineering function
from feature_engineering import add_derived_features

# --- Configuration ---
# Input data file - ASSUMING this CSV contains base features and target info
# If not, data loading needs to be adapted (e.g., process JSON like in backtest_model.py)
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CSV_PATH = os.path.join(ROOT_DIR, 'extracted_smart_money_data.csv')
MODEL_DIR = os.path.join(ROOT_DIR, 'sol_monitor', 'models')  # Directory to save model and scaler
NEW_MODEL_FILENAME = 'final_gb_model_new_features.joblib'
NEW_SCALER_FILENAME = 'final_gb_model_new_features_scaler.joblib' # Scaler needs to be saved too
PROFITABLE_THRESHOLD = 2.0 # Must match backtest_model.py
TEST_SIZE = 0.2
RANDOM_STATE = 42
APPLY_SMOTE = True # Set to False to disable SMOTE

# Base feature columns expected in DATA_CSV_PATH
BASE_FEATURE_COLS = ['Total_Smart_Money', 'SB', 'Total_Blue_Heart_Percent1']
TARGET_RAW_COL = '盈利倍数' # Column used to derive the target
TARGET_COL = 'is_profitable' # Derived target column name
# Optional: Specify identifier column if present and needs to be excluded from features
IDENTIFIER_COL = 'Symbol'

# --- Logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger('train_new_model')

def train_and_save_model():
    logger.info("Starting model training process with new features...")

    # Ensure model directory exists
    os.makedirs(MODEL_DIR, exist_ok=True)
    new_model_save_path = os.path.join(MODEL_DIR, NEW_MODEL_FILENAME)
    scaler_save_path = os.path.join(MODEL_DIR, NEW_SCALER_FILENAME)

    # 1. Load Data
    try:
        df = pd.read_csv(DATA_CSV_PATH)
        logger.info(f"Loaded data from {DATA_CSV_PATH}, shape: {df.shape}")

        # --- Data Cleaning: Remove '%' and convert relevant columns ---
        logger.info("Cleaning percentage strings in SB and Total_Blue_Heart_Percent1 columns...")
        # Clean SB column if it exists and is object type
        if BASE_FEATURE_COLS[1] in df.columns and df[BASE_FEATURE_COLS[1]].dtype == 'object':
            df[BASE_FEATURE_COLS[1]] = df[BASE_FEATURE_COLS[1]].astype(str).str.replace('%', '', regex=False)
            # logger.debug(f"Cleaned {BASE_FEATURE_COLS[1]} column.")

        # Clean Total_Blue_Heart_Percent1 column if it exists and is object type
        if BASE_FEATURE_COLS[2] in df.columns and df[BASE_FEATURE_COLS[2]].dtype == 'object':
            df[BASE_FEATURE_COLS[2]] = df[BASE_FEATURE_COLS[2]].astype(str).str.replace('%', '', regex=False)
            # logger.debug(f"Cleaned {BASE_FEATURE_COLS[2]} column.")
        # --- End Data Cleaning ---

        # Verify required columns exist (after potential cleaning, check base features again)
        required_cols = BASE_FEATURE_COLS + [TARGET_RAW_COL]
        if IDENTIFIER_COL not in df.columns: # Check identifier separately if used
            logger.warning(f"Identifier column '{IDENTIFIER_COL}' not found in CSV.")
        if not all(col in df.columns for col in required_cols):
            missing = [col for col in required_cols if col not in df.columns]
            logger.error(f"CSV file is missing required columns: {missing}. Cannot proceed.")
            logger.error("Please ensure the CSV contains 'Total_Smart_Money', 'SB', 'Total_Blue_Heart_Percent1', and '盈利倍数'.")
            return
    except FileNotFoundError:
        logger.error(f"Data file not found: {DATA_CSV_PATH}")
        return
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        return

    # 2. Prepare Target Variable
    try:
        df[TARGET_RAW_COL] = pd.to_numeric(df[TARGET_RAW_COL], errors='coerce')
        df = df.dropna(subset=[TARGET_RAW_COL]) # Drop rows where target cannot be calculated
        df[TARGET_COL] = (df[TARGET_RAW_COL] >= PROFITABLE_THRESHOLD).astype(int)
        logger.info(f"Prepared target variable '{TARGET_COL}'. Distribution:\n{df[TARGET_COL].value_counts(normalize=True)}")
    except Exception as e:
        logger.error(f"Error preparing target variable: {e}")
        return

    # Check if there are enough samples after cleaning
    if df.shape[0] < 20: # Need sufficient samples for split and training
         logger.error("Not enough valid data rows after cleaning target to proceed with training.")
         return

    # 3. Apply Feature Engineering
    try:
        # Ensure base feature columns are numeric and handle potential NaNs if necessary BEFORE feature engineering
        for col in BASE_FEATURE_COLS:
             df[col] = pd.to_numeric(df[col], errors='coerce')
        initial_rows = df.shape[0]
        df = df.dropna(subset=BASE_FEATURE_COLS) # Drop rows where base features are NaN
        if df.shape[0] < initial_rows:
            logger.warning(f"Dropped {initial_rows - df.shape[0]} rows due to NaNs in base feature columns.")

        if df.shape[0] < 20:
             logger.error("Not enough valid data rows after cleaning base features.")
             return

        logger.info("Applying feature engineering using add_derived_features...")
        # Keep target and identifier (if exists) for splitting later
        cols_to_keep = [TARGET_COL]
        if IDENTIFIER_COL in df.columns:
            cols_to_keep.append(IDENTIFIER_COL)

        # Create a DataFrame with only base features + cols_to_keep for add_derived_features
        df_for_feat_eng = df[BASE_FEATURE_COLS + cols_to_keep].copy()

        df_processed = add_derived_features(df_for_feat_eng,
                                            sm_col=BASE_FEATURE_COLS[0],
                                            sb_col=BASE_FEATURE_COLS[1],
                                            bh_col=BASE_FEATURE_COLS[2])
        logger.info(f"Shape after adding features: {df_processed.shape}")
        # new_feature_cols = set(df_processed.columns) - set(df.columns) # Compare with df_for_feat_eng instead
        # logger.info(f"All columns after feature eng: {df_processed.columns.tolist()}")
    except Exception as e:
        logger.error(f"Error during feature engineering: {e}", exc_info=True)
        return

    # 4. Define Features (X) and Target (y), Handle inf/-inf/NaN in X
    # Ensure base features are numeric *after* cleaning and before using them further
    # This conversion happens implicitly when defining X later, but explicit check is good
    try:
        for col in BASE_FEATURE_COLS:
            df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce')
        # Check for NaNs introduced by coercion AGAIN here if needed,
        # although the main cleaning happened earlier.
    except Exception as e:
        logger.error(f"Error converting base features to numeric *within df_processed*: {e}")
        # Decide how critical this is - maybe log and continue, or return

    exclude_cols = cols_to_keep # Exclude target and identifier columns
    feature_columns = [col for col in df_processed.columns if col not in exclude_cols]

    logger.info(f"Identified {len(feature_columns)} feature columns for model training.")
    # logger.debug(f"Feature columns: {feature_columns}") # Can be very long

    if not feature_columns:
        logger.error("No feature columns identified after feature engineering. Check feature_engineering.py and exclusions.")
        return

    X = df_processed[feature_columns]
    y = df_processed[TARGET_COL]

    # Handle potential inf/-inf and NaN values created during feature engineering
    X = X.replace([np.inf, -np.inf], np.nan)
    all_nan_cols = X.columns[X.isnull().all()]
    if not all_nan_cols.empty:
        logger.warning(f"Columns consist entirely of NaN after replacing inf/-inf: {all_nan_cols.tolist()}. Dropping these columns.")
        X = X.drop(columns=all_nan_cols)
        feature_columns = X.columns.tolist() # Update feature list

    if X.empty or not feature_columns:
        logger.error("No feature columns remaining after dropping all-NaN columns.")
        return

    # Fill remaining NaNs - using 0, consider median/mean if appropriate
    nan_counts = X.isnull().sum()
    if nan_counts.sum() > 0:
        logger.warning(f"Filling {nan_counts.sum()} NaNs in {nan_counts[nan_counts > 0].count()} feature columns with 0.")
        # logger.debug(f"NaN counts per column: {nan_counts[nan_counts > 0].to_dict()}")
        X = X.fillna(0)
    else:
        logger.info("No NaNs found in feature columns after inf replacement.")

    # Ensure all feature columns are numeric after cleaning
    X = X.apply(pd.to_numeric, errors='coerce')
    if X.isnull().sum().sum() > 0:
         logger.error("Non-numeric values found in feature columns after cleaning. Check data and feature engineering.")
         return

    # 5. Data Splitting
    try:
        # Use stratify=y to maintain target distribution
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
        logger.info(f"Data split into training ({X_train.shape[0]} samples) and testing ({X_test.shape[0]} samples).")
        logger.info(f"Training target distribution:\n{y_train.value_counts(normalize=True)}")
        logger.info(f"Testing target distribution:\n{y_test.value_counts(normalize=True)}")
    except ValueError as e:
         if "The least populated class in y has only 1 member" in str(e) or "n_splits=" in str(e): # Check for low sample counts
              logger.error(f"Stratified split failed likely due to too few samples in the minority class: {e}. Need more data or disable stratification.")
              # Fallback to non-stratified split if desired, but usually indicates data issues
              # X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
              # logger.warning("Falling back to non-stratified split.")
              return # Stop for now, user should investigate data
         else:
              logger.error(f"Error during data splitting: {e}")
              return
    except Exception as e:
        logger.error(f"Error during data splitting: {e}")
        return

    # 6. Standardization
    logger.info("Applying StandardScaler to features.")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Save the scaler
    try:
        joblib.dump(scaler, scaler_save_path)
        logger.info(f"Scaler saved to {scaler_save_path}")
    except Exception as e:
        logger.error(f"Error saving scaler: {e}")
        # Continue with training, but backtesting might fail without the scaler

    # 7. Apply SMOTE (Optional)
    X_train_final = X_train_scaled
    y_train_final = y_train
    if APPLY_SMOTE:
        try:
            logger.info("Applying SMOTE to the training data...")
            smote = SMOTE(random_state=RANDOM_STATE)
            X_train_final, y_train_final = smote.fit_resample(X_train_scaled, y_train)
            logger.info(f"Shape after SMOTE: {X_train_final.shape}")
            logger.info(f"Training target distribution after SMOTE:\n{pd.Series(y_train_final).value_counts(normalize=True)}")
        except Exception as e:
            logger.error(f"Error applying SMOTE: {e}. Training will continue without SMOTE.")
            X_train_final = X_train_scaled # Fallback to non-SMOTE data
            y_train_final = y_train

    # 8. Train Gradient Boosting Model
    logger.info("Training GradientBoostingClassifier...")
    # Use default hyperparameters for now, tuning can be added later
    model = GradientBoostingClassifier(random_state=RANDOM_STATE)
    try:
        model.fit(X_train_final, y_train_final)
        logger.info("Model training completed.")
    except Exception as e:
        logger.error(f"Error during model training: {e}")
        return

    # Add feature names to the model object if using scikit-learn >= 0.24
    if hasattr(model, 'feature_names_in_'):
         # Assign the original feature names BEFORE scaling/SMOTE
         model.feature_names_in_ = feature_columns
         logger.info("Feature names stored in the model object.")


    # 9. Evaluate Model on Test Set
    logger.info("Evaluating model on the test set...")
    try:
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1] # Probabilities for class 1

        logger.info("--- Test Set Evaluation ---")
        logger.info(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")
        logger.info(f"Classification Report:\n{classification_report(y_test, y_pred, zero_division=0)}")
        logger.info(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        logger.info(f"Precision (Class 1): {precision_score(y_test, y_pred, zero_division=0):.4f}")
        logger.info(f"Recall (Class 1): {recall_score(y_test, y_pred, zero_division=0):.4f}")
        logger.info(f"F1-Score (Class 1): {f1_score(y_test, y_pred, zero_division=0):.4f}")

    except Exception as e:
        logger.error(f"Error during model evaluation: {e}")


    # 10. Save the Trained Model
    try:
        joblib.dump(model, new_model_save_path)
        logger.info(f"Successfully trained and saved new model to: {new_model_save_path}")
    except Exception as e:
        logger.error(f"Error saving trained model: {e}")

if __name__ == "__main__":
    train_and_save_model() 
