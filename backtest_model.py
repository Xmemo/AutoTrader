import json
import pandas as pd
import numpy as np
import joblib
import re
import logging
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
# Import the new feature engineering function
from feature_engineering import add_derived_features

# --- 配置 ---
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_FILE_PATH = os.path.join(ROOT_DIR, '聪明钱0408-0410result.json')
CSV_FILE_PATH = os.path.join(ROOT_DIR, 'extracted_smart_money_data.csv')
MODEL_FILE_PATH = os.path.join(ROOT_DIR, 'sol_monitor', 'models', 'final_gb_model_new_features.joblib')  # <-- Needs retraining!
PROFITABLE_THRESHOLD = 2.0 # 定义盈利倍数阈值

# --- 日志配置 (可选，但有助于调试) ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger('backtest')

# --- 从 message_handler.py 复制的函数和常量 ---

# FEATURE_ORDER is no longer needed here as the new model will be trained on features
# derived directly from the add_derived_features function output DataFrame columns.
# FEATURE_ORDER = [ ... ] # Removed

# 正则表达式 (从 message_handler.py 复制并确保修正)
RE_SMART_MONEY = re.compile(r'总计聪明钱[:：]\s*(\d+)')
RE_TARGET_LINE = re.compile(
    r'(?:总计)?\s*🟩🟥\s*[:：]\s*\d+/\d+次\s*'           # Match counts
    r'(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)SOL\s*' # Capture b and c
    r'💙\s*[:：]\s*(\d+(?:\.\d+)?)%\s*'              # Capture d_percent
    r'🎲\s*[:：]\s*[\d.]+\s*min'                      # Match time
)
RE_SYMBOL = re.compile(r'💡Symbol:\s*`?([^`\n]+)`?') # 提取 Symbol 正则表达式

def extract_plain_text(text_data):
    if isinstance(text_data, str):
        return text_data
    elif isinstance(text_data, list):
        result = ""
        for item in text_data:
            if isinstance(item, str):
                result += item
            elif isinstance(item, dict) and "text" in item:
                result += item["text"]
            elif isinstance(item, dict) and item.get("type") == "link":
                result += item.get("text", "") # Include link text if available
            elif isinstance(item, dict):
                 # Handle other potential dict structures if necessary
                 pass # Or log a warning about unhandled item type
        return result
    elif isinstance(text_data, dict) and "text" in text_data:
        return text_data["text"]
    return ""

def extract_symbol(text):
    # Attempt to extract from the last line first, as per common format
    lines = text.strip().split('\n')
    if lines:
        match = RE_SYMBOL.search(lines[-1])
        if match:
            return match.group(1).strip()
    # Fallback: search the whole text if not found on the last line
    match = RE_SYMBOL.search(text)
    if match:
        return match.group(1).strip()
    return None

def extract_base_features(text):
    try:
        smart_money_match = RE_SMART_MONEY.search(text)
        target_line_match = RE_TARGET_LINE.search(text)

        if not smart_money_match:
            # logger.debug(f"Base feature failed: 'Total Smart Money' not found.")
            return None
        if not target_line_match:
            # logger.debug(f"Base feature failed: Target line structure not matched.")
            return None

        tsm = float(smart_money_match.group(1))
        b = float(target_line_match.group(1))
        c = float(target_line_match.group(2))
        d_percent = float(target_line_match.group(3))
        # Use percentage directly (0-100) or scale to 0-1 depending on how feature was engineered/trained
        # Assuming feature_engineering.py expects 0-100 based on original name 'Percent1'
        # If feature_engineering expects 0-1, use tbh = d_percent / 100.0
        tbh = d_percent # Let's assume Total_Blue_Heart_Percent1 is used as 0-100

        epsilon = 1e-9
        if abs(b) < epsilon:
            # logger.warning(f"Cannot calculate SB: denominator b ({b}) is close to zero.")
            # Decide how to handle this case. Return None or set SB to a default value?
            # For now, let's return None as SB would be unreliable.
            return None
        sb = 1.0 - (c / b)
        # Return base features required by add_derived_features
        return {'Total_Smart_Money': tsm, 'SB': sb, 'Total_Blue_Heart_Percent1': tbh}

    except (ValueError, TypeError, IndexError, AttributeError) as e:
        # logger.error(f"Error during base feature extraction: {e}. Text: {text[:150]}...")
        return None
    except Exception as e:
         # logger.error(f"Unexpected error during base feature extraction: {e}")
         return None

# Removed the old calculate_derived_features function.
# def calculate_derived_features(base_features): ...

# Removed the old prepare_features_for_model function.
# def prepare_features_for_model(base_features, derived_features): ...

# --- 回测主逻辑 ---
def run_backtest():
    # <<< IMPORTANT NOTE >>>
    # This backtest function now relies on the `add_derived_features` function
    # from `feature_engineering.py` to generate features for the model.
    # The model loaded via `MODEL_FILE_PATH` MUST be trained using the exact
    # same feature set produced by `add_derived_features`.
    # Ensure you have a separate script to train the model using these features
    # and save it to the path specified in `MODEL_FILE_PATH`.
    logger.info("Starting backtest...")
    logger.info(f"Expecting model trained with new features at: {MODEL_FILE_PATH}")

    # 1. 加载历史消息
    try:
        with open(JSON_FILE_PATH, 'r', encoding='utf-8') as f:
            historical_data = json.load(f)
        if isinstance(historical_data, dict) and 'messages' in historical_data:
             messages = historical_data['messages'] # Handle standard Telegram export format
        elif isinstance(historical_data, list):
             messages = historical_data # Handle list of messages format
        else:
            raise ValueError("JSON format not recognized. Expected a list of messages or {'messages': [...]} structure.")
        logger.info(f"Loaded {len(messages)} messages from {JSON_FILE_PATH}")
    except FileNotFoundError:
        logger.error(f"JSON file not found: {JSON_FILE_PATH}")
        return
    except Exception as e:
        logger.error(f"Error loading or parsing JSON file: {e}")
        return

    # 2. 加载并准备真实标签
    try:
        df_labels = pd.read_csv(CSV_FILE_PATH)
        # 清理 '盈利倍数' 列，处理可能的非数字值
        df_labels['盈利倍数'] = pd.to_numeric(df_labels['盈利倍数'], errors='coerce')
        # 删除 '盈利倍数' 为 NaN 的行
        df_labels = df_labels.dropna(subset=['盈利倍数'])
        df_labels['is_profitable'] = (df_labels['盈利倍数'] >= PROFITABLE_THRESHOLD).astype(int)
        # 处理重复的 Symbol，保留第一个出现的（或根据需要选择策略）
        # Ensure 'Symbol' column exists and handle potential missing values if necessary
        if 'Symbol' not in df_labels.columns:
             logger.error(f"CSV file {CSV_FILE_PATH} is missing the 'Symbol' column.")
             return
        df_labels = df_labels.dropna(subset=['Symbol']) # Drop rows where Symbol might be NaN
        symbol_to_label = df_labels.drop_duplicates(subset='Symbol').set_index('Symbol')['is_profitable'].to_dict()
        logger.info(f"Loaded and prepared {len(symbol_to_label)} unique symbols with labels from {CSV_FILE_PATH}")
        # logger.info(f"Label distribution in CSV: \n{df_labels['is_profitable'].value_counts(normalize=True)}")
    except FileNotFoundError:
        logger.error(f"CSV file not found: {CSV_FILE_PATH}")
        return
    except KeyError as e:
        logger.error(f"CSV file missing required column: {e}")
        return
    except Exception as e:
        logger.error(f"Error loading or processing CSV file: {e}")
        return

    # 3. 加载模型 (This should be the NEW retrained model)
    try:
        model = joblib.load(MODEL_FILE_PATH)
        logger.info(f"Loaded NEW model from {MODEL_FILE_PATH}")
        # It's good practice to know the features the loaded model expects.
        # If the model object stores feature names (like scikit-learn >= 0.24), log them.
        if hasattr(model, 'feature_names_in_'):
            logger.info(f"Model expects {len(model.feature_names_in_)} features: {model.feature_names_in_}")
            # We'll determine the feature order dynamically below
            model_feature_order = model.feature_names_in_
        else:
            logger.warning("Cannot determine expected feature names/order from the loaded model object.")
            # In this case, we *must* ensure the DataFrame columns passed to predict() match the training order.
            # We will assume add_derived_features output columns ARE the correct order.
            model_feature_order = None # Flag to use DataFrame columns directly

    except FileNotFoundError:
        logger.error(f"Model file not found: {MODEL_FILE_PATH}. Please ensure the model has been retrained with new features and saved here.")
        return
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return

    # 4. 处理消息并预测
    true_labels = []
    predicted_labels = []
    processed_count = 0
    feature_extracted_count = 0
    prediction_count = 0
    consistent_feature_columns = None # To store the column order

    for i, msg in enumerate(messages):
        if i % 1000 == 0: # Log progress every 1000 messages
             logger.debug(f"Processing message {i+1}/{len(messages)}")

        text_data = msg.get('text', '')
        message_text = extract_plain_text(text_data)

        if not message_text:
            continue

        symbol = extract_symbol(message_text)
        base_features = extract_base_features(message_text) # Extracts {'Total_Smart_Money', 'SB', 'Total_Blue_Heart_Percent1'}

        if base_features:
            feature_extracted_count += 1
            try:
                # Create a single-row DataFrame for the function
                features_df = pd.DataFrame([base_features])
                # Apply the new feature engineering function
                features_df = add_derived_features(features_df,
                                                   sm_col='Total_Smart_Money',
                                                   sb_col='SB',
                                                   bh_col='Total_Blue_Heart_Percent1')

                # Replace potential inf/-inf values with NaN, then fill NaN (e.g., with 0 or median)
                # This is important because division can create inf/-inf
                features_df = features_df.replace([np.inf, -np.inf], np.nan)
                # Choose a fill strategy - filling with 0 is simple, but check if appropriate
                features_df = features_df.fillna(0)

                # Determine the order of features required by the model
                if model_feature_order is not None:
                    # If model has feature names, use them to order columns
                    model_input_df = features_df[model_feature_order]
                else:
                    # Otherwise, assume the DataFrame columns are in the correct order
                    model_input_df = features_df
                    # Store the column order from the first successful processing step
                    if consistent_feature_columns is None:
                        consistent_feature_columns = model_input_df.columns.tolist()
                        logger.info(f"Assuming model feature order based on first processed data: {consistent_feature_columns}")
                    # Ensure subsequent dataframes have the same columns in the same order
                    model_input_df = model_input_df[consistent_feature_columns]


                model_input = model_input_df.values # Get numpy array (1, num_features)

                if symbol is not None and symbol in symbol_to_label:
                    prediction = model.predict(model_input)[0]
                    true_label = symbol_to_label[symbol]

                    true_labels.append(true_label)
                    predicted_labels.append(prediction)
                    prediction_count += 1

            except KeyError as e:
                 logger.warning(f"KeyError during feature processing or prediction for symbol {symbol or 'Unknown'}: {e}. Skipping message.")
                 # This might happen if add_derived_features output is missing an expected column,
                 # or if model_feature_order contains a column not present in features_df.
            except Exception as e:
                 logger.warning(f"Error during feature processing or prediction for symbol {symbol or 'Unknown'}: {e}. Skipping message. Features: {base_features}")

        processed_count +=1


    logger.info(f"Finished processing messages.")
    logger.info(f"Total messages processed: {processed_count}")
    logger.info(f"Messages where base features were extracted: {feature_extracted_count}")
    logger.info(f"Messages included in evaluation (features processed AND symbol found in labels): {prediction_count}")


    # 5. 计算并打印指标
    if not true_labels:
        logger.warning("No predictions were made (possibly due to no matching symbols or feature extraction/processing failures). Cannot calculate metrics.")
        return

    logger.info("\n--- Backtest Results ---")
    # Ensure labels are integers if necessary for metrics functions
    true_labels = np.array(true_labels).astype(int)
    predicted_labels = np.array(predicted_labels).astype(int)

    cm = confusion_matrix(true_labels, predicted_labels)
    accuracy = accuracy_score(true_labels, predicted_labels)
    precision = precision_score(true_labels, predicted_labels, zero_division=0)
    recall = recall_score(true_labels, predicted_labels, zero_division=0)
    f1 = f1_score(true_labels, predicted_labels, zero_division=0)

    logger.info(f"Confusion Matrix:\n{cm}")
    logger.info(f"Accuracy: {accuracy:.4f}")
    logger.info(f"Precision (Class 1): {precision:.4f}")
    logger.info(f"Recall (Class 1): {recall:.4f}")
    logger.info(f"F1-Score (Class 1): {f1:.4f}")

    # Log count of predicted buy signals
    predicted_buys = np.sum(predicted_labels)
    logger.info(f"Total Predicted Buy Signals (Class 1): {predicted_buys}")
    logger.info(f"Total Actual Buy Signals (Class 1): {np.sum(true_labels)}")

if __name__ == "__main__":
    run_backtest() 
