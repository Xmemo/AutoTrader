# feature_engineering.py
import pandas as pd
import numpy as np

def add_derived_features(df, sm_col='Total_Smart_Money', sb_col='SB', bh_col='Total_Blue_Heart_Percent1'):
    """
    Adds derived features based on Total_Smart_Money, SB, and Total_Blue_Heart_Percent1.

    Args:
        df (pd.DataFrame): Input DataFrame containing the original features.
        sm_col (str): Column name for Total_Smart_Money.
        sb_col (str): Column name for SB.
        bh_col (str): Column name for Total_Blue_Heart_Percent1.

    Returns:
        pd.DataFrame: DataFrame with added derived features.
    """
    df_new = df.copy()
    sm = df_new[sm_col]
    sb = df_new[sb_col]
    bh = df_new[bh_col]

    # Define a small epsilon to prevent division by zero
    epsilon = 1e-9

    # --- Combinations of Two Features ---

    # Differences
    df_new['SM_minus_SB'] = sm - sb
    df_new['SM_minus_BH'] = sm - bh # Note potential scale difference
    df_new['SB_minus_BH'] = sb - bh # Note potential scale difference
    df_new['abs_SM_minus_SB'] = (sm - sb).abs()

    # Ratios (handle division by zero)
    df_new['SM_div_SB'] = sm / (sb + epsilon)
    df_new['SB_div_SM'] = sb / (sm + epsilon)
    df_new['SM_div_BH'] = sm / (bh + epsilon) # BH might be 0-1 or 0-100, affects scale
    df_new['BH_div_SM'] = bh / (sm + epsilon)
    df_new['SB_div_BH'] = sb / (bh + epsilon)
    df_new['BH_div_SB'] = bh / (sb + epsilon)

    # Interactions (Multiplication)
    df_new['SM_times_SB'] = sm * sb
    df_new['SM_times_BH'] = sm * bh
    df_new['SB_times_BH'] = sb * bh

    # --- Combinations of Three Features ---

    # Simple Aggregation (Note potential scale difference)
    df_new['SM_plus_SB_plus_BH'] = sm + sb + bh

    # Combined Interactions
    df_new['(SM_plus_SB)_times_BH'] = (sm + sb) * bh
    df_new['(SM_minus_SB)_times_BH'] = (sm - sb) * bh
    df_new['SM_times_SB_times_BH'] = sm * sb * bh

    # Combined Ratios
    df_new['SM_div_(SB_plus_BH)'] = sm / (sb + bh + epsilon)
    df_new['(SM_plus_SB)_div_BH'] = (sm + sb) / (bh + epsilon)

    # It might be useful to explicitly handle cases where denominators are zero or near zero,
    # replacing division results with a specific value (like 0 or a large number)
    # depending on the context. The epsilon approach is a common numerical stabilization technique.

    # Consider potential scale differences between BH (percent) and SM/SB.
    # Standardization/Normalization might be needed *after* feature creation.

    return df_new

if __name__ == '__main__':
    # Example Usage (replace with your actual data loading)
    # Create a dummy DataFrame for demonstration
    data = {
        'Total_Smart_Money': np.random.rand(10) * 1000,
        'SB': np.random.rand(10) * 500 - 250,
        'Total_Blue_Heart_Percent1': np.random.rand(10) * 100,
        # Add other necessary columns like 'Date', 'Close', target variable etc.
        'Target': np.random.randint(0, 2, 10)
    }
    dummy_df = pd.DataFrame(data)

    print("Original DataFrame:")
    print(dummy_df.head())

    # Add the derived features
    df_with_features = add_derived_features(dummy_df)

    print("DataFrame with Derived Features:")
    print(df_with_features.head())

    print("New Feature Columns:")
    new_cols = [col for col in df_with_features.columns if col not in dummy_df.columns]
    print(new_cols)
    print(f"Total features: {len(df_with_features.columns)}") 