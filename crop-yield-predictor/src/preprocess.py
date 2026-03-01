# ============================================
# Phase 2: Data Loading & Preprocessing
# ============================================

import pandas as pd
import numpy as np

def load_data(filepath):
    """Load the raw dataset"""
    df = pd.read_csv(filepath)
    print("✅ Dataset loaded successfully!")
    print(f"Shape: {df.shape}")  # rows x columns
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nColumn names:")
    print(df.columns.tolist())
    print("\nData types:")
    print(df.dtypes)
    print("\nMissing values:")
    print(df.isnull().sum())
    print("\nBasic statistics:")
    print(df.describe())
    return df

def clean_data(df):
    """Clean and preprocess the dataset"""
    
    # Drop missing values
    df = df.dropna()
    print(f"\n✅ After dropping missing values: {df.shape}")
    
    # Encode categorical columns (Area, Item)
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    df['Area'] = le.fit_transform(df['Area'])
    df['Item'] = le.fit_transform(df['Item'])
    print("✅ Categorical columns encoded!")
    
    return df

def save_processed_data(df, output_path):
    """Save cleaned data to processed folder"""
    df.to_csv(output_path, index=False)
    print(f"✅ Processed data saved to {output_path}")

# --- Run everything ---
if __name__ == "__main__":
    
    # Load data
    df = load_data("data/raw/crop_yield.csv")
    
    # Clean data
    df = clean_data(df)
    
    # Save processed data
    save_processed_data(df, "data/processed/crop_yield_processed.csv")